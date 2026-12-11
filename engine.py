"""Deterministic training, degree-bias initialization, sampling plan, and fold evaluation engine for RABIT."""

from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CODE_DIR
from dataset import DataModule, InteractionDataset
from metrics import auc_stats, basic_stats, count_parameters, format_mean_std, pooled_metrics
from model import InteractionModel
from utils import set_random_seed, stable_seed


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def parameter_digest(model: torch.nn.Module) -> str:
    """Compute SHA-256 digest over all named parameter shapes and contiguous tensor bytes."""
    hasher = hashlib.sha256()
    for name, tensor in model.named_parameters():
        arr = np.ascontiguousarray(tensor.detach().cpu().numpy())
        hasher.update(name.encode("utf-8"))
        hasher.update(str(arr.shape).encode("utf-8"))
        hasher.update(arr.tobytes())
    return hasher.hexdigest()


def make_optimizer(model: torch.nn.Module, args) -> optim.Optimizer:
    """Create AdamW optimizer excluding biases and 1D normalization parameters from weight decay."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim <= 1 or name.endswith(".bias") or "ingredient_bias" in name or "target_bias" in name:
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    return optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
    )


def _standardized_log_degree(degrees: np.ndarray, scale: float) -> np.ndarray:
    values = np.log1p(degrees.astype(np.float32))
    values = (values - values.mean()) / (values.std() + 1e-6)
    return values * scale


def initialize_degree_bias(model: InteractionModel, fold: Dict[str, Any], args) -> None:
    """Initialize entity degree bias terms from standardized log-degrees of the training graph."""
    if args.degree_bias_scale <= 0.0 or getattr(args, "disable_degree_bias", False):
        return
    train_matrix = fold["train_positive_matrix"]
    ingredient_bias = _standardized_log_degree(train_matrix.sum(axis=1), args.degree_bias_scale)
    target_bias = _standardized_log_degree(train_matrix.sum(axis=0), args.degree_bias_scale)
    with torch.no_grad():
        model.ingredient_bias.weight[: len(ingredient_bias), 0].copy_(
            torch.tensor(ingredient_bias, dtype=torch.float32, device=model.ingredient_bias.weight.device)
        )
        model.target_bias.weight[: len(target_bias), 0].copy_(
            torch.tensor(target_bias, dtype=torch.float32, device=model.target_bias.weight.device)
        )


def evaluate(
    model: torch.nn.Module,
    dataloader: DataLoader,
    args,
    desc: str = "Eval",
) -> Tuple[Dict[str, float], Dict[str, List]]:
    """Evaluate a trained model on a dataloader and return metrics and raw predictions."""
    model.eval()
    scores: List[float] = []
    labels: List[float] = []
    ingredient_ids: List[int] = []
    target_ids: List[int] = []

    with torch.no_grad():
        iterator = tqdm(dataloader, desc=desc, leave=False) if getattr(args, "show_progress", False) else dataloader
        for batch in iterator:
            logits = model(batch).squeeze(-1)
            scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
            labels.extend(batch[6].detach().cpu().numpy().tolist())
            ingredient_ids.extend(batch[0].detach().cpu().numpy().astype(int).tolist())
            target_ids.extend(batch[3].detach().cpu().numpy().astype(int).tolist())

    return auc_stats(scores, labels, args.threshold), {
        "ingredient_id": ingredient_ids,
        "target_id": target_ids,
        "y_true": [float(item) for item in labels],
        "y_score": [float(item) for item in scores],
    }


def build_sampling_plan(
    data_module: DataModule,
    fold_id: int,
    seed: int | None = None,
    epochs: int | None = None,
) -> Dict[str, np.ndarray]:
    """Precompute per-epoch 1:1 negative samples and deterministic sample permutations via SHA-256 seeds."""
    fold = data_module.folds[fold_id]
    active_seed = int(data_module.args.seed if seed is None else seed)
    num_epochs = int(data_module.args.epochs if epochs is None else epochs)
    plans: Dict[str, np.ndarray] = {
        "pos_train": fold["pos_train"].astype(np.int32),
        "test_pairs": fold["test_pairs"].astype(np.int32),
    }
    for epoch in range(1, num_epochs + 1):
        count = int(len(fold["pos_train"]) * data_module.args.train_negative_ratio)
        rng = np.random.default_rng(stable_seed("negative", active_seed, int(fold_id), int(epoch)))
        negatives = data_module.sample_negatives(fold, count, rng).astype(np.int32)
        order = np.random.default_rng(stable_seed("order", active_seed, int(fold_id), int(epoch))).permutation(
            len(fold["pos_train"]) + count
        ).astype(np.int32)
        plans[f"negative_{epoch:02d}"] = negatives
        plans[f"order_{epoch:02d}"] = order
    return plans


def make_model(args, data_module: DataModule, fold: Dict[str, Any]) -> InteractionModel:
    """Instantiate RABIT and initialize degree bias priors."""
    model = InteractionModel(
        data_module.ingredient_features,
        data_module.target_features,
        data_module.ingredient_similarity,
        data_module.target_similarity,
        args,
    ).to(device)
    initialize_degree_bias(model, fold, args)
    return model


def smooth_labels(labels: torch.Tensor, smoothing: float) -> torch.Tensor:
    """Apply symmetric binary label smoothing."""
    if smoothing <= 0.0:
        return labels
    smoothing = min(max(smoothing, 0.0), 0.49)
    return labels * (1.0 - smoothing) + 0.5 * smoothing


def train_epoch(
    model: torch.nn.Module,
    train_loader,
    optimizer: optim.Optimizer,
    loss_fn: torch.nn.Module,
    args,
) -> Tuple[float, Dict[str, float]]:
    """Run one training epoch and return average loss and training accuracy statistics."""
    model.train()
    dev = next(model.parameters()).device
    total_loss = 0.0
    train_scores: List[float] = []
    train_labels: List[float] = []

    for batch in train_loader:
        logits = model(batch).squeeze(-1)
        labels = batch[6].to(dev).float()
        loss = loss_fn(logits, smooth_labels(labels, args.label_smoothing))

        optimizer.zero_grad()
        loss.backward()
        if args.max_grad_norm > 0.0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()

        total_loss += loss.item()
        train_scores.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
        train_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(len(train_loader), 1)
    return avg_loss, basic_stats(train_scores, train_labels, args.threshold)


def train_one_fold(
    args,
    data_module: DataModule,
    repeat_id: int,
    fold_id: int,
    *,
    fold_override: Dict[str, Any] | None = None,
    plan: Dict[str, np.ndarray] | None = None,
    model_builder_fn: Callable[[Any, DataModule, Dict[str, Any]], InteractionModel] | None = None,
    reference_model_fn: Callable[[Any, DataModule, Dict[str, Any]], InteractionModel] | None = None,
    dataset_builder_fn: Callable[..., InteractionDataset] | None = None,
    tag: str = "RABIT",
) -> Dict[str, Any]:
    """Train and evaluate RABIT on a single cross-validation fold using the locked deterministic protocol."""
    seed = int(args.seed)
    fold = fold_override if fold_override is not None else data_module.folds[fold_id]
    active_plan = plan if plan is not None else build_sampling_plan(data_module, fold_id, seed=seed, epochs=args.epochs)

    init_seed = stable_seed("model", seed, fold_id)
    if reference_model_fn is not None:
        set_random_seed(init_seed)
        ref_digest = parameter_digest(reference_model_fn(args, data_module, fold))
    else:
        ref_digest = None

    set_random_seed(init_seed)
    builder = model_builder_fn if model_builder_fn is not None else make_model
    model = builder(args, data_module, fold)
    if ref_digest is not None and parameter_digest(model) != ref_digest:
        raise RuntimeError(f"Initial parameter weights for {tag} differ from reference Full RABIT.")

    total_params = sum(p.numel() for p in model.parameters())
    active_params = count_parameters(model)
    optimizer = make_optimizer(model, model.args)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    loss_fn = torch.nn.BCEWithLogitsLoss()
    shared_state: Dict[str, Any] = {}

    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        negatives = active_plan[f"negative_{epoch:02d}"]
        pairs = np.concatenate([active_plan["pos_train"], negatives], axis=0)
        labels = np.concatenate(
            [
                np.ones(len(active_plan["pos_train"]), dtype=np.float32),
                np.zeros(len(negatives), dtype=np.float32),
            ]
        )
        order = active_plan[f"order_{epoch:02d}"]
        if dataset_builder_fn is not None:
            train_ds = dataset_builder_fn(data_module, fold, "train", seed, fold_id, pairs[order], labels[order], shared_state)
        else:
            train_ds = InteractionDataset(
                data_module,
                fold,
                "train",
                pairs=pairs[order],
                labels=labels[order],
                shuffle=False,
                precompute=True,
            )
        gen = torch.Generator().manual_seed(stable_seed("loader", seed, fold_id, epoch))
        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=getattr(args, "num_workers", 0),
            drop_last=getattr(args, "drop_last", False),
            generator=gen,
        )
        iterator = (
            tqdm(
                train_loader,
                desc=f"Train repeat {repeat_id + 1} fold {fold_id + 1} epoch {epoch}",
                leave=False,
            )
            if getattr(args, "show_progress", False)
            else train_loader
        )
        train_loss, _ = train_epoch(model, iterator, optimizer, loss_fn, model.args)
        if not math.isfinite(train_loss):
            raise RuntimeError(f"Non-finite training loss in {tag} repeat={repeat_id + 1} fold={fold_id + 1} epoch={epoch}")
        scheduler.step()
        del train_loader, train_ds

    if dataset_builder_fn is not None:
        test_ds = dataset_builder_fn(data_module, fold, "test", seed, fold_id, None, None, shared_state)
    else:
        test_ds = InteractionDataset(data_module, fold, "test", shuffle=False, precompute=True)
    test_gen = torch.Generator().manual_seed(stable_seed("test_loader", seed, fold_id))
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=getattr(args, "num_workers", 0),
        generator=test_gen,
    )
    eval_stats, predictions = evaluate(model, test_loader, model.args, desc="Test")
    elapsed = time.perf_counter() - started

    print(
        f"[{tag}] repeat={repeat_id + 1:02d} fold={fold_id + 1:02d} epoch={args.epochs:03d} "
        f"ACC={eval_stats['acc']:.4f} AUC={eval_stats['auroc']:.4f} AUPR={eval_stats['aupr']:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    del model, optimizer, scheduler, test_ds, test_loader
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "fold": fold_id + 1,
        "best_epoch": args.epochs,
        "epoch": args.epochs,
        "auroc": float(eval_stats["auroc"]),
        "aupr": float(eval_stats["aupr"]),
        "acc": float(eval_stats["acc"]),
        "seconds": float(elapsed),
        "parameters": int(total_params),
        "active_parameters": int(active_params),
        "predictions": predictions,
    }


def resolve_result_dir(path: str | Path) -> Path:
    """Resolve and create an output directory relative to CODE_DIR if not absolute."""
    output_dir = Path(path)
    if not output_dir.is_absolute():
        output_dir = CODE_DIR / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def save_repeat_results(
    args,
    repeat_id: int,
    repeat_seed: int,
    fold_results: List[Dict[str, Any]],
    run_tag: str,
) -> Tuple[Path, Dict[str, Any]]:
    """Write per-repeat fold metrics and out-of-fold predictions to JSON."""
    output_dir = resolve_result_dir(args.result_dir)
    path = output_dir / f"repeat_{repeat_id + 1:02d}_seed_{repeat_seed}_{run_tag}.json"
    aurocs = [item["auroc"] for item in fold_results]
    auprs = [item["aupr"] for item in fold_results]
    accs = [item["acc"] for item in fold_results]

    payload = {
        "model_name": "RABIT",
        "dataset": getattr(args, "dataset", "HERB"),
        "repeat": repeat_id + 1,
        "repeat_seed": repeat_seed,
        "hyperparameters": vars(args),
        "fold_results": [
            {
                "fold": item["fold"],
                "best_epoch": item["best_epoch"],
                "auroc": item["auroc"],
                "aupr": item["aupr"],
                "acc": item["acc"],
            }
            for item in fold_results
        ],
        "report_metrics": {
            "auroc": format_mean_std(aurocs),
            "aupr": format_mean_std(auprs),
            "acc": format_mean_std(accs),
        },
        "mean_metrics": {
            "mean_auroc": float(np.mean(aurocs)),
            "mean_aupr": float(np.mean(auprs)),
            "mean_acc": float(np.mean(accs)),
        },
        "pooled_metrics": pooled_metrics(fold_results, args.threshold),
        "fold_predictions": [
            {
                "fold": item["fold"],
                "best_epoch": item["best_epoch"],
                **item["predictions"],
            }
            for item in fold_results
        ],
    }
    with path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, ensure_ascii=False)
    return path, payload


def run_one_repeat(args, repeat_id: int, run_tag: str) -> Dict[str, Any]:
    """Execute one K-fold cross-validation repetition with deterministic SHA-256 seeding."""
    repeat_seed = int(args.seed) + int(repeat_id)
    args.seed = repeat_seed
    set_random_seed(repeat_seed)
    print(f"========== repeat {repeat_id + 1}/{args.repeats}, seed={repeat_seed} ==========")

    data_module = DataModule(args)
    print(
        "dataset_summary:",
        f"ingredient_features={data_module.ingredient_features.shape}",
        f"target_features={data_module.target_features.shape}",
        f"interaction_matrix={data_module.interaction_matrix.shape}",
        f"positives={len(data_module.positive_pairs)}",
        f"negatives={len(data_module.negative_pairs)}",
    )

    fold_results = []
    for fold_id in range(args.K):
        print(f"===== repeat {repeat_id + 1}/{args.repeats}, fold {fold_id + 1}/{args.K} =====")
        fold_results.append(train_one_fold(args, data_module, repeat_id, fold_id))

    path, payload = save_repeat_results(args, repeat_id, repeat_seed, fold_results, run_tag)
    print(
        f"repeat {repeat_id + 1} mean±std:",
        f"auroc={payload['report_metrics']['auroc']}",
        f"aupr={payload['report_metrics']['aupr']}",
        f"acc={payload['report_metrics']['acc']}",
    )
    print("saved:", path)
    return payload
