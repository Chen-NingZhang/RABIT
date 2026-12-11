"""Training, optimization, degree-bias initialization, and fold evaluation engine for RABIT."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CODE_DIR
from dataset import DataModule, InteractionDataset
from metrics import auc_stats, basic_stats, count_parameters, format_mean_std, pooled_metrics
from model import InteractionModel
from utils import set_random_seed


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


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


def make_train_loader(
    args,
    data_module: DataModule,
    fold: Dict[str, Any],
    epoch: int,
    seed_offset: int = 0,
) -> Tuple[DataLoader, int]:
    """Sample training negatives for one epoch and build the PyTorch DataLoader."""
    rng = np.random.default_rng(args.seed + seed_offset + 100_000 * epoch)
    negative_count = int(len(fold["pos_train"]) * args.train_negative_ratio)
    negatives = data_module.sample_negatives(fold, negative_count, rng)
    train_fold = data_module.make_train_fold(fold, negatives)
    train_set = InteractionDataset(data_module, train_fold, "train")
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=args.drop_last,
        num_workers=args.num_workers,
    )
    return loader, len(negatives)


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


def train_one_fold(args, data_module: DataModule, repeat_id: int, fold_id: int) -> Dict[str, Any]:
    """Train and evaluate RABIT on a single cross-validation fold."""
    fold = data_module.folds[fold_id]
    test_set = InteractionDataset(data_module, fold, "test")
    test_loader = DataLoader(
        test_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model = make_model(args, data_module, fold)
    print(f"repeat={repeat_id + 1:02d} fold={fold_id + 1:02d} trainable_params={count_parameters(model)}")
    optimizer = make_optimizer(model, args)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    loss_fn = torch.nn.BCEWithLogitsLoss()

    eval_margin = max(int(getattr(args, "eval_margin", args.epochs)), 1)
    best = {"auroc": 0.0, "aupr": 0.0, "acc": 0.0, "epoch": 0}
    best_predictions = None

    for epoch in range(1, args.epochs + 1):
        train_loader, negative_count = make_train_loader(args, data_module, fold, epoch)
        iterator = (
            tqdm(
                train_loader,
                desc=f"Train repeat {repeat_id + 1} fold {fold_id + 1} epoch {epoch}",
                leave=False,
            )
            if args.show_progress
            else train_loader
        )
        train_loss, train_stats = train_epoch(model, iterator, optimizer, loss_fn, args)
        scheduler.step()

        should_eval = (epoch == args.epochs) or (epoch % eval_margin == 0)
        if should_eval:
            eval_stats, predictions = evaluate(model, test_loader, args, desc="Test")
            if best_predictions is None or eval_stats["aupr"] >= best["aupr"]:
                best = {
                    "auroc": eval_stats["auroc"],
                    "aupr": eval_stats["aupr"],
                    "acc": eval_stats["acc"],
                    "epoch": epoch,
                }
                best_predictions = predictions
            print(
                f"repeat={repeat_id + 1:02d} fold={fold_id + 1:02d} epoch={epoch:03d} "
                f"neg_n={negative_count} loss={train_loss:.4f} "
                f"train_acc={train_stats['acc']:.4f} test_acc={eval_stats['acc']:.4f} "
                f"auroc={eval_stats['auroc']:.4f} aupr={eval_stats['aupr']:.4f}"
            )

    return {
        "fold": fold_id + 1,
        "best_epoch": best["epoch"],
        "auroc": best["auroc"],
        "aupr": best["aupr"],
        "acc": best["acc"],
        "predictions": best_predictions,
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
    """Execute one K-fold cross-validation repetition with deterministic seeding."""
    repeat_seed = args.seed + repeat_id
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
