"""Multi-dataset 5x5 cross-validation benchmark runner for RABIT (HERB 2.0, HIT 2.0, BATMAN-TCM 2.0)."""

from __future__ import annotations

import argparse
import csv
import gc
import json
from pathlib import Path
import statistics
import time
from typing import Any, Dict, List, Sequence

import numpy as np
from openpyxl import Workbook

from config import CODE_DIR, DATASET_SPECS, build_parser, finalize_args, resolve_dataset_dir
from dataset import DataModule
from engine import train_one_fold
from metrics import count_parameters
from model import InteractionModel
from utils import enable_deterministic_mode


DATASETS = ("HERB", "HIT", "BATMAN")
SEEDS = (125, 126, 127, 128, 129)
PREDICTION_FIELDS = (
    "dataset",
    "repeat",
    "seed",
    "fold",
    "epoch",
    "ingredient_index",
    "target_index",
    "ingredient_id",
    "target_id",
    "y_true",
    "y_score",
)


def make_dataset_args(dataset_id: str, data_root: Path | None = None) -> argparse.Namespace:
    """Build formal 5x5 cross-validation hyperparameters for a specific dataset."""
    parser = build_parser()
    args = finalize_args(parser.parse_args(["--dataset", dataset_id]))
    if data_root is not None:
        args.data_dir = str(resolve_dataset_dir(dataset_id, data_root=data_root))
    args.K = 5
    args.repeats = len(SEEDS)
    args.epochs = 20
    args.batch_size = 256
    args.lr = 1.5e-4
    args.seqlen_ingredient_behavior = 16
    args.seqlen_target_behavior = 4
    args.num_heads = 8
    args.num_workers = 0
    args.drop_last = False
    args.show_progress = False
    return args


def verify_dataset_splits(dataset_ids: Sequence[str], data_root: Path | None = None) -> Dict[str, Any]:
    """Validate feature alignment and disjoint K-fold splits without running training."""
    report: Dict[str, Any] = {}
    for dataset_id in dataset_ids:
        args = make_dataset_args(dataset_id, data_root=data_root)
        args.seed = SEEDS[0]
        dm = DataModule(args)

        all_test_pos = []
        all_test_neg = []
        for fold_idx, fold in enumerate(dm.folds, start=1):
            pos_train = fold["pos_train"]
            pos_test = fold["pos_test"]
            test_neg = fold["test_negatives"]
            graph = fold["train_positive_matrix"]

            if int(graph.sum()) != len(pos_train):
                raise AssertionError(f"{dataset_id} fold {fold_idx}: training graph edge count mismatch.")
            if np.any(graph[pos_test[:, 0], pos_test[:, 1]] != 0):
                raise AssertionError(f"{dataset_id} fold {fold_idx}: test positives leaked into training graph.")

            pos_codes = pos_test[:, 0] * dm.num_targets + pos_test[:, 1]
            neg_codes = test_neg[:, 0] * dm.num_targets + test_neg[:, 1]
            all_test_pos.append(pos_codes)
            all_test_neg.append(neg_codes)

        concat_pos = np.concatenate(all_test_pos)
        concat_neg = np.concatenate(all_test_neg)
        if len(concat_pos) != len(np.unique(concat_pos)):
            raise AssertionError(f"{dataset_id}: duplicate test positive pairs across folds.")
        if len(concat_neg) != len(np.unique(concat_neg)):
            raise AssertionError(f"{dataset_id}: duplicate test negative pairs across folds.")

        dummy_model = InteractionModel(
            dm.ingredient_features,
            dm.target_features,
            dm.ingredient_similarity,
            dm.target_similarity,
            args,
        )
        report[dataset_id] = {
            "label": DATASET_SPECS[dataset_id]["label"],
            "data_dir": str(dm.data_dir),
            "num_ingredients": dm.num_ingredients,
            "num_targets": dm.num_targets,
            "ingredient_dim": int(dm.ingredient_features.shape[1]),
            "target_dim": int(dm.target_features.shape[1]),
            "positives": int(len(dm.positive_pairs)),
            "negatives": int(len(dm.negative_pairs)),
            "trainable_parameters": count_parameters(dummy_model),
        }
        del dm, dummy_model
        gc.collect()
    return report


def export_summary_excel(fold_records: List[Dict[str, Any]], output_excel: Path) -> None:
    """Export 3-sheet summary workbook (overall summary, per-repeat means, per-fold metrics)."""
    wb = Workbook()

    ws_sum = wb.active
    ws_sum.title = "Summary"
    ws_sum.append(["Dataset", "Folds", "Repeats", "ACC (Mean±SD)", "AUC (Mean±SD)", "AUPR (Mean±SD)"])

    ws_rep = wb.create_sheet("Repeat_Metrics")
    ws_rep.append(["Dataset", "Repeat", "Seed", "Folds", "ACC_Mean", "AUC_Mean", "AUPR_Mean"])

    ws_fold = wb.create_sheet("Fold_Metrics")
    ws_fold.append(["Dataset", "Repeat", "Seed", "Fold", "Epoch", "ACC", "AUC", "AUPR", "Seconds"])

    by_dataset: Dict[str, List[Dict[str, Any]]] = {}
    for rec in fold_records:
        by_dataset.setdefault(rec["dataset"], []).append(rec)
        ws_fold.append(
            [
                rec["dataset"],
                rec["repeat"],
                rec["seed"],
                rec["fold"],
                rec["epoch"],
                rec["acc"],
                rec["auroc"],
                rec["aupr"],
                round(rec["seconds"], 2),
            ]
        )

    for dataset_id in DATASETS:
        if dataset_id not in by_dataset:
            continue
        ds_rows = by_dataset[dataset_id]
        rep_accs, rep_aucs, rep_auprs = [], [], []
        for repeat_idx, seed in enumerate(SEEDS, start=1):
            r_rows = [r for r in ds_rows if r["repeat"] == repeat_idx]
            if not r_rows:
                continue
            m_acc = statistics.mean(r["acc"] for r in r_rows)
            m_auc = statistics.mean(r["auroc"] for r in r_rows)
            m_aupr = statistics.mean(r["aupr"] for r in r_rows)
            rep_accs.append(m_acc)
            rep_aucs.append(m_auc)
            rep_auprs.append(m_aupr)
            ws_rep.append([dataset_id, repeat_idx, seed, len(r_rows), m_acc, m_auc, m_aupr])

        sd_acc = statistics.stdev(rep_accs) if len(rep_accs) > 1 else 0.0
        sd_auc = statistics.stdev(rep_aucs) if len(rep_aucs) > 1 else 0.0
        sd_aupr = statistics.stdev(rep_auprs) if len(rep_auprs) > 1 else 0.0
        ws_sum.append(
            [
                DATASET_SPECS[dataset_id]["label"],
                len(ds_rows),
                len(rep_accs),
                f"{statistics.mean(rep_accs):.4f} ± {sd_acc:.4f}",
                f"{statistics.mean(rep_aucs):.4f} ± {sd_auc:.4f}",
                f"{statistics.mean(rep_auprs):.4f} ± {sd_aupr:.4f}",
            ]
        )

    output_excel.parent.mkdir(parents=True, exist_ok=True)
    wb.save(output_excel)


def run_benchmark(dataset_ids: Sequence[str], output_dir: Path, data_root: Path | None = None) -> None:
    """Execute 5 repetitions of 5-fold cross-validation across selected datasets."""
    enable_deterministic_mode()
    output_dir.mkdir(parents=True, exist_ok=True)
    all_fold_records: List[Dict[str, Any]] = []

    for dataset_id in dataset_ids:
        print(f"==================== Dataset: {DATASET_SPECS[dataset_id]['label']} ====================")
        for repeat_idx, seed in enumerate(SEEDS, start=1):
            args = make_dataset_args(dataset_id, data_root=data_root)
            args.seed = seed
            dm = DataModule(args)

            pred_csv = output_dir / dataset_id / "ROC_PR" / f"predictions_repeat_{repeat_idx:02d}.csv"
            pred_csv.parent.mkdir(parents=True, exist_ok=True)

            with pred_csv.open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=PREDICTION_FIELDS)
                writer.writeheader()

                for fold_id in range(args.K):
                    started = time.perf_counter()
                    fold_res = train_one_fold(args, dm, repeat_idx - 1, fold_id)
                    elapsed = time.perf_counter() - started

                    preds = fold_res["predictions"]
                    for ing_idx, tar_idx, y_true, y_score in zip(
                        preds["ingredient_id"],
                        preds["target_id"],
                        preds["y_true"],
                        preds["y_score"],
                    ):
                        writer.writerow(
                            {
                                "dataset": dataset_id,
                                "repeat": repeat_idx,
                                "seed": seed,
                                "fold": fold_id + 1,
                                "epoch": args.epochs,
                                "ingredient_index": int(ing_idx),
                                "target_index": int(tar_idx),
                                "ingredient_id": dm.ingredient_ids[int(ing_idx)],
                                "target_id": dm.target_ids[int(tar_idx)],
                                "y_true": int(y_true),
                                "y_score": float(y_score),
                            }
                        )

                    all_fold_records.append(
                        {
                            "dataset": dataset_id,
                            "repeat": repeat_idx,
                            "seed": seed,
                            "fold": fold_id + 1,
                            "epoch": args.epochs,
                            "acc": fold_res["acc"],
                            "auroc": fold_res["auroc"],
                            "aupr": fold_res["aupr"],
                            "seconds": elapsed,
                        }
                    )

            del dm
            gc.collect()

    summary_excel = output_dir / "main_experiments_summary.xlsx"
    export_summary_excel(all_fold_records, summary_excel)
    print(f"Saved benchmark summary workbook: {summary_excel}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run RABIT 5x5 cross-validation across HERB 2.0, HIT 2.0, and BATMAN-TCM 2.0.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASETS,
        default=list(DATASETS),
        help="Subset of datasets to evaluate.",
    )
    parser.add_argument(
        "--data_root",
        type=Path,
        default=None,
        help="Optional root directory containing Herb/, Hit/, and Batman/ folders.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=CODE_DIR / "results" / "main_experiments",
        help="Output directory for prediction CSVs and summary workbook.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate datasets, feature dimensions, and leak-free fold splits without training.",
    )
    options = parser.parse_args()

    if options.check:
        report = verify_dataset_splits(options.datasets, data_root=options.data_root)
        print(json.dumps({"status": "PASS", "datasets": report}, indent=2, ensure_ascii=False))
        return 0

    run_benchmark(options.datasets, options.output_dir.resolve(), data_root=options.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
