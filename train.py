"""Single-dataset K-fold cross-validation training entry point for RABIT."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import warnings

import pandas as pd

from config import get_args
from engine import resolve_result_dir, run_one_repeat
from metrics import format_mean_std, pooled_metrics
from utils import enable_deterministic_mode, print_args


def clone_args(args: argparse.Namespace) -> argparse.Namespace:
    return argparse.Namespace(**vars(args))


def flatten_fold_results(payloads):
    rows = []
    for payload in payloads:
        repeat = payload["repeat"]
        repeat_seed = payload["repeat_seed"]
        for fold in payload["fold_results"]:
            rows.append(
                {
                    "repeat": repeat,
                    "repeat_seed": repeat_seed,
                    "fold": fold["fold"],
                    "epoch": fold["best_epoch"],
                    "auroc": fold["auroc"],
                    "aupr": fold["aupr"],
                    "acc": fold["acc"],
                }
            )
    return rows


def flatten_predictions(payloads):
    rows = []
    for payload in payloads:
        repeat = payload["repeat"]
        repeat_seed = payload["repeat_seed"]
        for fold_prediction in payload["fold_predictions"]:
            fold = fold_prediction["fold"]
            best_epoch = fold_prediction["best_epoch"]
            for ingredient_id, target_id, label, score in zip(
                fold_prediction["ingredient_id"],
                fold_prediction["target_id"],
                fold_prediction["y_true"],
                fold_prediction["y_score"],
            ):
                rows.append(
                    {
                        "repeat": repeat,
                        "repeat_seed": repeat_seed,
                        "fold": fold,
                        "epoch": best_epoch,
                        "ingredient_index": ingredient_id,
                        "target_index": target_id,
                        "y_true": label,
                        "y_score": score,
                    }
                )
    return rows


def save_summary_outputs(args: argparse.Namespace, payloads, run_tag: str):
    output_dir = resolve_result_dir(args.result_dir)
    fold_rows = flatten_fold_results(payloads)
    prediction_rows = flatten_predictions(payloads)

    repeat_rows = [
        {
            "repeat": payload["repeat"],
            "repeat_seed": payload["repeat_seed"],
            "fold_mean_auroc": payload["mean_metrics"]["mean_auroc"],
            "fold_mean_aupr": payload["mean_metrics"]["mean_aupr"],
            "fold_mean_acc": payload["mean_metrics"]["mean_acc"],
            "fold_report_auroc": payload["report_metrics"]["auroc"],
            "fold_report_aupr": payload["report_metrics"]["aupr"],
            "fold_report_acc": payload["report_metrics"]["acc"],
            "pooled_auroc": payload["pooled_metrics"]["auroc"],
            "pooled_aupr": payload["pooled_metrics"]["aupr"],
            "pooled_acc": payload["pooled_metrics"]["acc"],
        }
        for payload in payloads
    ]

    overall = {
        "model_name": "RABIT",
        "dataset": args.dataset,
        "experiment": f"{args.repeats}_repeats_{args.K}_folds",
        "run_tag": run_tag,
        "hyperparameters": vars(args),
        "num_repeats": len(payloads),
        "num_folds_total": len(fold_rows),
        "num_prediction_rows": len(prediction_rows),
        "all_fold_report_metrics": {
            "auroc": format_mean_std([row["auroc"] for row in fold_rows]),
            "aupr": format_mean_std([row["aupr"] for row in fold_rows]),
            "acc": format_mean_std([row["acc"] for row in fold_rows]),
        },
        "repeat_mean_report_metrics": {
            "auroc": format_mean_std([row["fold_mean_auroc"] for row in repeat_rows]),
            "aupr": format_mean_std([row["fold_mean_aupr"] for row in repeat_rows]),
            "acc": format_mean_std([row["fold_mean_acc"] for row in repeat_rows]),
        },
        "pooled_metrics_all_predictions": pooled_metrics(
            [
                {
                    "predictions": {
                        "y_true": [row["y_true"] for row in prediction_rows],
                        "y_score": [row["y_score"] for row in prediction_rows],
                    }
                }
            ],
            args.threshold,
        ),
    }

    prefix = f"{args.dataset.lower()}_{args.repeats}x{args.K}"
    fold_csv = output_dir / f"{prefix}_fold_metrics_{run_tag}.csv"
    repeat_csv = output_dir / f"{prefix}_repeat_metrics_{run_tag}.csv"
    predictions_csv = output_dir / f"{prefix}_predictions_{run_tag}.csv"
    summary_json = output_dir / f"{prefix}_summary_{run_tag}.json"

    pd.DataFrame(fold_rows).to_csv(fold_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(repeat_rows).to_csv(repeat_csv, index=False, encoding="utf-8-sig")
    pd.DataFrame(prediction_rows).to_csv(predictions_csv, index=False, encoding="utf-8-sig")
    with summary_json.open("w", encoding="utf-8") as stream:
        json.dump(overall, stream, indent=2, ensure_ascii=False)

    print("saved:", fold_csv)
    print("saved:", repeat_csv)
    print("saved:", predictions_csv)
    print("saved:", summary_json)
    return overall


def main() -> int:
    warnings.filterwarnings("ignore")
    enable_deterministic_mode()
    args = get_args()
    print_args(args)

    run_tag = datetime.now().strftime("%Y%m%d%H%M%S")
    base_seed = args.seed
    payloads = []
    for repeat_id in range(args.repeats):
        repeat_args = clone_args(args)
        repeat_args.seed = base_seed
        payloads.append(run_one_repeat(repeat_args, repeat_id, run_tag))

    overall = save_summary_outputs(args, payloads, run_tag)
    print("========== Cross-Validation Summary ==========")
    print("dataset:", args.dataset)
    print("repeat-mean auroc:", overall["repeat_mean_report_metrics"]["auroc"])
    print("repeat-mean aupr:", overall["repeat_mean_report_metrics"]["aupr"])
    print("repeat-mean acc:", overall["repeat_mean_report_metrics"]["acc"])
    print("result_dir:", resolve_result_dir(args.result_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
