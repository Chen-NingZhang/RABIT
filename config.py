"""Configuration and command-line argument definitions for RABIT."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict


CODE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = CODE_DIR.parent if (CODE_DIR.parent / "Data").is_dir() else CODE_DIR

DATASET_SPECS: Dict[str, Dict[str, str]] = {
    "HERB": {
        "label": "HERB 2.0",
        "folder": "Herb",
        "target_feature_file": "herbtarget.csv",
    },
    "HIT": {
        "label": "HIT 2.0",
        "folder": "Hit",
        "target_feature_file": "herbtarget.csv",
    },
    "BATMAN": {
        "label": "BATMAN-TCM 2.0",
        "folder": "Batman",
        "target_feature_file": "herbtarget-1.csv",
    },
}


def resolve_dataset_dir(dataset_id: str, data_root: Path | None = None) -> Path:
    """Locate the directory containing processed CSV files for a dataset."""
    key = dataset_id.upper()
    if key not in DATASET_SPECS:
        raise ValueError(f"Unsupported dataset '{dataset_id}'. Expected one of {tuple(DATASET_SPECS)}.")

    spec = DATASET_SPECS[key]
    folder_candidates = (spec["folder"], key, key.lower())

    roots = []
    if data_root is not None:
        roots.append(Path(data_root))
    roots.extend([
        PROJECT_DIR / "Data",
        PROJECT_DIR / "data",
        CODE_DIR / "data",
        CODE_DIR / "Data",
        CODE_DIR.parent / "RABIT" / "Data",
    ])

    for root in roots:
        for sub in folder_candidates:
            candidate = root / sub
            if candidate.is_dir():
                return candidate.resolve()
        if key == "HERB" and (root / "interaction_matrix.csv").is_file():
            return root.resolve()

    default_target = (roots[0] / spec["folder"]).resolve()
    return default_target


def resolve_target_feature_file(data_dir: Path, dataset_id: str, requested: str = "") -> str:
    """Resolve the target feature CSV filename inside data_dir."""
    if requested and (data_dir / requested).is_file():
        return requested

    preferred = DATASET_SPECS[dataset_id.upper()]["target_feature_file"]
    for candidate in (preferred, "herbtarget.csv", "herbtarget-1.csv"):
        if (data_dir / candidate).is_file():
            return candidate
    return requested or preferred


def build_parser() -> argparse.ArgumentParser:
    """Construct the CLI argument parser for RABIT training and evaluation."""
    parser = argparse.ArgumentParser(
        description="RABIT: Reliability-Aware Bidirectional Learning for Ingredient-Target Interaction Prediction."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="HERB",
        choices=tuple(DATASET_SPECS),
        help="Benchmark dataset identifier (HERB, HIT, or BATMAN).",
    )
    parser.add_argument("--data_dir", type=str, default="", help="Directory containing processed dataset CSV files.")
    parser.add_argument(
        "--ingredient_feature_file",
        type=str,
        default="Comprehensive component characteristics.csv",
    )
    parser.add_argument("--target_feature_file", type=str, default="")
    parser.add_argument("--interaction_matrix_file", type=str, default="interaction_matrix.csv")

    parser.add_argument("-K", type=int, default=5, help="Number of cross-validation folds.")
    parser.add_argument("--repeats", type=int, default=5, help="Number of independent K-fold repetitions.")
    parser.add_argument("-seed", "--seed", dest="seed", type=int, default=125, help="Base random seed.")
    parser.add_argument("--result_dir", type=str, default="results/main", help="Output directory for run artifacts.")

    parser.add_argument("--seqlen_ingredient_behavior", type=int, default=16)
    parser.add_argument("--seqlen_target_behavior", type=int, default=4)
    parser.add_argument("--train_negative_ratio", type=float, default=1.0)
    parser.add_argument("--eval_negative_ratio", type=float, default=1.0)
    parser.add_argument(
        "--negative_sampling",
        type=str,
        default="random",
        choices=("random", "low_degree", "degree_balanced"),
    )

    parser.add_argument("--promote_embedding_dim", type=int, default=256)
    parser.add_argument("--ingredient_id_dim", type=int, default=0)
    parser.add_argument("--target_id_dim", type=int, default=0)
    parser.add_argument("--id_scale", type=float, default=0.15)
    parser.add_argument("--id_dropout", type=float, default=0.3)
    parser.add_argument("--num_heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--rgrw_rating_scale", type=float, default=0.5)
    parser.add_argument("--rgrw_similarity_weight", type=float, default=1.0)
    parser.add_argument("--rgrw_center_weight", type=float, default=0.5)
    parser.add_argument("--rgrw_specificity_weight", type=float, default=0.2)
    parser.add_argument("--prediction_hidden_dim", type=int, default=384)
    parser.add_argument("--degree_bias_scale", type=float, default=1.0)

    parser.add_argument("--disable_input_features", action="store_true")
    parser.add_argument("--use_mlp_feature_prototype_encoder", action="store_true")
    parser.add_argument("--disable_rgrw", action="store_true")
    parser.add_argument("--disable_behavior_sequence", action="store_true")
    parser.add_argument("--disable_ingredient_behavior_side", action="store_true")
    parser.add_argument("--disable_target_behavior_side", action="store_true")
    parser.add_argument("--disable_attention_encoder", action="store_true")
    parser.add_argument("--disable_similarity_fusion", action="store_true")
    parser.add_argument("--disable_degree_bias", action="store_true")

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--weight_decay", type=float, default=2e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.03)
    parser.add_argument("--max_grad_norm", type=float, default=5.0)
    parser.add_argument("--eval_margin", type=int, default=20)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--drop_last", action="store_true")
    parser.add_argument("--show_progress", action="store_true")
    return parser


def finalize_args(args: argparse.Namespace) -> argparse.Namespace:
    """Fill dataset-dependent default paths on parsed arguments."""
    dataset_id = getattr(args, "dataset", "HERB").upper()
    args.dataset = dataset_id

    if not getattr(args, "data_dir", "") or args.data_dir == ".":
        data_dir = resolve_dataset_dir(dataset_id)
    else:
        data_dir = Path(args.data_dir).expanduser().resolve()
    args.data_dir = str(data_dir)
    args.target_feature_file = resolve_target_feature_file(
        data_dir,
        dataset_id,
        getattr(args, "target_feature_file", ""),
    )
    return args


def get_args(argv=None) -> argparse.Namespace:
    """Parse CLI arguments and resolve dataset paths."""
    parser = build_parser()
    return finalize_args(parser.parse_args(argv))
