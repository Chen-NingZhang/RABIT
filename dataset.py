"""Dataset loading, disjoint K-fold partitioning, and reliability-guided neighbor sampling."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import KFold
from torch.utils import data


def _read_csv_auto(path: Path, **kwargs) -> pd.DataFrame:
    """Read a CSV file with UTF-8 BOM and GB18030 encoding fallback."""
    last_error = None
    for encoding in ("utf-8-sig", "gb18030"):
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise ValueError(f"Unable to decode CSV file: {path}") from last_error


class DataModule:
    """Load entity features and interaction matrix and build leak-free K-fold splits."""

    def __init__(self, args) -> None:
        self.args = args
        self.data_dir = Path(args.data_dir)

        ingredient_df = _read_csv_auto(self.data_dir / args.ingredient_feature_file)
        interaction_df = _read_csv_auto(self.data_dir / args.interaction_matrix_file, index_col=0)
        target_df = _read_csv_auto(self.data_dir / args.target_feature_file)

        ing_id_col = ingredient_df.columns[0]
        tar_id_col = target_df.columns[0]
        ingredient_df[ing_id_col] = ingredient_df[ing_id_col].astype(str).str.strip()
        target_df[tar_id_col] = target_df[tar_id_col].astype(str).str.strip()
        matrix_ingredient_ids = interaction_df.index.astype(str).str.strip().tolist()
        self.target_ids = interaction_df.columns.astype(str).str.strip().tolist()

        if ingredient_df.iloc[:, 0].tolist() != matrix_ingredient_ids:
            missing_ings = sorted(set(matrix_ingredient_ids) - set(ingredient_df.iloc[:, 0]))
            if missing_ings:
                raise ValueError(f"Missing ingredient feature rows for {len(missing_ings)} ingredients.")
            ingredient_df = ingredient_df.set_index(ingredient_df.columns[0]).loc[matrix_ingredient_ids].reset_index()
        self.ingredient_ids = matrix_ingredient_ids

        missing_targets = sorted(set(self.target_ids) - set(target_df.iloc[:, 0]))
        if missing_targets:
            raise ValueError(f"Missing target feature rows for {len(missing_targets)} targets.")

        target_df = target_df.set_index(target_df.columns[0]).loc[self.target_ids].reset_index()

        raw_ingredient_features = ingredient_df.iloc[:, 1:].to_numpy(dtype=np.float32)
        raw_target_features = target_df.iloc[:, 1:].to_numpy(dtype=np.float32)
        self.interaction_matrix = interaction_df.to_numpy(dtype=np.float32)

        self.ingredient_features = self._standardize(raw_ingredient_features)
        self.target_features = self._standardize(raw_target_features)
        self.ingredient_similarity = self._cosine_similarity(self.ingredient_features)
        self.target_similarity = self._cosine_similarity(self.target_features)

        self.num_ingredients, self.num_targets = self.interaction_matrix.shape
        self.ingredient_pad_idx = self.num_ingredients
        self.target_pad_idx = self.num_targets

        self.positive_pairs = np.argwhere(self.interaction_matrix == 1)
        self.negative_pairs = np.argwhere(self.interaction_matrix == 0)
        self.folds = self._make_folds()

    @staticmethod
    def _standardize(features: np.ndarray) -> np.ndarray:
        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True)
        std[std < 1e-6] = 1.0
        return (features - mean) / std

    @staticmethod
    def _cosine_similarity(features: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(features, axis=1, keepdims=True)
        norm[norm < 1e-6] = 1.0
        normalized = features / norm
        similarity = normalized @ normalized.T
        return np.clip(similarity, -1.0, 1.0).astype(np.float32)

    def _make_folds(self) -> List[Dict[str, Any]]:
        kfold = KFold(n_splits=self.args.K, shuffle=True, random_state=self.args.seed)
        positive_splits = list(kfold.split(self.positive_pairs))

        rng = np.random.default_rng(self.args.seed)
        shuffled_negatives = self.negative_pairs.copy()
        rng.shuffle(shuffled_negatives)

        total_test_negatives = sum(
            int(len(test_idx) * self.args.eval_negative_ratio) for _, test_idx in positive_splits
        )
        if total_test_negatives > len(shuffled_negatives):
            raise ValueError("Insufficient unknown pairs to construct disjoint test negative sets.")

        folds: List[Dict[str, Any]] = []
        negative_offset = 0
        for train_idx, test_idx in positive_splits:
            pos_train = self.positive_pairs[train_idx]
            pos_test = self.positive_pairs[test_idx]

            test_negative_count = int(len(pos_test) * self.args.eval_negative_ratio)
            next_offset = negative_offset + test_negative_count
            test_negatives = shuffled_negatives[negative_offset:next_offset]

            train_mask = np.ones(len(shuffled_negatives), dtype=bool)
            train_mask[negative_offset:next_offset] = False
            train_negative_pool = shuffled_negatives[train_mask]
            negative_offset = next_offset

            test_pairs = np.concatenate([pos_test, test_negatives], axis=0)
            test_labels = np.concatenate(
                [
                    np.ones(len(pos_test), dtype=np.float32),
                    np.zeros(len(test_negatives), dtype=np.float32),
                ]
            )

            train_positive_matrix = np.zeros_like(self.interaction_matrix, dtype=np.float32)
            train_positive_matrix[pos_train[:, 0], pos_train[:, 1]] = 1.0

            folds.append(
                {
                    "pos_train": pos_train,
                    "pos_test": pos_test,
                    "test_negatives": test_negatives,
                    "train_negative_pool": train_negative_pool,
                    "test_pairs": test_pairs,
                    "test_labels": test_labels,
                    "train_positive_matrix": train_positive_matrix,
                }
            )
        return folds

    def sample_negatives(self, fold: Dict[str, Any], count: int, rng: np.random.Generator) -> np.ndarray:
        pool = fold["train_negative_pool"]
        if self.args.negative_sampling == "random":
            if len(pool) > count:
                choice = rng.choice(len(pool), size=count, replace=False)
                return pool[choice]
            return pool[:count]

        train_positive_matrix = fold["train_positive_matrix"]
        ingredient_degrees = train_positive_matrix.sum(axis=1)
        target_degrees = train_positive_matrix.sum(axis=0)
        score = ingredient_degrees[pool[:, 0]] + target_degrees[pool[:, 1]]

        if self.args.negative_sampling == "low_degree":
            order = np.argsort(score, kind="stable")
        elif self.args.negative_sampling == "degree_balanced":
            order = np.argsort(np.abs(score - np.median(score)), kind="stable")
        else:
            raise ValueError("negative_sampling must be 'random', 'low_degree', or 'degree_balanced'.")
        return pool[order[:count]]

    def make_train_fold(self, fold: Dict[str, Any], negative_pairs: np.ndarray) -> Dict[str, Any]:
        train_pairs = np.concatenate([fold["pos_train"], negative_pairs], axis=0)
        train_labels = np.concatenate(
            [
                np.ones(len(fold["pos_train"]), dtype=np.float32),
                np.zeros(len(negative_pairs), dtype=np.float32),
            ]
        )
        return {
            "train_pairs": train_pairs,
            "train_labels": train_labels,
            "train_positive_matrix": fold["train_positive_matrix"],
        }


class InteractionDataset(data.Dataset):
    """Construct candidate pair samples with reliability-selected bidirectional neighbor sequences."""

    def __init__(
        self,
        data_module: DataModule,
        fold: Dict[str, Any],
        split: str,
        pairs: np.ndarray | None = None,
        labels: np.ndarray | None = None,
        shuffle: bool = True,
        precompute: bool = True,
    ) -> None:
        self.data_module = data_module
        self.args = data_module.args
        self.train_positive_matrix = fold["train_positive_matrix"]

        self.ingredient_to_targets = [
            np.where(self.train_positive_matrix[ingredient_id, :] == 1)[0].tolist()
            for ingredient_id in range(self.data_module.num_ingredients)
        ]
        self.target_to_ingredients = [
            np.where(self.train_positive_matrix[:, target_id] == 1)[0].tolist()
            for target_id in range(self.data_module.num_targets)
        ]

        self.ingredient_degree = self.train_positive_matrix.sum(axis=1).astype(np.float32)
        self.target_degree = self.train_positive_matrix.sum(axis=0).astype(np.float32)
        self.ingredient_set_center = self._build_set_center(
            self.target_to_ingredients,
            self.data_module.ingredient_similarity,
        )
        self.target_set_center = self._build_set_center(
            self.ingredient_to_targets,
            self.data_module.target_similarity,
        )

        if pairs is not None and labels is not None:
            pairs = np.asarray(pairs)
            labels = np.asarray(labels, dtype=np.float32)
            if shuffle:
                order = list(range(len(pairs)))
                random.shuffle(order)
                pairs = pairs[order]
                labels = labels[order]
        elif split == "train":
            pairs = fold["train_pairs"]
            labels = fold["train_labels"]
            if shuffle:
                order = list(range(len(pairs)))
                random.shuffle(order)
                pairs = pairs[order]
                labels = labels[order]
        elif split == "test":
            pairs = fold["test_pairs"]
            labels = fold["test_labels"]
        else:
            raise ValueError("split must be 'train' or 'test'.")

        self.pairs = pairs
        self.labels = labels
        self.samples = None
        if precompute:
            self.samples = [
                self._build_sample(int(pair[0]), int(pair[1]), float(label))
                for pair, label in zip(self.pairs, self.labels)
            ]

    @staticmethod
    def _build_set_center(entity_sets: Sequence[Sequence[int]], similarity: np.ndarray) -> List[Dict[int, float]]:
        centers: List[Dict[int, float]] = []
        for members in entity_sets:
            if len(members) <= 1:
                centers.append({})
                continue
            sub_similarity = similarity[np.ix_(members, members)].astype(np.float32)
            center_score = (sub_similarity.sum(axis=1) - 1.0) / max(len(members) - 1, 1)
            centers.append({int(member): float(score) for member, score in zip(members, center_score)})
        return centers

    def _reliability_select(
        self,
        sequence: Sequence[int],
        max_len: int,
        pad_idx: int,
        similarity_row: np.ndarray,
        set_center: Dict[int, float],
        degree: np.ndarray,
    ):
        neighbors = list(sequence)
        if getattr(self.args, "disable_rgrw", False):
            if len(neighbors) >= max_len:
                selected = neighbors[:max_len]
            else:
                selected = neighbors + [pad_idx] * (max_len - len(neighbors))
            return selected, [0.0] * max_len

        if neighbors:
            scores = []
            for idx in neighbors:
                if getattr(self.args, "disable_input_features", False):
                    similarity_score = 0.0
                    center_score = 0.0
                else:
                    similarity_score = float(similarity_row[idx])
                    center_score = float(set_center.get(idx, 0.0))
                degree_penalty = -0.5 * float(np.log1p(float(degree[idx])))
                score = (
                    self.args.rgrw_similarity_weight * similarity_score
                    + self.args.rgrw_center_weight * center_score
                    + self.args.rgrw_specificity_weight * degree_penalty
                )
                scores.append(score)
            order = np.argsort(np.asarray(scores, dtype=np.float32), kind="stable")[::-1]
            neighbors = [neighbors[int(i)] for i in order]
            scores = [scores[int(i)] for i in order]
        else:
            scores = []

        if len(neighbors) >= max_len:
            selected = neighbors[:max_len]
            selected_scores = scores[:max_len]
        else:
            selected = neighbors + [pad_idx] * (max_len - len(neighbors))
            selected_scores = scores + [0.0] * (max_len - len(scores))

        normalized_scores = self._normalize_scores(selected_scores, selected, pad_idx)
        return selected, normalized_scores

    def _normalize_scores(self, scores: Sequence[float], sequence: Sequence[int], pad_idx: int) -> List[float]:
        normalized = np.zeros(len(scores), dtype=np.float32)
        valid_idx = [idx for idx, entity_id in enumerate(sequence) if entity_id != pad_idx]
        if not valid_idx:
            return normalized.tolist()

        values = np.asarray([scores[idx] for idx in valid_idx], dtype=np.float32)
        if len(values) > 1:
            values = (values - values.mean()) / (values.std() + 1e-6)
        else:
            values = np.zeros_like(values)
        values = np.clip(values, -3.0, 3.0) * self.args.rgrw_rating_scale
        for output_idx, value in zip(valid_idx, values):
            normalized[output_idx] = float(value)
        return normalized.tolist()

    def _build_sample(self, ingredient_id: int, target_id: int, label: float):
        ingredient_behavior = list(self.target_to_ingredients[target_id])
        target_behavior = list(self.ingredient_to_targets[ingredient_id])

        if ingredient_id in ingredient_behavior:
            ingredient_behavior.remove(ingredient_id)
        if target_id in target_behavior:
            target_behavior.remove(target_id)

        ingredient_behavior, ingredient_rating = self._reliability_select(
            ingredient_behavior,
            self.args.seqlen_ingredient_behavior,
            self.data_module.ingredient_pad_idx,
            self.data_module.ingredient_similarity[ingredient_id],
            self.ingredient_set_center[target_id],
            self.ingredient_degree,
        )
        target_behavior, target_rating = self._reliability_select(
            target_behavior,
            self.args.seqlen_target_behavior,
            self.data_module.target_pad_idx,
            self.data_module.target_similarity[target_id],
            self.target_set_center[ingredient_id],
            self.target_degree,
        )

        return (
            ingredient_id,
            torch.tensor(ingredient_behavior, dtype=torch.long),
            torch.tensor(ingredient_rating, dtype=torch.float32),
            target_id,
            torch.tensor(target_behavior, dtype=torch.long),
            torch.tensor(target_rating, dtype=torch.float32),
            label,
            torch.tensor(ingredient_rating, dtype=torch.float32),
            torch.tensor(target_rating, dtype=torch.float32),
        )

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, item: int):
        if self.samples is not None:
            return self.samples[item]
        pair = self.pairs[item]
        label = self.labels[item]
        return self._build_sample(int(pair[0]), int(pair[1]), float(label))
