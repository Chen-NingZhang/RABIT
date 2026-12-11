"""Neural architecture of RABIT for ingredient-target interaction prediction."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class PrototypeEncoder(nn.Module):
    """Two-layer MLP feature projector."""

    def __init__(self, input_dim: int, prototype_dim: int, dropout: float) -> None:
        super().__init__()
        hidden_dim = max(prototype_dim * 2, 512)
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, prototype_dim),
            nn.BatchNorm1d(prototype_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape[:-1]
        flat = x.reshape(-1, x.size(-1))
        encoded = self.network(flat)
        return encoded.reshape(*original_shape, encoded.size(-1))


class SimpleFeatureProjector(nn.Module):
    """LayerNorm-Linear shared feature projection module."""

    def __init__(self, input_dim: int, prototype_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, prototype_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape[:-1]
        flat = x.reshape(-1, x.size(-1))
        encoded = self.network(flat)
        return encoded.reshape(*original_shape, encoded.size(-1))


class AlignLayer(nn.Module):
    """Entity alignment network integrating projected features and identity embeddings."""

    def __init__(self, prototype_dim: int, id_dim: int, dropout: float) -> None:
        super().__init__()
        input_dim = prototype_dim + id_dim
        hidden_dim = max(int(input_dim * 0.75), 128)
        output_dim = int(input_dim / 2)
        self.output_dim = output_dim
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
        )

    def forward(self, prototype: torch.Tensor, identity: torch.Tensor) -> torch.Tensor:
        return self.network(torch.cat([prototype, identity], dim=1))


class FusionLayer(nn.Module):
    """Neighbor feature fusion module combining projected features with entity similarity."""

    def __init__(self, prototype_dim: int, dropout: float) -> None:
        super().__init__()
        hidden_dim = max(int(prototype_dim * 1.5), 256)
        self.network = nn.Sequential(
            nn.Linear(prototype_dim * 2, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, prototype_dim),
            nn.BatchNorm1d(prototype_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape[:-1]
        flat = x.reshape(-1, x.size(-1))
        fused = self.network(flat)
        return fused.reshape(*original_shape, fused.size(-1))


class DimensionalityReductionLayer(nn.Module):
    """Dimensionality reduction network prior to neighbor identity embedding concatenation."""

    def __init__(self, prototype_dim: int, id_dim: int, dropout: float) -> None:
        super().__init__()
        output_dim = prototype_dim - id_dim
        if output_dim <= 0:
            raise ValueError("prototype_dim must be strictly larger than id_dim.")
        hidden_dim = max(int(0.9 * prototype_dim), 128)
        self.network = nn.Sequential(
            nn.Linear(prototype_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.BatchNorm1d(output_dim),
            nn.ReLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape[:-1]
        flat = x.reshape(-1, x.size(-1))
        reduced = self.network(flat)
        return reduced.reshape(*original_shape, reduced.size(-1))


class BehaviorSequenceEncoder(nn.Module):
    """Multi-head self-attention encoder and reliability-guided attention pooling."""

    def __init__(self, prototype_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.attention = nn.MultiheadAttention(
            embed_dim=prototype_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm_1 = nn.LayerNorm(prototype_dim)
        self.norm_2 = nn.LayerNorm(prototype_dim)
        self.ffn = nn.Sequential(
            nn.Linear(prototype_dim, prototype_dim * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(prototype_dim * 2, prototype_dim),
        )
        self.pool_query = nn.Parameter(torch.randn(prototype_dim) * 0.02)
        self.dropout = nn.Dropout(dropout)

    def pool_only(
        self,
        sequence: torch.Tensor,
        pad_mask: torch.Tensor,
        token_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Aggregate neighbor representations via reliability-guided attention pooling."""
        sequence = sequence.masked_fill(pad_mask.unsqueeze(-1), 0.0)
        score = torch.matmul(sequence, self.pool_query)
        if token_bias is not None:
            score = score + token_bias
        score = score.masked_fill(pad_mask, -1e4)
        has_neighbor = (~pad_mask).any(dim=1, keepdim=True)
        weight = torch.softmax(score, dim=1) * (~pad_mask).float()
        weight = weight / weight.sum(dim=1, keepdim=True).clamp_min(1e-6)
        context = torch.bmm(weight.unsqueeze(1), sequence).squeeze(1)
        return torch.where(has_neighbor, context, torch.zeros_like(context))

    def forward(
        self,
        sequence: torch.Tensor,
        pad_mask: torch.Tensor,
        token_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        all_pad = pad_mask.all(dim=1)
        safe_pad_mask = pad_mask.clone()
        if all_pad.any():
            safe_pad_mask[all_pad, 0] = False

        attended, _ = self.attention(sequence, sequence, sequence, key_padding_mask=safe_pad_mask)
        sequence = self.norm_1(sequence + self.dropout(attended))
        sequence = self.norm_2(sequence + self.dropout(self.ffn(sequence)))
        return self.pool_only(sequence, pad_mask, token_bias=token_bias)


class PredictionLayer(nn.Module):
    """MLP interaction classifier."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float) -> None:
        super().__init__()
        mid_dim = max(hidden_dim // 2, 128)
        self.network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, mid_dim),
            nn.BatchNorm1d(mid_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class InteractionModel(nn.Module):
    """RABIT model for ingredient-target interaction prediction."""

    def __init__(
        self,
        ingredient_features: np.ndarray,
        target_features: np.ndarray,
        ingredient_similarity: np.ndarray,
        target_similarity: np.ndarray,
        args,
    ) -> None:
        super().__init__()
        self.args = args
        self.prototype_dim = args.promote_embedding_dim
        self.disable_input_features = getattr(args, "disable_input_features", False)
        self.use_mlp_feature_prototype_encoder = getattr(args, "use_mlp_feature_prototype_encoder", False)
        self.disable_behavior_sequence = getattr(args, "disable_behavior_sequence", False)
        self.disable_ingredient_behavior_side = getattr(args, "disable_ingredient_behavior_side", False)
        self.disable_target_behavior_side = getattr(args, "disable_target_behavior_side", False)
        self.disable_attention_encoder = getattr(args, "disable_attention_encoder", False)
        self.disable_similarity_fusion = getattr(args, "disable_similarity_fusion", False)
        self.disable_degree_bias = getattr(args, "disable_degree_bias", False)

        self.num_ingredients = ingredient_features.shape[0]
        self.num_targets = target_features.shape[0]
        self.ingredient_pad_idx = self.num_ingredients
        self.target_pad_idx = self.num_targets

        ingredient_pad = torch.zeros(1, ingredient_features.shape[1], dtype=torch.float32)
        target_pad = torch.zeros(1, target_features.shape[1], dtype=torch.float32)
        ing_feat_tensor = torch.cat(
            [torch.tensor(ingredient_features, dtype=torch.float32), ingredient_pad],
            dim=0,
        )
        tar_feat_tensor = torch.cat(
            [torch.tensor(target_features, dtype=torch.float32), target_pad],
            dim=0,
        )
        self.register_buffer("ingredient_features", ing_feat_tensor)
        self.register_buffer("target_features", tar_feat_tensor)
        self.register_buffer(
            "ingredient_similarity",
            torch.tensor(self._pad_similarity(ingredient_similarity), dtype=torch.float32),
        )
        self.register_buffer(
            "target_similarity",
            torch.tensor(self._pad_similarity(target_similarity), dtype=torch.float32),
        )

        default_ingredient_id_dim = int(math.sqrt(self.num_ingredients))
        default_target_id_dim = int(math.sqrt(self.num_targets))
        self.ingredient_id_dim = args.ingredient_id_dim if args.ingredient_id_dim > 0 else default_ingredient_id_dim
        self.target_id_dim = args.target_id_dim if args.target_id_dim > 0 else default_target_id_dim

        self.ingredient_embedding = nn.Embedding(
            self.num_ingredients + 1,
            self.ingredient_id_dim,
            padding_idx=self.ingredient_pad_idx,
        )
        self.target_embedding = nn.Embedding(
            self.num_targets + 1,
            self.target_id_dim,
            padding_idx=self.target_pad_idx,
        )
        self.id_dropout = nn.Dropout(args.id_dropout)

        if self.use_mlp_feature_prototype_encoder:
            self.ingredient_prototype_encoder = PrototypeEncoder(
                ing_feat_tensor.shape[1],
                self.prototype_dim,
                args.dropout,
            )
            self.target_prototype_encoder = PrototypeEncoder(
                tar_feat_tensor.shape[1],
                self.prototype_dim,
                args.dropout,
            )
        else:
            self.ingredient_prototype_encoder = SimpleFeatureProjector(
                ing_feat_tensor.shape[1],
                self.prototype_dim,
            )
            self.target_prototype_encoder = SimpleFeatureProjector(
                tar_feat_tensor.shape[1],
                self.prototype_dim,
            )

        self.ingredient_align = AlignLayer(self.prototype_dim, self.ingredient_id_dim, args.dropout)
        self.target_align = AlignLayer(self.prototype_dim, self.target_id_dim, args.dropout)

        self.ingredient_fusion = FusionLayer(self.prototype_dim, args.dropout)
        self.target_fusion = FusionLayer(self.prototype_dim, args.dropout)
        self.ingredient_reduce = DimensionalityReductionLayer(self.prototype_dim, self.ingredient_id_dim, args.dropout)
        self.target_reduce = DimensionalityReductionLayer(self.prototype_dim, self.target_id_dim, args.dropout)
        self.behavior_encoder = BehaviorSequenceEncoder(
            self.prototype_dim,
            args.num_heads,
            args.dropout,
        )

        self.ingredient_bias = nn.Embedding(self.num_ingredients + 1, 1, padding_idx=self.ingredient_pad_idx)
        self.target_bias = nn.Embedding(self.num_targets + 1, 1, padding_idx=self.target_pad_idx)
        nn.init.zeros_(self.ingredient_bias.weight)
        nn.init.zeros_(self.target_bias.weight)

        prediction_input_dim = self.ingredient_align.output_dim + self.prototype_dim + self.target_align.output_dim
        self.prediction = PredictionLayer(prediction_input_dim, args.prediction_hidden_dim, args.dropout)

    @staticmethod
    def _pad_similarity(similarity: np.ndarray) -> np.ndarray:
        similarity = np.asarray(similarity, dtype=np.float32)
        padded = np.zeros((similarity.shape[0] + 1, similarity.shape[1] + 1), dtype=np.float32)
        padded[:-1, :-1] = similarity
        return padded

    def _ingredient_prototype(self, ids: torch.Tensor) -> torch.Tensor:
        if self.disable_input_features:
            return torch.zeros(
                *ids.shape,
                self.prototype_dim,
                dtype=self.ingredient_features.dtype,
                device=ids.device,
            )
        return self.ingredient_prototype_encoder(self.ingredient_features[ids])

    def _target_prototype(self, ids: torch.Tensor) -> torch.Tensor:
        if self.disable_input_features:
            return torch.zeros(
                *ids.shape,
                self.prototype_dim,
                dtype=self.target_features.dtype,
                device=ids.device,
            )
        return self.target_prototype_encoder(self.target_features[ids])

    def _ingredient_feature(self, ids: torch.Tensor) -> torch.Tensor:
        prototype = self._ingredient_prototype(ids)
        identity = self.id_dropout(self.ingredient_embedding(ids)) * self.args.id_scale
        return self.ingredient_align(prototype, identity)

    def _target_feature(self, ids: torch.Tensor) -> torch.Tensor:
        prototype = self._target_prototype(ids)
        identity = self.id_dropout(self.target_embedding(ids)) * self.args.id_scale
        return self.target_align(prototype, identity)

    def _ingredient_behavior_feature(self, behavior_ids: torch.Tensor, ingredient_id: torch.Tensor):
        prototype = self._ingredient_prototype(behavior_ids)
        similarity = self.ingredient_similarity[ingredient_id.unsqueeze(1), behavior_ids].unsqueeze(-1)
        if self.disable_similarity_fusion or self.disable_input_features:
            similarity = torch.zeros_like(similarity)
        fusion_input = torch.cat([prototype, similarity.expand(-1, -1, self.prototype_dim)], dim=-1)
        if self.disable_input_features:
            reduced = torch.zeros(
                *behavior_ids.shape,
                self.prototype_dim - self.ingredient_id_dim,
                dtype=prototype.dtype,
                device=prototype.device,
            )
        else:
            fused = self.ingredient_fusion(fusion_input)
            reduced = self.ingredient_reduce(fused)
        identity = self.id_dropout(self.ingredient_embedding(behavior_ids)) * self.args.id_scale
        behavior_feature = torch.cat([reduced, identity], dim=-1)
        mask = behavior_ids != self.ingredient_pad_idx
        return behavior_feature * mask.unsqueeze(-1), mask

    def _target_behavior_feature(self, behavior_ids: torch.Tensor, target_id: torch.Tensor):
        prototype = self._target_prototype(behavior_ids)
        similarity = self.target_similarity[target_id.unsqueeze(1), target_ids := behavior_ids].unsqueeze(-1)
        if self.disable_similarity_fusion or self.disable_input_features:
            similarity = torch.zeros_like(similarity)
        fusion_input = torch.cat([prototype, similarity.expand(-1, -1, self.prototype_dim)], dim=-1)
        if self.disable_input_features:
            reduced = torch.zeros(
                *target_ids.shape,
                self.prototype_dim - self.target_id_dim,
                dtype=prototype.dtype,
                device=prototype.device,
            )
        else:
            fused = self.target_fusion(fusion_input)
            reduced = self.target_reduce(fused)
        identity = self.id_dropout(self.target_embedding(target_ids)) * self.args.id_scale
        behavior_feature = torch.cat([reduced, identity], dim=-1)
        mask = target_ids != self.target_pad_idx
        return behavior_feature * mask.unsqueeze(-1), mask

    def forward(self, batch) -> torch.Tensor:
        dev = self.ingredient_features.device
        ingredient_id = batch[0].to(dev)
        ingredient_behavior = batch[1].to(dev)
        ingredient_rating = batch[2].to(dev)
        target_id = batch[3].to(dev)
        target_behavior = batch[4].to(dev)
        target_rating = batch[5].to(dev)

        ingredient_feature = self._ingredient_feature(ingredient_id)
        target_feature = self._target_feature(target_id)

        if self.disable_behavior_sequence:
            behavior_context = torch.zeros(
                ingredient_feature.size(0),
                self.prototype_dim,
                dtype=ingredient_feature.dtype,
                device=dev,
            )
        else:
            if self.disable_ingredient_behavior_side:
                ingredient_behavior_feature = torch.zeros(
                    ingredient_behavior.size(0),
                    ingredient_behavior.size(1),
                    self.prototype_dim,
                    dtype=ingredient_feature.dtype,
                    device=dev,
                )
                ingredient_mask = torch.zeros_like(ingredient_behavior, dtype=torch.bool)
            else:
                ingredient_behavior_feature, ingredient_mask = self._ingredient_behavior_feature(
                    ingredient_behavior,
                    ingredient_id,
                )

            if self.disable_target_behavior_side:
                target_behavior_feature = torch.zeros(
                    target_behavior.size(0),
                    target_behavior.size(1),
                    self.prototype_dim,
                    dtype=target_feature.dtype,
                    device=dev,
                )
                target_mask = torch.zeros_like(target_behavior, dtype=torch.bool)
            else:
                target_behavior_feature, target_mask = self._target_behavior_feature(
                    target_behavior,
                    target_id,
                )

            behavior_sequence = torch.cat([ingredient_behavior_feature, target_behavior_feature], dim=1)
            pad_mask = torch.cat([~ingredient_mask, ~target_mask], dim=1)
            token_bias = torch.cat([ingredient_rating, target_rating], dim=1)

            if self.disable_attention_encoder:
                behavior_context = self.behavior_encoder.pool_only(
                    behavior_sequence,
                    pad_mask,
                    token_bias=token_bias,
                )
            else:
                behavior_context = self.behavior_encoder(
                    behavior_sequence,
                    pad_mask,
                    token_bias=token_bias,
                )

        prediction_input = torch.cat([ingredient_feature, behavior_context, target_feature], dim=1)
        prediction = self.prediction(prediction_input)
        if self.disable_degree_bias:
            bias = torch.zeros_like(prediction)
        else:
            bias = self.ingredient_bias(ingredient_id) + self.target_bias(target_id)
        return prediction + bias
