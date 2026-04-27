from __future__ import annotations

from typing import Any

import torch
from torch import nn


class TemporalAttentionPooling(nn.Module):
    """Attention pooling over the spectrogram time axis."""

    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.score = nn.Conv1d(feature_dim, 1, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Pool features with shape ``(batch, channels, time)``."""
        attention_logits = self.score(features)
        attention_weights = torch.softmax(attention_logits, dim=-1)
        return (features * attention_weights).sum(dim=-1)


class SpectrogramQuadrantClassifier(nn.Module):
    """Small CNN spectrogram classifier for joint valence/arousal quadrants."""

    def __init__(
        self,
        num_quadrants: int = 4,
        base_channels: int = 16,
        feature_dim: int = 128,
        dropout: float = 0.4,
        use_auxiliary_heads: bool = True,
    ) -> None:
        super().__init__()
        self.num_quadrants = num_quadrants
        self.use_auxiliary_heads = use_auxiliary_heads
        self.dropout = dropout

        self.encoder = nn.Sequential(
            self._conv_block(1, base_channels, pool=(2, 4)),
            self._conv_block(base_channels, base_channels * 2, pool=(2, 4)),
            self._conv_block(base_channels * 2, base_channels * 4, pool=(2, 4)),
            self._conv_block(base_channels * 4, feature_dim, pool=(2, 2)),
        )
        self.temporal_attention = TemporalAttentionPooling(feature_dim)
        pooled_dim = feature_dim * 3

        self.shared_head = nn.Sequential(
            nn.LayerNorm(pooled_dim),
            nn.Dropout(dropout),
            nn.Linear(pooled_dim, feature_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.quadrant_classifier = nn.Linear(feature_dim, num_quadrants)
        self.valence_classifier = nn.Linear(feature_dim, 1)
        self.arousal_classifier = nn.Linear(feature_dim, 1)

    @staticmethod
    def _conv_block(in_channels: int, out_channels: int, pool: tuple[int, int]) -> nn.Sequential:
        """Build one convolutional feature extraction block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=pool, stride=pool),
        )

    def forward(self, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return quadrant logits and optional auxiliary binary logits."""
        features_2d = self.encoder(images)
        features = features_2d.mean(dim=2)

        mean_pool = features.mean(dim=-1)
        max_pool = features.max(dim=-1).values
        attention_pool = self.temporal_attention(features)
        pooled = torch.cat([mean_pool, max_pool, attention_pool], dim=-1)

        hidden = self.shared_head(pooled)
        outputs: dict[str, torch.Tensor] = {
            "quadrant_logits": self.quadrant_classifier(hidden),
        }
        if self.use_auxiliary_heads:
            outputs["valence_logits"] = self.valence_classifier(hidden).squeeze(-1)
            outputs["arousal_logits"] = self.arousal_classifier(hidden).squeeze(-1)
        return outputs

    def get_config(self) -> dict[str, Any]:
        """Return model configuration needed to rebuild the module."""
        first_conv = self.encoder[0][0]
        classifier = self.quadrant_classifier
        return {
            "num_quadrants": self.num_quadrants,
            "base_channels": int(first_conv.out_channels),
            "feature_dim": int(classifier.in_features),
            "dropout": self.dropout,
            "use_auxiliary_heads": self.use_auxiliary_heads,
        }
