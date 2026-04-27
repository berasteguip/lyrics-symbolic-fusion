from __future__ import annotations

import torch
from torch import nn


class LocalTokenEmbedding(nn.Module):
    """
    Embedding module for local MIDI tokens.

    Expected token format:
        (bar, position, duration, pitch_class, octave, velocity)

    Input shape:
        (batch_size, seq_len, 6)

    Output shape:
        (batch_size, seq_len, attribute_embedding_dim)
    """

    def __init__(
        self,
        max_bar: int = 512,
        max_position: int = 16,
        max_duration: int = 128,
        max_pitch_class: int = 12,
        max_octave: int = 11,
        max_velocity: int = 128,
        attribute_embedding_dim: int = 3,    # n
        general_embedding_dim: int = 64,    # m
    ) -> None:
        """
        Initialize the embedding layers used for local symbolic tokens.

        Args:
            - max_bar (int): Maximum supported bar index.
            - max_position (int): Maximum supported intra-bar position index.
            - max_duration (int): Maximum supported quantized duration.
            - max_pitch_class (int): Maximum supported pitch-class value.
            - max_octave (int): Maximum supported octave value.
            - max_velocity (int): Maximum supported velocity value.
            - attribute_embedding_dim (int): Embedding size used for each token attribute.
            - general_embedding_dim (int): Output size of the fused token embedding.

        Returns:
            - None.
        """
        super().__init__()

        self.max_bar = max_bar
        self.max_position = max_position
        self.max_duration = max_duration
        self.max_pitch_class = max_pitch_class
        self.max_octave = max_octave
        self.max_velocity = max_velocity
        self.attribute_embedding_dim = attribute_embedding_dim
        self.general_embedding_dim = general_embedding_dim

        # Input tokens are shifted by +1 in the dataset so index 0 stays reserved for padding.
        self.bar_embedding = nn.Embedding(
            max_bar + 1,
            attribute_embedding_dim,
            padding_idx=0,
        )
        self.position_embedding = nn.Embedding(
            max_position + 1,
            attribute_embedding_dim,
            padding_idx=0,
        )
        self.duration_embedding = nn.Embedding(
            max_duration + 1,
            attribute_embedding_dim,
            padding_idx=0,
        )
        self.pitch_class_embedding = nn.Embedding(
            max_pitch_class + 1,
            attribute_embedding_dim,
            padding_idx=0,
        )
        self.octave_embedding = nn.Embedding(
            max_octave + 1,
            attribute_embedding_dim,
            padding_idx=0,
        )
        self.velocity_embedding = nn.Embedding(
            max_velocity + 1,
            attribute_embedding_dim,
            padding_idx=0,
        )

        self.general_embedding = nn.Linear(
            6 * attribute_embedding_dim,
            general_embedding_dim,
        )
        self.note_norm = nn.LayerNorm(general_embedding_dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """
        Args:
            tokens: Tensor of shape (batch_size, seq_len, 6)

        Returns:
            Tensor of shape (batch_size, seq_len, general_embedding_dim)
        """
        if tokens.ndim != 3:
            raise ValueError(
                f"Expected tokens with 3 dimensions (batch, seq, features), "
                f"got shape {tuple(tokens.shape)}"
            )

        if tokens.shape[-1] != 6:
            raise ValueError(
                "Expected last dimension to be 6 "
                "(bar, position, duration, pitch_class, octave, velocity), "
                f"got shape {tuple(tokens.shape)}"
            )

        tokens = tokens.long()

        bar = tokens[..., 0].clamp(0, self.max_bar)
        position = tokens[..., 1].clamp(0, self.max_position)
        duration = tokens[..., 2].clamp(0, self.max_duration)
        pitch_class = tokens[..., 3].clamp(0, self.max_pitch_class)
        octave = tokens[..., 4].clamp(0, self.max_octave)
        velocity = tokens[..., 5].clamp(0, self.max_velocity)

        bar_emb = self.bar_embedding(bar)
        position_emb = self.position_embedding(position)
        duration_emb = self.duration_embedding(duration)
        pitch_class_emb = self.pitch_class_embedding(pitch_class)
        octave_emb = self.octave_embedding(octave)
        velocity_emb = self.velocity_embedding(velocity)

        concat_emb = torch.cat(
            [
                bar_emb,
                position_emb,
                duration_emb,
                pitch_class_emb,
                octave_emb,
                velocity_emb,
            ],
            dim=-1,
        )

        note_emb = self.general_embedding(concat_emb)
        note_emb = self.note_norm(note_emb)

        return note_emb
