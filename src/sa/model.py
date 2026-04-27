from __future__ import annotations

from typing import Literal

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from .embeddings import LocalTokenEmbedding


def lengths_to_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    """
    Build a boolean mask from sequence lengths.

    Args:
        lengths: Tensor of shape (batch_size,)
        max_len: Optional maximum sequence length. If None, uses lengths.max().

    Returns:
        Bool tensor of shape (batch_size, max_len), where:
            True  -> valid timestep
            False -> padding
    """
    if lengths.ndim != 1:
        raise ValueError(
            f"Expected lengths with shape (batch_size,), got {tuple(lengths.shape)}"
        )

    if max_len is None:
        max_len = int(lengths.max().item())

    positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
    return positions < lengths.unsqueeze(1)


class MaskedPooling(nn.Module):
    """
    Base utilities for masked pooling over sequences.
    """

    @staticmethod
    def build_mask(x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Build a validity mask for padded sequence tensors.

        Args:
            - x (torch.Tensor): Sequence tensor with shape ``(batch_size, seq_len, hidden_dim)``.
            - lengths (torch.Tensor): True sequence lengths with shape ``(batch_size,)``.

        Returns:
            - torch.Tensor: Boolean mask with shape ``(batch_size, seq_len)``.
        """
        if x.ndim != 3:
            raise ValueError(
                "Expected x with shape (batch_size, seq_len, hidden_dim), "
                f"got {tuple(x.shape)}"
            )

        mask = lengths_to_mask(lengths, max_len=x.size(1))
        return mask.to(x.device)

    @staticmethod
    def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Compute the mean over valid timesteps only.

        Args:
            - x (torch.Tensor): Sequence tensor with shape ``(batch_size, seq_len, hidden_dim)``.
            - mask (torch.Tensor): Boolean validity mask with shape ``(batch_size, seq_len)``.

        Returns:
            - torch.Tensor: Mean pooled tensor with shape ``(batch_size, hidden_dim)``.
        """
        mask_f = mask.unsqueeze(-1).to(dtype=x.dtype)  # (B, T, 1)
        summed = torch.sum(x * mask_f, dim=1)  # (B, H)
        counts = mask_f.sum(dim=1).clamp_min(1.0)  # (B, 1)
        return summed / counts

    @staticmethod
    def masked_softmax(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """
        Apply softmax over valid positions only.

        Args:
            - scores (torch.Tensor): Attention scores with shape ``(batch_size, seq_len)``.
            - mask (torch.Tensor): Boolean validity mask with shape ``(batch_size, seq_len)``.

        Returns:
            - torch.Tensor: Normalized weights with shape ``(batch_size, seq_len)``.
        """
        masked_scores = scores.masked_fill(~mask, float("-inf"))
        weights = torch.softmax(masked_scores, dim=1)
        weights = torch.where(mask, weights, torch.zeros_like(weights))
        denom = weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
        return weights / denom


class MeanPooling(MaskedPooling):
    """
    Mean pooling over valid timesteps only.
    """

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Pool valid timesteps using masked mean pooling.

        Args:
            - x (torch.Tensor): Sequence tensor with shape ``(batch_size, seq_len, hidden_dim)``.
            - lengths (torch.Tensor): True sequence lengths with shape ``(batch_size,)``.

        Returns:
            - torch.Tensor: Mean pooled representation.
        """
        mask = self.build_mask(x, lengths)
        return self.masked_mean(x, mask)


class AttentionPooling(MaskedPooling):
    """
    Attention pooling over valid timesteps only.
    """

    def __init__(self, hidden_dim: int) -> None:
        """
        Initialize the attention pooling module.

        Args:
            - hidden_dim (int): Hidden dimension of the sequence representations.

        Returns:
            - None.
        """
        super().__init__()
        self.score = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Pool valid timesteps using learned attention weights.

        Args:
            - x (torch.Tensor): Sequence tensor with shape ``(batch_size, seq_len, hidden_dim)``.
            - lengths (torch.Tensor): True sequence lengths with shape ``(batch_size,)``.

        Returns:
            - torch.Tensor: Attention pooled representation.
        """
        mask = self.build_mask(x, lengths)
        scores = self.score(x).squeeze(-1)
        weights = self.masked_softmax(scores, mask)
        return torch.sum(x * weights.unsqueeze(-1), dim=1)


PoolingMethod = Literal["last", "mean", "attention"]
SequenceLevel = Literal["note", "bar"]


class SymbolicMusicLSTM(nn.Module):
    """
    LSTM model for symbolic music emotion prediction.

    Inputs:
        - local_tokens: (batch_size, seq_len, 6)
        - global_info: (batch_size, global_dim)
        - lengths: (batch_size,)

    Outputs:
        - logits: (batch_size, 2)
            logits[:, 0] -> valence
            logits[:, 1] -> arousal
    """

    def __init__(
        self,
        global_dim: int,
        attribute_embedding_dim: int = 3,
        general_embedding_dim: int = 8,
        lstm_hidden_dim: int = 128,
        lstm_num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.2,
        max_bar: int = 512,
        max_position: int = 16,
        max_duration: int = 128,
        max_pitch_class: int = 12,
        max_octave: int = 11,
        max_velocity: int = 128,
        sequence_level: SequenceLevel = "note",
        pooling_method: PoolingMethod = "mean",
    ) -> None:
        """
        Initialize the symbolic music LSTM classifier.

        Args:
            - global_dim (int): Number of global symbolic features concatenated after sequence encoding.
            - attribute_embedding_dim (int): Embedding size for each local token attribute.
            - general_embedding_dim (int): Fused embedding size for each token.
            - lstm_hidden_dim (int): Hidden size of the LSTM encoder.
            - lstm_num_layers (int): Number of stacked LSTM layers.
            - bidirectional (bool): Whether to use a bidirectional LSTM.
            - dropout (float): Dropout probability applied in the prediction head.
            - max_bar (int): Maximum supported bar index.
            - max_position (int): Maximum supported quantized position index.
            - max_duration (int): Maximum supported quantized duration index.
            - max_pitch_class (int): Maximum supported pitch-class index.
            - max_octave (int): Maximum supported octave index.
            - max_velocity (int): Maximum supported velocity index.
            - sequence_level (SequenceLevel): Whether to model note sequences or bar sequences.
            - pooling_method (PoolingMethod): Pooling strategy used after the LSTM encoder.

        Returns:
            - None.
        """
        super().__init__()

        self.pooling_method = pooling_method
        self.sequence_level = sequence_level
        self.lstm_hidden_dim = lstm_hidden_dim
        self.bidirectional = bidirectional
        self.sequence_output_dim = lstm_hidden_dim * (2 if bidirectional else 1)

        self.local_embedding = LocalTokenEmbedding(
            max_bar=max_bar,
            max_position=max_position,
            max_duration=max_duration,
            max_pitch_class=max_pitch_class,
            max_octave=max_octave,
            max_velocity=max_velocity,
            attribute_embedding_dim=attribute_embedding_dim,
            general_embedding_dim=general_embedding_dim,
        )

        lstm_dropout = dropout if lstm_num_layers > 1 else 0.0

        self.lstm = nn.LSTM(
            input_size=general_embedding_dim,
            hidden_size=lstm_hidden_dim,
            num_layers=lstm_num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=lstm_dropout,
        )

        self.pool = self._build_pooling(pooling_method, self.sequence_output_dim)

        self.shared_head = nn.Sequential(
            nn.Linear(self.sequence_output_dim + global_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(64, 2)
        self.joint_classifier = nn.Linear(64, 4)
        self.binary_joint_residual = nn.Linear(4, 2)

    @staticmethod
    def _build_pooling(
        pooling_method: PoolingMethod,
        hidden_dim: int,
    ) -> nn.Module | None:
        """
        Build the pooling module selected for sequence aggregation.

        Args:
            - pooling_method (PoolingMethod): Pooling strategy name.
            - hidden_dim (int): Hidden dimension of sequence outputs.

        Returns:
            - nn.Module | None: Pooling module, or ``None`` when using last-state pooling.
        """
        if pooling_method == "last":
            return None
        if pooling_method == "mean":
            return MeanPooling()
        if pooling_method == "attention":
            return AttentionPooling(hidden_dim)

        raise ValueError(
            "Invalid pooling_method. Expected one of: "
            "'last', 'mean', 'attention'. "
            f"Got: {pooling_method}"
        )

    @staticmethod
    def _last_valid_hidden(
        padded_outputs: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Extract last valid hidden state from padded LSTM outputs.

        Args:
            padded_outputs: (B, T, H)
            lengths: (B,)

        Returns:
            Tensor of shape (B, H)
        """
        batch_size = padded_outputs.size(0)
        last_indices = (lengths - 1).clamp_min(0)
        batch_indices = torch.arange(batch_size, device=padded_outputs.device)
        return padded_outputs[batch_indices, last_indices]

    @staticmethod
    def _combine_bidirectional_hidden(hidden_state: torch.Tensor) -> torch.Tensor:
        """
        Concatenate the last forward and backward hidden states.

        Args:
            - hidden_state (torch.Tensor): Hidden-state tensor returned by the LSTM.

        Returns:
            - torch.Tensor: Combined representation for a bidirectional encoder.
        """
        return torch.cat([hidden_state[-2], hidden_state[-1]], dim=1)

    def _aggregate_notes_to_bars(
        self,
        embedded_tokens: torch.Tensor,
        local_tokens: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Aggregate note-level embeddings into bar-level embeddings.

        Args:
            - embedded_tokens (torch.Tensor): Embedded note tokens.
            - local_tokens (torch.Tensor): Original local token tensor.
            - lengths (torch.Tensor): True note-sequence lengths.

        Returns:
            - tuple containing:
                - torch.Tensor: Padded bar-level embeddings.
                - torch.Tensor: Bar-level sequence lengths.
        """
        batch_size, _, hidden_dim = embedded_tokens.shape
        bar_sequences: list[torch.Tensor] = []
        bar_lengths: list[int] = []
        max_bar_len = 0

        for batch_idx in range(batch_size):
            seq_len = int(lengths[batch_idx].item())
            note_embs = embedded_tokens[batch_idx, :seq_len]
            bar_ids = local_tokens[batch_idx, :seq_len, 0]

            _, bar_counts = torch.unique_consecutive(bar_ids, return_counts=True)
            cumulative_note_sums = torch.cumsum(note_embs, dim=0)
            end_indices = torch.cumsum(bar_counts, dim=0) - 1
            bar_sums = cumulative_note_sums[end_indices].clone()
            if end_indices.numel() > 1:
                bar_sums[1:] = bar_sums[1:] - cumulative_note_sums[end_indices[:-1]]
            bar_tensor = bar_sums / bar_counts.unsqueeze(1).to(note_embs.dtype)
            bar_sequences.append(bar_tensor)
            bar_lengths.append(bar_tensor.size(0))
            max_bar_len = max(max_bar_len, bar_tensor.size(0))

        padded_bar_tokens = embedded_tokens.new_zeros((batch_size, max_bar_len, hidden_dim))
        for batch_idx, bar_tensor in enumerate(bar_sequences):
            padded_bar_tokens[batch_idx, : bar_tensor.size(0)] = bar_tensor

        bar_lengths_tensor = torch.tensor(
            bar_lengths,
            device=lengths.device,
            dtype=lengths.dtype,
        )
        return padded_bar_tokens, bar_lengths_tensor

    def encode(
        self,
        local_tokens: torch.Tensor,
        global_info: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Encode local symbolic tokens and concatenate them with global features.

        Args:
            - local_tokens (torch.Tensor): Local token tensor with shape ``(batch_size, seq_len, 6)``.
            - global_info (torch.Tensor): Global feature tensor with shape ``(batch_size, global_dim)``.
            - lengths (torch.Tensor): True token lengths with shape ``(batch_size,)``.

        Returns:
            - torch.Tensor: Combined representation used by the prediction head.
        """
        if local_tokens.ndim != 3:
            raise ValueError(
                "Expected local_tokens with shape (batch_size, seq_len, 6), "
                f"got {tuple(local_tokens.shape)}"
            )
        if local_tokens.size(-1) != 6:
            raise ValueError(
                "Expected local_tokens last dimension to be 6 "
                "(bar, position, duration, pitch_class, octave, velocity), "
                f"got {tuple(local_tokens.shape)}"
            )

        if global_info.ndim != 2:
            raise ValueError(
                "Expected global_info with shape (batch_size, global_dim), "
                f"got {tuple(global_info.shape)}"
            )

        if lengths.ndim != 1:
            raise ValueError(
                "Expected lengths with shape (batch_size,), "
                f"got {tuple(lengths.shape)}"
            )

        if torch.any(lengths <= 0):
            raise ValueError("All sequence lengths must be > 0.")

        embedded_tokens = self.local_embedding(local_tokens)

        sequence_tokens = embedded_tokens
        sequence_lengths = lengths
        if self.sequence_level == "bar":
            sequence_tokens, sequence_lengths = self._aggregate_notes_to_bars(
                embedded_tokens=embedded_tokens,
                local_tokens=local_tokens,
                lengths=lengths,
            )

        packed_tokens = pack_padded_sequence(
            sequence_tokens,
            sequence_lengths.cpu(),
            batch_first=True,
            enforce_sorted=False,
        )

        packed_output, (hidden_state, _) = self.lstm(packed_tokens)

        if self.pooling_method == "last":
            if self.bidirectional:
                sequence_representation = self._combine_bidirectional_hidden(hidden_state)
            else:
                sequence_representation = hidden_state[-1]
        else:
            lstm_output, _ = pad_packed_sequence(
                packed_output,
                batch_first=True,
            )

            if self.pool is None:
                raise RuntimeError("Pooling module is not initialized.")

            sequence_representation = self.pool(lstm_output, sequence_lengths)

        combined_representation = torch.cat(
            [sequence_representation, global_info],
            dim=1,
        )

        return combined_representation

    def forward(
        self,
        local_tokens: torch.Tensor,
        global_info: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """
        Run the main binary multitask forward pass.

        Args:
            - local_tokens (torch.Tensor): Local token tensor.
            - global_info (torch.Tensor): Global feature tensor.
            - lengths (torch.Tensor): True token lengths.

        Returns:
            - torch.Tensor: Binary logits for valence and arousal.
        """
        combined_representation = self.encode(
            local_tokens=local_tokens,
            global_info=global_info,
            lengths=lengths,
        )
        shared_features = self.shared_head(combined_representation)
        joint_logits = self.joint_classifier(shared_features)
        binary_logits = self.classifier(shared_features)
        return binary_logits + self.binary_joint_residual(joint_logits)

    def forward_multitask(
        self,
        local_tokens: torch.Tensor,
        global_info: torch.Tensor,
        lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Run the forward pass and return both binary and joint logits.

        Args:
            - local_tokens (torch.Tensor): Local token tensor.
            - global_info (torch.Tensor): Global feature tensor.
            - lengths (torch.Tensor): True token lengths.

        Returns:
            - tuple containing:
                - torch.Tensor: Binary valence-arousal logits.
                - torch.Tensor: Joint quadrant logits.
        """
        combined_representation = self.encode(
            local_tokens=local_tokens,
            global_info=global_info,
            lengths=lengths,
        )
        shared_features = self.shared_head(combined_representation)
        joint_logits = self.joint_classifier(shared_features)
        binary_logits = self.classifier(shared_features)
        return (
            binary_logits + self.binary_joint_residual(joint_logits),
            joint_logits,
        )
