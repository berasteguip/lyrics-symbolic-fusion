from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchcrf import CRF


class MultiInputBiLSTMCRF(nn.Module):
    def __init__(
        self,
        pretrained_word_weights: torch.Tensor,
        pretrained_char_weights: torch.Tensor,
        num_pos_tags: int,
        num_labels: int,
        pad_word_id: int,
        pad_char_id: int,
        pad_pos_id: int,
        pad_label_id: int,
        word_proj_dim: int = 128,
        char_cnn_dim: int = 16,
        pos_emb_dim: int = 32,
        hidden_dim: int = 384,
        num_layers: int = 2,
        dropout: float = 0.3,
        freeze_word_embeddings: bool = True,
        freeze_char_embeddings: bool = False,
        use_crf: bool = True,
        auxiliary_loss_weight: float = 0.25,
        focal_gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()

        if pretrained_word_weights.ndim != 2:
            raise ValueError("pretrained_word_weights debe ser 2D.")
        if pretrained_char_weights.ndim != 2:
            raise ValueError("pretrained_char_weights debe ser 2D.")
        if num_pos_tags <= 0 or num_labels <= 1:
            raise ValueError("num_pos_tags debe ser > 0 y num_labels > 1.")

        word_embedding_dim = pretrained_word_weights.size(1)
        char_embedding_dim = pretrained_char_weights.size(1)
        lstm_dropout = dropout if num_layers > 1 else 0.0

        self.pad_label_id = pad_label_id
        self.use_crf = use_crf
        self.auxiliary_loss_weight = auxiliary_loss_weight
        self.focal_gamma = focal_gamma

        self.word_embedding = nn.Embedding.from_pretrained(
            pretrained_word_weights,
            freeze=freeze_word_embeddings,
            padding_idx=pad_word_id,
        )
        self.word_projection = nn.Linear(word_embedding_dim, word_proj_dim)

        self.char_embedding = nn.Embedding.from_pretrained(
            pretrained_char_weights,
            freeze=freeze_char_embeddings,
            padding_idx=pad_char_id,
        )
        self.char_conv = nn.Conv1d(
            in_channels=char_embedding_dim,
            out_channels=char_cnn_dim,
            kernel_size=3,
            padding=1,
        )

        self.pos_embedding = nn.Embedding(num_pos_tags, pos_emb_dim, padding_idx=pad_pos_id)

        encoder_input_dim = word_proj_dim + char_cnn_dim + pos_emb_dim
        self.input_layer_norm = nn.LayerNorm(encoder_input_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=encoder_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.output_layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.classifier_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)
        self.crf = CRF(num_labels, batch_first=True) if use_crf else None

        if class_weights is None:
            class_weights = torch.ones(num_labels, dtype=torch.float32)
            class_weights[pad_label_id] = 0.0
        self.register_buffer("class_weights", class_weights.float())

    @staticmethod
    def _make_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        return positions < lengths.unsqueeze(1)

    def _encode_chars(self, char_ids: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, word_len = char_ids.shape
        char_emb = self.char_embedding(char_ids.view(batch_size * seq_len, word_len))
        char_emb = char_emb.transpose(1, 2)
        conv_out = torch.relu(self.char_conv(char_emb))
        pooled = torch.max(conv_out, dim=-1).values
        return pooled.view(batch_size, seq_len, -1)

    def forward(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        word_emb = self.word_projection(self.word_embedding(word_ids))
        char_features = self._encode_chars(char_ids)
        pos_emb = self.pos_embedding(pos_ids)

        encoder_input = torch.cat([word_emb, char_features, pos_emb], dim=-1)
        encoder_input = self.input_dropout(self.input_layer_norm(encoder_input))

        packed = pack_padded_sequence(
            encoder_input,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        lstm_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=word_ids.size(1),
        )
        lstm_output = self.output_layer_norm(lstm_output)
        emissions = self.classifier(self.classifier_dropout(lstm_output))
        emissions[..., self.pad_label_id] = -1e4
        return emissions

    def _compute_auxiliary_token_loss(self, emissions: torch.Tensor, tags: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        flat_emissions = emissions.view(-1, emissions.size(-1))
        flat_tags = tags.view(-1)
        flat_mask = mask.view(-1)

        log_probs = F.log_softmax(flat_emissions, dim=-1)
        probs = log_probs.exp()
        safe_tags = flat_tags.clone()
        safe_tags[~flat_mask] = 0
        gold_probs = probs[torch.arange(probs.size(0), device=probs.device), safe_tags].clamp_min(1e-8)
        focal_factor = (1.0 - gold_probs) ** self.focal_gamma

        ce_loss = F.nll_loss(
            log_probs,
            flat_tags,
            weight=self.class_weights,
            ignore_index=self.pad_label_id,
            reduction="none",
        )
        ce_loss = ce_loss * focal_factor
        ce_loss = ce_loss * flat_mask.float()
        return ce_loss.sum() / flat_mask.float().sum().clamp_min(1.0)

    def compute_loss(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        lengths: torch.Tensor,
        tags: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        emissions = self.forward(word_ids, char_ids, pos_ids, lengths)
        mask = self._make_mask(lengths, word_ids.size(1))

        if self.use_crf:
            if self.crf is None:
                raise RuntimeError("CRF no está inicializado.")
            main_loss = -self.crf(emissions, tags, mask=mask, reduction="token_mean")
        else:
            main_loss = F.cross_entropy(
                emissions.view(-1, emissions.size(-1)),
                tags.view(-1),
                weight=self.class_weights,
                ignore_index=self.pad_label_id,
            )

        if self.auxiliary_loss_weight > 0:
            aux_loss = self._compute_auxiliary_token_loss(emissions, tags, mask)
            loss = main_loss + (self.auxiliary_loss_weight * aux_loss)
        else:
            loss = main_loss

        return loss, emissions

    def decode(
        self,
        word_ids: torch.Tensor,
        char_ids: torch.Tensor,
        pos_ids: torch.Tensor,
        lengths: torch.Tensor,
        emissions: Optional[torch.Tensor] = None,
    ) -> List[List[int]]:
        if emissions is None:
            emissions = self.forward(word_ids, char_ids, pos_ids, lengths)

        mask = self._make_mask(lengths, emissions.size(1))
        if self.use_crf:
            if self.crf is None:
                raise RuntimeError("CRF no está inicializado.")
            return self.crf.decode(emissions, mask=mask)

        pred_ids = torch.argmax(emissions, dim=-1)
        return [pred_ids[i, : int(length.item())].detach().cpu().tolist() for i, length in enumerate(lengths)]
