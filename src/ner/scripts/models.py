from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchcrf import CRF


class BiLSTMTagger(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_labels: int,
        embedding_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 1,
        dropout: float = 0.3,
        padding_idx: int = 0,
        pad_label_id: Optional[int] = None,
        use_crf: bool = True,
        pretrained_embedding_weights: Optional[torch.Tensor] = None,
        freeze_embeddings: bool = True,
        auxiliary_loss_weight: float = 0.0,
        focal_gamma: float = 2.0,
        class_weights: Optional[torch.Tensor] = None,
    ) -> None:
        super().__init__()

        if vocab_size <= 0:
            raise ValueError("vocab_size debe ser > 0")
        if num_labels <= 1:
            raise ValueError("num_labels debe ser > 1")
        if embedding_dim <= 0 or hidden_dim <= 0:
            raise ValueError("embedding_dim y hidden_dim deben ser > 0")
        if num_layers <= 0:
            raise ValueError("num_layers debe ser > 0")

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.pad_label_id = pad_label_id
        self.use_crf = use_crf
        self.auxiliary_loss_weight = auxiliary_loss_weight
        self.focal_gamma = focal_gamma

        if pretrained_embedding_weights is not None:
            if pretrained_embedding_weights.size(0) != vocab_size:
                raise ValueError("pretrained_embedding_weights no coincide con vocab_size.")
            pretrained_dim = int(pretrained_embedding_weights.size(1))
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_embedding_weights,
                freeze=freeze_embeddings,
                padding_idx=padding_idx,
            )
            if pretrained_dim == embedding_dim:
                self.embedding_projection = nn.Identity()
            else:
                self.embedding_projection = nn.Linear(pretrained_dim, embedding_dim)
        else:
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
            self.embedding_projection = nn.Identity()
        self.embedding_dropout = nn.Dropout(dropout)
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=lstm_dropout,
        )
        self.layer_norm = nn.LayerNorm(hidden_dim * 2)
        self.classifier_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim * 2, num_labels)
        self.crf = CRF(num_labels, batch_first=True) if use_crf else None

        if class_weights is None:
            class_weights = torch.ones(num_labels, dtype=torch.float32)
            if pad_label_id is not None:
                class_weights[pad_label_id] = 0.0
        self.register_buffer("class_weights", class_weights.float())

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        if input_ids.ndim != 2:
            raise ValueError(f"input_ids debe tener shape [batch, seq], recibido {tuple(input_ids.shape)}")
        if lengths.ndim != 1:
            raise ValueError(f"lengths debe tener shape [batch], recibido {tuple(lengths.shape)}")
        if input_ids.size(0) != lengths.size(0):
            raise ValueError("El batch size de input_ids y lengths no coincide")

        embeddings = self.embedding_projection(self.embedding(input_ids))
        embeddings = self.embedding_dropout(embeddings)

        packed = pack_padded_sequence(
            embeddings,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.lstm(packed)
        lstm_output, _ = pad_packed_sequence(
            packed_output,
            batch_first=True,
            total_length=input_ids.size(1),
        )
        lstm_output = self.layer_norm(lstm_output)
        logits = self.classifier(self.classifier_dropout(lstm_output))

        if self.pad_label_id is not None:
            logits[..., self.pad_label_id] = -1e4

        return logits

    @staticmethod
    def _make_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
        if lengths.ndim != 1:
            raise ValueError(f"lengths debe tener shape [batch], recibido {tuple(lengths.shape)}")
        positions = torch.arange(max_len, device=lengths.device).unsqueeze(0)
        return positions < lengths.unsqueeze(1)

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
            ignore_index=self.pad_label_id if self.pad_label_id is not None else -100,
            reduction="none",
        )
        ce_loss = ce_loss * focal_factor
        ce_loss = ce_loss * flat_mask.float()
        return ce_loss.sum() / flat_mask.float().sum().clamp_min(1.0)

    def compute_loss(self, input_ids: torch.Tensor, lengths: torch.Tensor, tags: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        emissions = self.forward(input_ids, lengths)
        mask = self._make_mask(lengths, input_ids.size(1))

        if self.use_crf:
            if self.crf is None:
                raise RuntimeError("CRF no está inicializado.")
            main_loss = -self.crf(emissions, tags, mask=mask, reduction="token_mean")
        else:
            main_loss = F.cross_entropy(
                emissions.view(-1, emissions.size(-1)),
                tags.view(-1),
                weight=self.class_weights,
                ignore_index=self.pad_label_id if self.pad_label_id is not None else -100,
            )

        if self.auxiliary_loss_weight > 0:
            aux_loss = self._compute_auxiliary_token_loss(emissions, tags, mask)
            loss = main_loss + (self.auxiliary_loss_weight * aux_loss)
        else:
            loss = main_loss

        return loss, emissions

    def decode(self, input_ids: torch.Tensor, lengths: torch.Tensor, emissions: Optional[torch.Tensor] = None) -> List[List[int]]:
        if emissions is None:
            emissions = self.forward(input_ids, lengths)

        if emissions.ndim != 3:
            raise ValueError(f"emissions debe tener shape [batch, seq, num_labels], recibido {tuple(emissions.shape)}")

        mask = self._make_mask(lengths, emissions.size(1))
        if self.use_crf:
            if self.crf is None:
                raise RuntimeError("CRF no está inicializado.")
            return self.crf.decode(emissions, mask=mask)

        pred_ids = torch.argmax(emissions, dim=-1)
        return [pred_ids[i, : int(length.item())].detach().cpu().tolist() for i, length in enumerate(lengths)]
