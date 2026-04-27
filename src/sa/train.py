from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import json
import os

import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm


def is_tqdm_disabled() -> bool:
    """
    Check whether progress bars should be disabled.

    Args:
        - None.

    Returns:
        - bool: ``True`` if the ``SA_DISABLE_TQDM`` environment variable is enabled.
    """
    return os.environ.get("SA_DISABLE_TQDM", "0") == "1"


@dataclass
class EpochMetrics:
    """
    Container for epoch-level symbolic SA metrics.
    """

    loss: float
    valence_accuracy: float
    arousal_accuracy: float
    joint_accuracy: float
    valence_macro_f1: float
    arousal_macro_f1: float
    valence_balanced_accuracy: float
    arousal_balanced_accuracy: float
    valence_f1_class_0: float
    valence_f1_class_1: float
    arousal_f1_class_0: float
    arousal_f1_class_1: float
    recall_00: float


def move_batch_to_device(
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Move all tensor entries of a batch dictionary to the target device.

    Args:
        - batch (dict[str, torch.Tensor]): Batch dictionary produced by the dataloader.
        - device (torch.device): Target device.

    Returns:
        - dict[str, torch.Tensor]: Batch dictionary with tensors moved to ``device``.
    """
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def normalize_thresholds(
    threshold: float | tuple[float, float],
) -> tuple[float, float]:
    """
    Normalize a scalar or pair of thresholds to a 2-tuple.

    Args:
        - threshold (float | tuple[float, float]): Decision threshold specification.

    Returns:
        - tuple[float, float]: Valence and arousal thresholds.
    """
    if isinstance(threshold, tuple):
        return threshold
    return threshold, threshold


def compute_binary_classification_stats(
    preds: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float | int]:
    """
    Compute binary classification statistics for one target.

    Args:
        - preds (torch.Tensor): Predicted binary labels.
        - labels (torch.Tensor): Ground-truth binary labels.

    Returns:
        - dict[str, float | int]: Accuracy, precision, recall, F1, support, and confusion counts.
    """
    preds = preds.to(dtype=torch.int64)
    labels = labels.to(dtype=torch.int64)

    tp = int(((preds == 1) & (labels == 1)).sum().item())
    tn = int(((preds == 0) & (labels == 0)).sum().item())
    fp = int(((preds == 1) & (labels == 0)).sum().item())
    fn = int(((preds == 0) & (labels == 1)).sum().item())

    precision_pos = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall_pos = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_pos = (
        (2 * precision_pos * recall_pos) / (precision_pos + recall_pos)
        if (precision_pos + recall_pos) > 0
        else 0.0
    )

    precision_neg = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    recall_neg = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    f1_neg = (
        (2 * precision_neg * recall_neg) / (precision_neg + recall_neg)
        if (precision_neg + recall_neg) > 0
        else 0.0
    )

    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    macro_f1 = (f1_pos + f1_neg) / 2.0
    balanced_accuracy = (recall_pos + recall_neg) / 2.0

    return {
        "accuracy": accuracy,
        "precision_class_1": precision_pos,
        "recall_class_1": recall_pos,
        "f1_class_1": f1_pos,
        "precision_class_0": precision_neg,
        "recall_class_0": recall_neg,
        "f1_class_0": f1_neg,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_accuracy,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "positive_support": int((labels == 1).sum().item()),
        "negative_support": int((labels == 0).sum().item()),
        "predicted_positive": int((preds == 1).sum().item()),
        "predicted_negative": int((preds == 0).sum().item()),
    }


def compute_recall_00(
    preds: torch.Tensor,
    labels: torch.Tensor,
) -> float:
    """
    Compute recall for the joint ``(valence=0, arousal=0)`` quadrant.

    Args:
        - preds (torch.Tensor): Predicted binary labels with shape ``(num_samples, 2)``.
        - labels (torch.Tensor): Ground-truth binary labels with shape ``(num_samples, 2)``.

    Returns:
        - float: Recall for the true ``(0, 0)`` samples.
    """
    true_00 = (labels[:, 0] == 0) & (labels[:, 1] == 0)
    total_true_00 = int(true_00.sum().item())

    if total_true_00 == 0:
        return 0.0

    pred_00_on_true_00 = (
        true_00
        & (preds[:, 0] == 0)
        & (preds[:, 1] == 0)
    ).sum().item()

    return float(pred_00_on_true_00 / total_true_00)


def compute_epoch_metrics_from_preds(
    preds: torch.Tensor,
    labels: torch.Tensor,
    loss: float,
) -> EpochMetrics:
    """
    Aggregate all epoch-level metrics from binary predictions.

    Args:
        - preds (torch.Tensor): Predicted binary labels with shape ``(num_samples, 2)``.
        - labels (torch.Tensor): Ground-truth binary labels with shape ``(num_samples, 2)``.
        - loss (float): Average loss associated with the predictions.

    Returns:
        - EpochMetrics: Aggregated epoch metrics.
    """
    valence_stats = compute_binary_classification_stats(
        preds=preds[:, 0],
        labels=labels[:, 0],
    )
    arousal_stats = compute_binary_classification_stats(
        preds=preds[:, 1],
        labels=labels[:, 1],
    )
    joint_accuracy = ((preds == labels).all(dim=1)).float().mean().item()

    return EpochMetrics(
        loss=loss,
        valence_accuracy=float(valence_stats["accuracy"]),
        arousal_accuracy=float(arousal_stats["accuracy"]),
        joint_accuracy=joint_accuracy,
        valence_macro_f1=float(valence_stats["macro_f1"]),
        arousal_macro_f1=float(arousal_stats["macro_f1"]),
        valence_balanced_accuracy=float(valence_stats["balanced_accuracy"]),
        arousal_balanced_accuracy=float(arousal_stats["balanced_accuracy"]),
        valence_f1_class_0=float(valence_stats["f1_class_0"]),
        valence_f1_class_1=float(valence_stats["f1_class_1"]),
        arousal_f1_class_0=float(arousal_stats["f1_class_0"]),
        arousal_f1_class_1=float(arousal_stats["f1_class_1"]),
        recall_00=compute_recall_00(preds=preds, labels=labels),
    )


def compute_joint_00_stats(
    preds: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float]:
    """
    Compute diagnostics for the joint ``(0, 0)`` quadrant.

    Args:
        - preds (torch.Tensor): Predicted binary labels.
        - labels (torch.Tensor): Ground-truth binary labels.

    Returns:
        - dict[str, float]: Counts and overprediction diagnostics for the ``(0, 0)`` quadrant.
    """
    true_00_mask = (labels[:, 0] == 0) & (labels[:, 1] == 0)
    pred_00_mask = (preds[:, 0] == 0) & (preds[:, 1] == 0)

    true_00_count = int(true_00_mask.sum().item())
    pred_00_count = int(pred_00_mask.sum().item())
    pred_ratio = pred_00_count / max(true_00_count, 1)
    overpredict_excess = max(pred_ratio - 1.0, 0.0)

    return {
        "true_00_count": float(true_00_count),
        "pred_00_count": float(pred_00_count),
        "pred_00_ratio": pred_ratio,
        "overpredict_00_excess": overpredict_excess,
    }


def compute_metrics_from_probs(
    probs: torch.Tensor,
    labels: torch.Tensor,
    threshold: float | tuple[float, float] = 0.5,
) -> EpochMetrics:
    """
    Convert probabilities into predictions and compute epoch metrics.

    Args:
        - probs (torch.Tensor): Predicted probabilities with shape ``(num_samples, 2)``.
        - labels (torch.Tensor): Ground-truth binary labels.
        - threshold (float | tuple[float, float]): Decision threshold specification.

    Returns:
        - EpochMetrics: Metrics computed after thresholding the probabilities.
    """
    valence_threshold, arousal_threshold = normalize_thresholds(threshold)
    threshold_tensor = torch.tensor(
        [valence_threshold, arousal_threshold],
        dtype=probs.dtype,
        device=probs.device,
    )
    preds = (probs >= threshold_tensor).float()
    return compute_epoch_metrics_from_preds(
        preds=preds.cpu(),
        labels=labels.cpu(),
        loss=0.0,
    )


def summarize_selection_metric(
    metrics: EpochMetrics,
    joint_00_stats: dict[str, float],
) -> dict[str, float]:
    """
    Summarize validation metrics into a single threshold-selection objective.

    Args:
        - metrics (EpochMetrics): Metrics computed at a given threshold pair.
        - joint_00_stats (dict[str, float]): Diagnostics for the joint ``(0, 0)`` quadrant.

    Returns:
        - dict[str, float]: Selection summary including the objective and supporting metrics.
    """
    macro_f1_mean = (metrics.valence_macro_f1 + metrics.arousal_macro_f1) / 2.0
    balanced_accuracy_mean = (
        metrics.valence_balanced_accuracy + metrics.arousal_balanced_accuracy
    ) / 2.0
    zero_f1_mean = (metrics.valence_f1_class_0 + metrics.arousal_f1_class_0) / 2.0
    recall_00_weight = float(os.environ.get("SA_THRESHOLD_R00_WEIGHT", "0.15"))
    zero_f1_weight = float(os.environ.get("SA_THRESHOLD_ZERO_F1_WEIGHT", "0.35"))
    balanced_accuracy_weight = float(
        os.environ.get("SA_THRESHOLD_BALANCED_ACC_WEIGHT", "0.10")
    )
    overpredict_00_penalty = float(
        os.environ.get("SA_THRESHOLD_00_OVERPRED_PENALTY", "0.20")
    )
    objective = (
        macro_f1_mean
        + (zero_f1_weight * zero_f1_mean)
        + (balanced_accuracy_weight * balanced_accuracy_mean)
        + (recall_00_weight * metrics.recall_00)
        - (overpredict_00_penalty * joint_00_stats["overpredict_00_excess"])
    )

    return {
        "macro_f1_mean": macro_f1_mean,
        "balanced_accuracy_mean": balanced_accuracy_mean,
        "zero_f1_mean": zero_f1_mean,
        "recall_00": metrics.recall_00,
        "pred_00_ratio": joint_00_stats["pred_00_ratio"],
        "overpredict_00_excess": joint_00_stats["overpredict_00_excess"],
        "objective": objective,
    }


def find_best_thresholds_from_probs(
    probs: torch.Tensor,
    labels: torch.Tensor,
    candidate_thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """
    Search for the best valence and arousal thresholds on validation probabilities.

    Args:
        - probs (torch.Tensor): Predicted probabilities with shape ``(num_samples, 2)``.
        - labels (torch.Tensor): Ground-truth binary labels.
        - candidate_thresholds (list[float] | None): Threshold values to evaluate.

    Returns:
        - dict[str, Any]: Best threshold pair, metrics, and selection summary.
    """
    if candidate_thresholds is None:
        candidate_thresholds = [round(x, 2) for x in torch.arange(0.2, 0.81, 0.05).tolist()]

    best_result: dict[str, Any] | None = None

    for valence_threshold in candidate_thresholds:
        for arousal_threshold in candidate_thresholds:
            threshold_tensor = torch.tensor(
                [valence_threshold, arousal_threshold],
                dtype=probs.dtype,
                device=probs.device,
            )
            preds = (probs >= threshold_tensor).float()
            metrics = compute_epoch_metrics_from_preds(
                preds=preds.cpu(),
                labels=labels.cpu(),
                loss=0.0,
            )
            joint_00_stats = compute_joint_00_stats(
                preds=preds.cpu(),
                labels=labels.cpu(),
            )
            summary = summarize_selection_metric(
                metrics=metrics,
                joint_00_stats=joint_00_stats,
            )
            candidate = {
                "thresholds": {
                    "valence": valence_threshold,
                    "arousal": arousal_threshold,
                },
                "metrics": metrics,
                "joint_00_stats": joint_00_stats,
                "summary": summary,
            }

            if best_result is None:
                best_result = candidate
                continue

            best_summary = best_result["summary"]
            if (
                summary["objective"] > best_summary["objective"]
                or (
                    summary["objective"] == best_summary["objective"]
                    and summary["macro_f1_mean"] > best_summary["macro_f1_mean"]
                )
                or (
                    summary["objective"] == best_summary["objective"]
                    and summary["macro_f1_mean"] == best_summary["macro_f1_mean"]
                    and summary["balanced_accuracy_mean"]
                    > best_summary["balanced_accuracy_mean"]
                )
            ):
                best_result = candidate

    if best_result is None:
        raise ValueError("Threshold search failed because no candidates were evaluated.")

    return best_result


def save_thresholds(
    threshold_path: Path,
    thresholds: dict[str, float],
) -> None:
    """
    Save the tuned decision thresholds to disk.

    Args:
        - threshold_path (Path): Destination JSON path.
        - thresholds (dict[str, float]): Threshold dictionary with ``valence`` and ``arousal``.

    Returns:
        - None.
    """
    threshold_path.parent.mkdir(parents=True, exist_ok=True)
    with threshold_path.open("w", encoding="utf-8") as fp:
        json.dump(thresholds, fp, indent=2)


def load_thresholds(
    threshold_path: Path,
) -> tuple[float, float] | None:
    """
    Load tuned valence and arousal thresholds from disk.

    Args:
        - threshold_path (Path): JSON file containing the saved thresholds.

    Returns:
        - tuple[float, float] | None: Loaded thresholds, or ``None`` if the file does not exist.
    """
    if not threshold_path.exists():
        return None

    with threshold_path.open("r", encoding="utf-8") as fp:
        payload = json.load(fp)

    return float(payload["valence"]), float(payload["arousal"])


def compute_weighted_loss(
    criterion: nn.Module,
    logits: torch.Tensor,
    labels: torch.Tensor,
    other_weight: float,
    zero_label_weights: tuple[float, float] = (1.0, 1.0),
    one_label_weights: tuple[float, float] = (1.0, 1.0),
) -> torch.Tensor:
    """
    Apply a larger weight to all samples that are NOT (1,1).

    logits: (B, 2)
    labels: (B, 2)
    """
    per_element_loss = criterion(logits, labels)  # (B, 2)

    zero_weight_tensor = torch.tensor(
        zero_label_weights,
        device=logits.device,
        dtype=per_element_loss.dtype,
    ).unsqueeze(0)
    one_weight_tensor = torch.tensor(
        one_label_weights,
        device=logits.device,
        dtype=per_element_loss.dtype,
    ).unsqueeze(0)
    element_weights = torch.where(
        labels == 0.0,
        zero_weight_tensor,
        one_weight_tensor,
    )
    per_element_loss = per_element_loss * element_weights

    per_sample_loss = per_element_loss.mean(dim=1)  # (B,)

    is_11 = (labels[:, 0] == 1.0) & (labels[:, 1] == 1.0)

    sample_weights = torch.where(
        is_11,
        torch.ones_like(per_sample_loss),
        torch.full_like(per_sample_loss, float(other_weight)),
    )

    return (per_sample_loss * sample_weights).mean()


def labels_to_quadrant_targets(labels: torch.Tensor) -> torch.Tensor:
    """
    Convert binary valence-arousal labels into quadrant class indices.

    Args:
        - labels (torch.Tensor): Binary label tensor with shape ``(batch_size, 2)``.

    Returns:
        - torch.Tensor: Quadrant indices in ``{0, 1, 2, 3}``.
    """
    valence = labels[:, 0].to(dtype=torch.int64)
    arousal = labels[:, 1].to(dtype=torch.int64)
    return (valence * 2) + arousal


def binary_probs_from_joint_logits(
    joint_logits: torch.Tensor,
) -> torch.Tensor:
    """
    Derive binary valence and arousal probabilities from joint quadrant logits.

    Args:
        - joint_logits (torch.Tensor): Joint logits with shape ``(batch_size, 4)``.

    Returns:
        - torch.Tensor: Binary probabilities with shape ``(batch_size, 2)``.
    """
    quadrant_probs = torch.softmax(joint_logits, dim=1)
    valence_probs = quadrant_probs[:, 2] + quadrant_probs[:, 3]
    arousal_probs = quadrant_probs[:, 1] + quadrant_probs[:, 3]
    return torch.stack([valence_probs, arousal_probs], dim=1)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    joint_criterion: nn.Module | None,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    other_weight: float,
    zero_label_weights: tuple[float, float] = (1.0, 1.0),
    one_label_weights: tuple[float, float] = (1.0, 1.0),
    joint_loss_weight: float = 0.0,
    binary_aux_loss_weight: float = 0.0,
    prediction_mode: str = "binary_multitask",
    threshold: float | tuple[float, float] = 0.5,
    max_grad_norm: float | None = 1.0,
) -> EpochMetrics:
    """
    Train the SA model for one epoch.

    Args:
        - model (nn.Module): SA model.
        - dataloader (DataLoader): Training dataloader.
        - criterion (nn.Module): Binary loss criterion.
        - joint_criterion (nn.Module | None): Joint quadrant loss criterion.
        - optimizer (torch.optim.Optimizer): Optimizer.
        - device (torch.device): Training device.
        - other_weight (float): Extra weight assigned to non-``(1, 1)`` samples.
        - zero_label_weights (tuple[float, float]): Per-target weights for label value 0.
        - one_label_weights (tuple[float, float]): Per-target weights for label value 1.
        - joint_loss_weight (float): Weight for the joint loss when binary loss is primary.
        - binary_aux_loss_weight (float): Weight for the binary auxiliary loss when joint loss is primary.
        - prediction_mode (str): Prediction strategy used by the model.
        - threshold (float | tuple[float, float]): Decision threshold specification.
        - max_grad_norm (float | None): Optional gradient clipping threshold.

    Returns:
        - EpochMetrics: Training metrics for the epoch.
    """
    model.train()
    if joint_criterion is None:
        joint_criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    all_preds: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    valence_threshold, arousal_threshold = normalize_thresholds(threshold)
    threshold_tensor: torch.Tensor | None = None

    progress_bar = tqdm(
        dataloader,
        desc="Train",
        leave=False,
        disable=is_tqdm_disabled(),
    )

    for batch in progress_bar:
        batch = move_batch_to_device(batch, device)

        local_tokens = batch["local_tokens"]
        global_info = batch["global_info"]
        lengths = batch["lengths"]
        labels = batch["labels"].float()

        optimizer.zero_grad()

        logits, joint_logits = model.forward_multitask(
            local_tokens=local_tokens,
            global_info=global_info,
            lengths=lengths,
        )

        binary_loss = compute_weighted_loss(
            criterion=criterion,
            logits=logits,
            labels=labels,
            other_weight=other_weight,
            zero_label_weights=zero_label_weights,
            one_label_weights=one_label_weights,
        )
        joint_targets = labels_to_quadrant_targets(labels)
        joint_loss = joint_criterion(joint_logits, joint_targets)
        if prediction_mode == "joint_primary":
            loss = joint_loss + (binary_aux_loss_weight * binary_loss)
        else:
            loss = binary_loss + (joint_loss_weight * joint_loss)
        loss.backward()

        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()

        batch_size = labels.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size

        with torch.no_grad():
            if prediction_mode == "joint_primary":
                probs = binary_probs_from_joint_logits(joint_logits)
            else:
                probs = torch.sigmoid(logits)
            if threshold_tensor is None:
                threshold_tensor = torch.tensor(
                    [valence_threshold, arousal_threshold],
                    device=probs.device,
                    dtype=probs.dtype,
                )
            preds = (probs >= threshold_tensor).float()
            all_preds.append(preds.detach().cpu())
            all_labels.append(labels.detach().cpu())

            running_metrics = compute_epoch_metrics_from_preds(
                preds=torch.cat(all_preds, dim=0),
                labels=torch.cat(all_labels, dim=0),
                loss=total_loss / total_samples,
            )

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            v_mf1=f"{running_metrics.valence_macro_f1:.4f}",
            a_mf1=f"{running_metrics.arousal_macro_f1:.4f}",
        )

    return compute_epoch_metrics_from_preds(
        preds=torch.cat(all_preds, dim=0),
        labels=torch.cat(all_labels, dim=0),
        loss=total_loss / total_samples,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    joint_criterion: nn.Module | None = None,
    other_weight: float = 1.0,
    zero_label_weights: tuple[float, float] = (1.0, 1.0),
    one_label_weights: tuple[float, float] = (1.0, 1.0),
    joint_loss_weight: float = 0.0,
    binary_aux_loss_weight: float = 0.0,
    prediction_mode: str = "binary_multitask",
    threshold: float | tuple[float, float] = 0.5,
) -> EpochMetrics:
    """
    Evaluate the SA model on one dataloader.

    Args:
        - model (nn.Module): SA model.
        - dataloader (DataLoader): Evaluation dataloader.
        - criterion (nn.Module): Binary loss criterion.
        - device (torch.device): Evaluation device.
        - joint_criterion (nn.Module | None): Joint quadrant loss criterion.
        - other_weight (float): Extra weight assigned to non-``(1, 1)`` samples.
        - zero_label_weights (tuple[float, float]): Per-target weights for label value 0.
        - one_label_weights (tuple[float, float]): Per-target weights for label value 1.
        - joint_loss_weight (float): Weight for the joint loss when binary loss is primary.
        - binary_aux_loss_weight (float): Weight for the binary auxiliary loss when joint loss is primary.
        - prediction_mode (str): Prediction strategy used by the model.
        - threshold (float | tuple[float, float]): Decision threshold specification.

    Returns:
        - EpochMetrics: Evaluation metrics for the dataloader.
    """
    model.eval()
    if joint_criterion is None:
        joint_criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total_samples = 0
    all_preds: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []
    valence_threshold, arousal_threshold = normalize_thresholds(threshold)
    threshold_tensor: torch.Tensor | None = None

    progress_bar = tqdm(
        dataloader,
        desc="Val",
        leave=False,
        disable=is_tqdm_disabled(),
    )

    for batch in progress_bar:
        batch = move_batch_to_device(batch, device)

        local_tokens = batch["local_tokens"]
        global_info = batch["global_info"]
        lengths = batch["lengths"]
        labels = batch["labels"].float()

        logits, joint_logits = model.forward_multitask(
            local_tokens=local_tokens,
            global_info=global_info,
            lengths=lengths,
        )

        binary_loss = compute_weighted_loss(
            criterion=criterion,
            logits=logits,
            labels=labels,
            other_weight=other_weight,
            zero_label_weights=zero_label_weights,
            one_label_weights=one_label_weights,
        )
        joint_targets = labels_to_quadrant_targets(labels)
        joint_loss = joint_criterion(joint_logits, joint_targets)
        if prediction_mode == "joint_primary":
            loss = joint_loss + (binary_aux_loss_weight * binary_loss)
        else:
            loss = binary_loss + (joint_loss_weight * joint_loss)

        batch_size = labels.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size

        if prediction_mode == "joint_primary":
            probs = binary_probs_from_joint_logits(joint_logits)
        else:
            probs = torch.sigmoid(logits)
        if threshold_tensor is None:
            threshold_tensor = torch.tensor(
                [valence_threshold, arousal_threshold],
                device=probs.device,
                dtype=probs.dtype,
            )
        preds = (probs >= threshold_tensor).float()
        all_preds.append(preds.detach().cpu())
        all_labels.append(labels.detach().cpu())

        running_metrics = compute_epoch_metrics_from_preds(
            preds=torch.cat(all_preds, dim=0),
            labels=torch.cat(all_labels, dim=0),
            loss=total_loss / total_samples,
        )

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            v_mf1=f"{running_metrics.valence_macro_f1:.4f}",
            a_mf1=f"{running_metrics.arousal_macro_f1:.4f}",
        )

    return compute_epoch_metrics_from_preds(
        preds=torch.cat(all_preds, dim=0),
        labels=torch.cat(all_labels, dim=0),
        loss=total_loss / total_samples,
    )


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    num_epochs: int = 10,
    threshold: float | tuple[float, float] = 0.5,
    max_grad_norm: float | None = 1.0,
    other_weight: float = 1.0,
    zero_label_weights: tuple[float, float] = (1.0, 1.0),
    one_label_weights: tuple[float, float] = (1.0, 1.0),
    joint_class_weights: torch.Tensor | None = None,
    joint_loss_weight: float = 0.0,
    binary_aux_loss_weight: float = 0.0,
    prediction_mode: str = "binary_multitask",
    early_stopping_patience: int | None = None,
) -> dict[str, list[float]]:
    """
    Train the SA model across multiple epochs and track history.

    Args:
        - model (nn.Module): SA model.
        - train_loader (DataLoader): Training dataloader.
        - val_loader (DataLoader): Validation dataloader.
        - optimizer (torch.optim.Optimizer): Optimizer.
        - device (torch.device): Training device.
        - num_epochs (int): Maximum number of epochs.
        - threshold (float | tuple[float, float]): Default evaluation threshold specification.
        - max_grad_norm (float | None): Optional gradient clipping threshold.
        - other_weight (float): Extra weight assigned to non-``(1, 1)`` samples.
        - zero_label_weights (tuple[float, float]): Per-target weights for label value 0.
        - one_label_weights (tuple[float, float]): Per-target weights for label value 1.
        - joint_class_weights (torch.Tensor | None): Optional class weights for the joint loss.
        - joint_loss_weight (float): Weight for the joint loss when binary loss is primary.
        - binary_aux_loss_weight (float): Weight for the binary auxiliary loss when joint loss is primary.
        - prediction_mode (str): Prediction strategy used by the model.
        - early_stopping_patience (int | None): Number of unimproved epochs tolerated before stopping.

    Returns:
        - dict[str, list[float]]: Training history for all tracked metrics.
    """
    model.to(device)

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    joint_criterion = nn.CrossEntropyLoss(
        weight=joint_class_weights.to(device) if joint_class_weights is not None else None
    )

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_valence_accuracy": [],
        "train_arousal_accuracy": [],
        "train_joint_accuracy": [],
        "train_valence_macro_f1": [],
        "train_arousal_macro_f1": [],
        "train_valence_balanced_accuracy": [],
        "train_arousal_balanced_accuracy": [],
        "train_valence_f1_class_0": [],
        "train_valence_f1_class_1": [],
        "train_arousal_f1_class_0": [],
        "train_arousal_f1_class_1": [],
        "train_recall_00": [],
        "val_loss": [],
        "val_valence_accuracy": [],
        "val_arousal_accuracy": [],
        "val_joint_accuracy": [],
        "val_valence_macro_f1": [],
        "val_arousal_macro_f1": [],
        "val_valence_balanced_accuracy": [],
        "val_arousal_balanced_accuracy": [],
        "val_valence_f1_class_0": [],
        "val_valence_f1_class_1": [],
        "val_arousal_f1_class_0": [],
        "val_arousal_f1_class_1": [],
        "val_recall_00": [],
        "val_tuned_valence_macro_f1": [],
        "val_tuned_arousal_macro_f1": [],
        "val_tuned_recall_00": [],
        "val_tuned_objective": [],
    }

    best_objective = float("-inf")
    best_macro_f1_mean = float("-inf")
    best_val_loss = float("inf")
    best_state_dict: dict[str, Any] | None = None
    epochs_without_improvement = 0

    epoch_bar = tqdm(
        range(1, num_epochs + 1),
        desc="Epochs",
        disable=is_tqdm_disabled(),
    )

    for epoch in epoch_bar:
        epoch_bar.set_description(f"Epoch {epoch}/{num_epochs}")

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            joint_criterion=joint_criterion,
            optimizer=optimizer,
            device=device,
            other_weight=other_weight,
            zero_label_weights=zero_label_weights,
            one_label_weights=one_label_weights,
            joint_loss_weight=joint_loss_weight,
            binary_aux_loss_weight=binary_aux_loss_weight,
            prediction_mode=prediction_mode,
            threshold=threshold,
            max_grad_norm=max_grad_norm,
        )

        val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            joint_criterion=joint_criterion,
            device=device,
            other_weight=other_weight,
            zero_label_weights=zero_label_weights,
            one_label_weights=one_label_weights,
            joint_loss_weight=joint_loss_weight,
            binary_aux_loss_weight=binary_aux_loss_weight,
            prediction_mode=prediction_mode,
            threshold=threshold,
        )
        val_outputs = predict(
            model=model,
            dataloader=val_loader,
            device=device,
            prediction_mode=prediction_mode,
            threshold=0.5,
        )
        best_threshold_result = find_best_thresholds_from_probs(
            probs=val_outputs["probs"],
            labels=val_outputs["labels"],
        )
        tuned_val_metrics = best_threshold_result["metrics"]
        tuned_selection_summary = best_threshold_result["summary"]

        history["train_loss"].append(train_metrics.loss)
        history["train_valence_accuracy"].append(train_metrics.valence_accuracy)
        history["train_arousal_accuracy"].append(train_metrics.arousal_accuracy)
        history["train_joint_accuracy"].append(train_metrics.joint_accuracy)
        history["train_valence_macro_f1"].append(train_metrics.valence_macro_f1)
        history["train_arousal_macro_f1"].append(train_metrics.arousal_macro_f1)
        history["train_valence_balanced_accuracy"].append(
            train_metrics.valence_balanced_accuracy
        )
        history["train_arousal_balanced_accuracy"].append(
            train_metrics.arousal_balanced_accuracy
        )
        history["train_valence_f1_class_0"].append(train_metrics.valence_f1_class_0)
        history["train_valence_f1_class_1"].append(train_metrics.valence_f1_class_1)
        history["train_arousal_f1_class_0"].append(train_metrics.arousal_f1_class_0)
        history["train_arousal_f1_class_1"].append(train_metrics.arousal_f1_class_1)
        history["train_recall_00"].append(train_metrics.recall_00)

        history["val_loss"].append(val_metrics.loss)
        history["val_valence_accuracy"].append(val_metrics.valence_accuracy)
        history["val_arousal_accuracy"].append(val_metrics.arousal_accuracy)
        history["val_joint_accuracy"].append(val_metrics.joint_accuracy)
        history["val_valence_macro_f1"].append(val_metrics.valence_macro_f1)
        history["val_arousal_macro_f1"].append(val_metrics.arousal_macro_f1)
        history["val_valence_balanced_accuracy"].append(
            val_metrics.valence_balanced_accuracy
        )
        history["val_arousal_balanced_accuracy"].append(
            val_metrics.arousal_balanced_accuracy
        )
        history["val_valence_f1_class_0"].append(val_metrics.valence_f1_class_0)
        history["val_valence_f1_class_1"].append(val_metrics.valence_f1_class_1)
        history["val_arousal_f1_class_0"].append(val_metrics.arousal_f1_class_0)
        history["val_arousal_f1_class_1"].append(val_metrics.arousal_f1_class_1)
        history["val_recall_00"].append(val_metrics.recall_00)
        history["val_tuned_valence_macro_f1"].append(
            tuned_val_metrics.valence_macro_f1
        )
        history["val_tuned_arousal_macro_f1"].append(
            tuned_val_metrics.arousal_macro_f1
        )
        history["val_tuned_recall_00"].append(tuned_val_metrics.recall_00)
        history["val_tuned_objective"].append(tuned_selection_summary["objective"])

        val_macro_f1_mean = tuned_selection_summary["macro_f1_mean"]
        val_objective = tuned_selection_summary["objective"]
        if (
            val_objective > best_objective
            or (
                val_objective == best_objective
                and val_macro_f1_mean > best_macro_f1_mean
            )
            or (
                val_objective == best_objective
                and val_macro_f1_mean == best_macro_f1_mean
                and val_metrics.loss < best_val_loss
            )
        ):
            best_objective = val_objective
            best_macro_f1_mean = val_macro_f1_mean
            best_val_loss = val_metrics.loss
            epochs_without_improvement = 0
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
        else:
            epochs_without_improvement += 1

        if (
            early_stopping_patience is not None
            and epochs_without_improvement >= early_stopping_patience
        ):
            print(
                "Early stopping triggered after "
                f"{epoch} epochs without objective improvement."
            )
            break

        epoch_bar.set_postfix(
            train_loss=f"{train_metrics.loss:.4f}",
            val_loss=f"{val_metrics.loss:.4f}",
            v_mf1=f"{tuned_val_metrics.valence_macro_f1:.4f}",
            a_mf1=f"{tuned_val_metrics.arousal_macro_f1:.4f}",
            r00=f"{tuned_val_metrics.recall_00:.4f}",
        )

        print(
            f"Epoch {epoch:03d}/{num_epochs:03d} | "
            f"Train Loss: {train_metrics.loss:.4f} | "
            f"Train V-Acc: {train_metrics.valence_accuracy:.4f} | "
            f"Train A-Acc: {train_metrics.arousal_accuracy:.4f} | "
            f"Train Joint: {train_metrics.joint_accuracy:.4f} | "
            f"Train V-MacroF1: {train_metrics.valence_macro_f1:.4f} | "
            f"Train A-MacroF1: {train_metrics.arousal_macro_f1:.4f} | "
            f"Train R00: {train_metrics.recall_00:.4f} || "
            f"Val Loss: {val_metrics.loss:.4f} | "
            f"Val V-Acc: {val_metrics.valence_accuracy:.4f} | "
            f"Val A-Acc: {val_metrics.arousal_accuracy:.4f} | "
            f"Val Joint: {val_metrics.joint_accuracy:.4f} | "
            f"Val V-MacroF1@0.50: {val_metrics.valence_macro_f1:.4f} | "
            f"Val A-MacroF1@0.50: {val_metrics.arousal_macro_f1:.4f} | "
            f"Val R00@0.50: {val_metrics.recall_00:.4f} || "
            f"Tuned thresholds -> "
            f"V: {best_threshold_result['thresholds']['valence']:.2f} | "
            f"A: {best_threshold_result['thresholds']['arousal']:.2f} | "
            f"Val V-MacroF1: {tuned_val_metrics.valence_macro_f1:.4f} | "
            f"Val A-MacroF1: {tuned_val_metrics.arousal_macro_f1:.4f} | "
            f"Val R00: {tuned_val_metrics.recall_00:.4f}"
        )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return history


@torch.no_grad()
def predict(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    prediction_mode: str = "binary_multitask",
    threshold: float | tuple[float, float] = 0.5,
) -> dict[str, torch.Tensor]:
    """
    Run batched prediction on a dataloader.

    Args:
        - model (nn.Module): SA model.
        - dataloader (DataLoader): Dataloader to run inference on.
        - device (torch.device): Inference device.
        - prediction_mode (str): Prediction strategy used by the model.
        - threshold (float | tuple[float, float]): Decision threshold specification.

    Returns:
        - dict[str, torch.Tensor]: Logits, probabilities, binary predictions, and labels.
    """
    model.eval()
    model.to(device)

    all_logits: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []
    all_preds: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    progress_bar = tqdm(
        dataloader,
        desc="Predict",
        leave=False,
        disable=is_tqdm_disabled(),
    )
    valence_threshold, arousal_threshold = normalize_thresholds(threshold)
    threshold_tensor: torch.Tensor | None = None

    for batch in progress_bar:
        batch = move_batch_to_device(batch, device)

        logits, joint_logits = model.forward_multitask(
            local_tokens=batch["local_tokens"],
            global_info=batch["global_info"],
            lengths=batch["lengths"],
        )

        if prediction_mode == "joint_primary":
            probs = binary_probs_from_joint_logits(joint_logits)
        else:
            probs = torch.sigmoid(logits)
        if threshold_tensor is None:
            threshold_tensor = torch.tensor(
                [valence_threshold, arousal_threshold],
                device=probs.device,
                dtype=probs.dtype,
            )
        preds = (probs >= threshold_tensor).float()

        all_logits.append(logits.cpu())
        all_probs.append(probs.cpu())
        all_preds.append(preds.cpu())
        all_labels.append(batch["labels"].cpu())

    return {
        "logits": torch.cat(all_logits, dim=0),
        "probs": torch.cat(all_probs, dim=0),
        "preds": torch.cat(all_preds, dim=0),
        "labels": torch.cat(all_labels, dim=0),
    }
