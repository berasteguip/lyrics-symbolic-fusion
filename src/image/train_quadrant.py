from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from src.sa.config import PROJECT_ROOT

from .dataset import DEFAULT_MAX_WIDTH, DEFAULT_OUTPUT_DIR, SpectrogramEmotionDataset
from .model_quadrant import SpectrogramQuadrantClassifier
from .train import load_split_metadata, move_batch_to_device


DEFAULT_TRAIN_CSV = DEFAULT_OUTPUT_DIR / "train" / "metadata_train.csv"
DEFAULT_VAL_CSV = DEFAULT_OUTPUT_DIR / "test" / "metadata_test.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "image_quadrant_best_model.pt"
QUADRANT_TO_VA = torch.tensor(
    [
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ],
    dtype=torch.float32,
)


@dataclass
class QuadrantMetrics:
    loss: float
    quadrant_accuracy: float
    balanced_accuracy: float
    macro_f1: float
    valence_accuracy: float
    arousal_accuracy: float
    joint_accuracy: float


def build_quadrant_dataloader(
    csv_path: str | Path,
    batch_size: int,
    max_width: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
    weighted_sampler: bool = False,
) -> tuple[pd.DataFrame, SpectrogramEmotionDataset, DataLoader]:
    """Load image metadata and create a dataloader for quadrant training."""
    metadata_df = load_split_metadata(csv_path)
    dataset = SpectrogramEmotionDataset(metadata_df=metadata_df, max_width=max_width)

    sampler = None
    if weighted_sampler:
        class_counts = metadata_df["quadrant_label"].value_counts().to_dict()
        sample_weights = [
            1.0 / float(class_counts[int(label)])
            for label in metadata_df["quadrant_label"].tolist()
        ]
        sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.double),
            num_samples=len(sample_weights),
            replacement=True,
        )
        shuffle = False

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return metadata_df, dataset, dataloader


def compute_class_weights(labels: pd.Series, mode: str) -> torch.Tensor | None:
    """Compute optional class weights for quadrant cross entropy."""
    if mode == "none":
        return None
    counts = labels.astype(int).value_counts().reindex(range(4), fill_value=0)
    safe_counts = counts.clip(lower=1).astype(float)
    if mode == "balanced":
        weights = len(labels) / (4.0 * safe_counts)
    elif mode == "sqrt_balanced":
        weights = (len(labels) / (4.0 * safe_counts)) ** 0.5
    else:
        raise ValueError(f"Unknown class weight mode: {mode}")
    return torch.tensor(weights.tolist(), dtype=torch.float32)


def quadrant_to_va(quadrants: torch.Tensor) -> torch.Tensor:
    """Convert quadrant IDs to valence/arousal binary labels."""
    mapping = QUADRANT_TO_VA.to(quadrants.device)
    return mapping[quadrants.to(dtype=torch.long)]


def compute_quadrant_report(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> dict[str, float]:
    """Compute quadrant, balanced, macro-F1, and derived VA metrics."""
    preds = logits.argmax(dim=1)
    targets = targets.to(dtype=torch.long)
    quadrant_accuracy = (preds == targets).float().mean().item()

    recalls: list[float] = []
    f1s: list[float] = []
    for class_id in range(4):
        pred_positive = preds == class_id
        true_positive = targets == class_id
        tp = int((pred_positive & true_positive).sum().item())
        fp = int((pred_positive & ~true_positive).sum().item())
        fn = int((~pred_positive & true_positive).sum().item())
        support = int(true_positive.sum().item())
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / support if support > 0 else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        recalls.append(recall)
        f1s.append(f1)

    pred_va = quadrant_to_va(preds)
    target_va = quadrant_to_va(targets)
    valence_accuracy = (pred_va[:, 0] == target_va[:, 0]).float().mean().item()
    arousal_accuracy = (pred_va[:, 1] == target_va[:, 1]).float().mean().item()

    return {
        "quadrant_accuracy": quadrant_accuracy,
        "balanced_accuracy": float(sum(recalls) / len(recalls)),
        "macro_f1": float(sum(f1s) / len(f1s)),
        "valence_accuracy": valence_accuracy,
        "arousal_accuracy": arousal_accuracy,
        "joint_accuracy": quadrant_accuracy,
    }


def compute_loss(
    outputs: dict[str, torch.Tensor],
    labels: torch.Tensor,
    quadrant_targets: torch.Tensor,
    quadrant_criterion: nn.Module,
    auxiliary_criterion: nn.Module,
    auxiliary_loss_weight: float,
) -> torch.Tensor:
    """Compute quadrant loss plus optional auxiliary valence/arousal loss."""
    loss = quadrant_criterion(outputs["quadrant_logits"], quadrant_targets)
    if auxiliary_loss_weight > 0 and "valence_logits" in outputs and "arousal_logits" in outputs:
        valence_loss = auxiliary_criterion(outputs["valence_logits"], labels[:, 0].float())
        arousal_loss = auxiliary_criterion(outputs["arousal_logits"], labels[:, 1].float())
        loss = loss + auxiliary_loss_weight * (valence_loss + arousal_loss)
    return loss


def run_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    quadrant_criterion: nn.Module,
    auxiliary_criterion: nn.Module,
    device: torch.device,
    auxiliary_loss_weight: float,
    optimizer: torch.optim.Optimizer | None = None,
    max_grad_norm: float | None = 1.0,
    desc: str = "Train",
) -> QuadrantMetrics:
    """Run one train or validation epoch."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_samples = 0
    all_logits: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []

    progress_bar = tqdm(dataloader, desc=desc, leave=False)
    for batch in progress_bar:
        batch = move_batch_to_device(batch, device)
        images = batch["image"]
        labels = batch["labels"].float()
        quadrant_targets = batch["quadrant_label"].to(dtype=torch.long)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            outputs = model(images)
            loss = compute_loss(
                outputs=outputs,
                labels=labels,
                quadrant_targets=quadrant_targets,
                quadrant_criterion=quadrant_criterion,
                auxiliary_criterion=auxiliary_criterion,
                auxiliary_loss_weight=auxiliary_loss_weight,
            )
            if is_train:
                loss.backward()
                if max_grad_norm is not None:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

        batch_size = int(quadrant_targets.size(0))
        total_samples += batch_size
        total_loss += float(loss.item()) * batch_size
        all_logits.append(outputs["quadrant_logits"].detach().cpu())
        all_targets.append(quadrant_targets.detach().cpu())

        report = compute_quadrant_report(
            logits=torch.cat(all_logits, dim=0),
            targets=torch.cat(all_targets, dim=0),
        )
        progress_bar.set_postfix(
            loss=f"{total_loss / total_samples:.4f}",
            q_acc=f"{report['quadrant_accuracy']:.4f}",
            bal=f"{report['balanced_accuracy']:.4f}",
            f1=f"{report['macro_f1']:.4f}",
        )

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)
    report = compute_quadrant_report(logits=logits, targets=targets)
    return QuadrantMetrics(loss=total_loss / total_samples, **report)


def save_checkpoint(
    path: str | Path,
    model: SpectrogramQuadrantClassifier,
    optimizer: torch.optim.Optimizer,
    history: dict[str, list[float]],
    best_score: float,
    epoch: int,
    train_args: dict[str, Any],
) -> None:
    """Save a quadrant classifier checkpoint."""
    checkpoint_path = Path(path).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "best_score": best_score,
            "epoch": epoch,
            "model_config": model.get_config(),
            "train_args": train_args,
            "quadrant_to_va": QUADRANT_TO_VA.tolist(),
        },
        checkpoint_path,
    )


def fit(
    model: SpectrogramQuadrantClassifier,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    quadrant_criterion: nn.Module,
    auxiliary_criterion: nn.Module,
    device: torch.device,
    checkpoint_path: str | Path,
    train_args: dict[str, Any],
    num_epochs: int,
    auxiliary_loss_weight: float,
    max_grad_norm: float | None,
) -> dict[str, list[float]]:
    """Train the quadrant model and save the best checkpoint by macro F1."""
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_quadrant_accuracy": [],
        "train_balanced_accuracy": [],
        "train_macro_f1": [],
        "val_loss": [],
        "val_quadrant_accuracy": [],
        "val_balanced_accuracy": [],
        "val_macro_f1": [],
    }
    best_score = -1.0
    best_state_dict: dict[str, torch.Tensor] | None = None

    epoch_bar = tqdm(range(1, num_epochs + 1), desc="Epochs")
    for epoch in epoch_bar:
        train_metrics = run_epoch(
            model=model,
            dataloader=train_loader,
            quadrant_criterion=quadrant_criterion,
            auxiliary_criterion=auxiliary_criterion,
            device=device,
            auxiliary_loss_weight=auxiliary_loss_weight,
            optimizer=optimizer,
            max_grad_norm=max_grad_norm,
            desc="Train",
        )
        val_metrics = run_epoch(
            model=model,
            dataloader=val_loader,
            quadrant_criterion=quadrant_criterion,
            auxiliary_criterion=auxiliary_criterion,
            device=device,
            auxiliary_loss_weight=auxiliary_loss_weight,
            optimizer=None,
            max_grad_norm=max_grad_norm,
            desc="Val",
        )

        history["train_loss"].append(train_metrics.loss)
        history["train_quadrant_accuracy"].append(train_metrics.quadrant_accuracy)
        history["train_balanced_accuracy"].append(train_metrics.balanced_accuracy)
        history["train_macro_f1"].append(train_metrics.macro_f1)
        history["val_loss"].append(val_metrics.loss)
        history["val_quadrant_accuracy"].append(val_metrics.quadrant_accuracy)
        history["val_balanced_accuracy"].append(val_metrics.balanced_accuracy)
        history["val_macro_f1"].append(val_metrics.macro_f1)

        score = val_metrics.macro_f1
        if score > best_score:
            best_score = score
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                history=history,
                best_score=best_score,
                epoch=epoch,
                train_args=train_args,
            )

        epoch_bar.set_postfix(
            train_loss=f"{train_metrics.loss:.4f}",
            val_f1=f"{val_metrics.macro_f1:.4f}",
            val_bal=f"{val_metrics.balanced_accuracy:.4f}",
        )
        print(
            f"Epoch {epoch:03d}/{num_epochs:03d} | "
            f"Train Loss: {train_metrics.loss:.4f} | "
            f"Train Q-Acc: {train_metrics.quadrant_accuracy:.4f} | "
            f"Train Bal: {train_metrics.balanced_accuracy:.4f} | "
            f"Train Macro-F1: {train_metrics.macro_f1:.4f} || "
            f"Val Loss: {val_metrics.loss:.4f} | "
            f"Val Q-Acc: {val_metrics.quadrant_accuracy:.4f} | "
            f"Val Bal: {val_metrics.balanced_accuracy:.4f} | "
            f"Val Macro-F1: {val_metrics.macro_f1:.4f}"
        )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    return history


def print_distribution(name: str, metadata_df: pd.DataFrame) -> None:
    """Print quadrant and derived binary label distributions."""
    print(f"{name} samples: {len(metadata_df)}")
    print(f"{name} quadrant labels:")
    print(metadata_df["quadrant_label"].value_counts().sort_index())
    print(f"{name} joint labels:")
    print(metadata_df.groupby(["valence_label", "arousal_label"]).size())


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a quadrant CNN for spectrogram emotion classification.")
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_VAL_CSV)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--feature-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.4)
    parser.add_argument("--auxiliary-loss-weight", type=float, default=0.3)
    parser.add_argument("--class-weight", type=str, default="none", choices=["none", "balanced", "sqrt_balanced"])
    parser.add_argument("--weighted-sampler", type=lambda x: str(x).lower() == "true", default=True)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device) if args.device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pin_memory = device.type == "cuda"

    train_df, train_dataset, train_loader = build_quadrant_dataloader(
        csv_path=args.train_csv,
        batch_size=args.batch_size,
        max_width=args.max_width,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        weighted_sampler=args.weighted_sampler,
    )
    val_df, val_dataset, val_loader = build_quadrant_dataloader(
        csv_path=args.val_csv,
        batch_size=args.batch_size,
        max_width=args.max_width,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        weighted_sampler=False,
    )

    class_weights = compute_class_weights(train_df["quadrant_label"], mode=args.class_weight)
    if class_weights is not None:
        class_weights = class_weights.to(device)

    model = SpectrogramQuadrantClassifier(
        base_channels=args.base_channels,
        feature_dim=args.feature_dim,
        dropout=args.dropout,
        use_auxiliary_heads=args.auxiliary_loss_weight > 0,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    quadrant_criterion = nn.CrossEntropyLoss(weight=class_weights)
    auxiliary_criterion = nn.BCEWithLogitsLoss()

    first_batch = next(iter(train_loader))
    with torch.no_grad():
        sanity_outputs = model(first_batch["image"].to(device))

    print(f"Using device: {device}")
    print(f"Train CSV: {Path(args.train_csv).resolve()}")
    print(f"Val CSV: {Path(args.val_csv).resolve()}")
    print(f"Checkpoint path: {Path(args.model_path).resolve()}")
    print(f"Max width: {args.max_width}")
    print(f"Weighted sampler: {args.weighted_sampler}")
    print(f"Class weight mode: {args.class_weight}")
    print(f"Class weights: {None if class_weights is None else class_weights.detach().cpu().tolist()}")
    print_distribution("Train", train_df)
    print_distribution("Val", val_df)
    print(f"Sanity batch image shape: {tuple(first_batch['image'].shape)}")
    print(f"Sanity quadrant logits shape: {tuple(sanity_outputs['quadrant_logits'].shape)}")

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        quadrant_criterion=quadrant_criterion,
        auxiliary_criterion=auxiliary_criterion,
        device=device,
        checkpoint_path=args.model_path,
        train_args=vars(args),
        num_epochs=args.epochs,
        auxiliary_loss_weight=args.auxiliary_loss_weight,
        max_grad_norm=args.max_grad_norm,
    )

    print(f"Training finished. Final train loss: {history['train_loss'][-1]:.4f}")
    print(f"Training finished. Final val loss: {history['val_loss'][-1]:.4f}")
    print(f"Best checkpoint saved to: {Path(args.model_path).resolve()}")


if __name__ == "__main__":
    main()
