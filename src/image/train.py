from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.sa.config import PROJECT_ROOT

from .dataset import DEFAULT_MAX_WIDTH, DEFAULT_OUTPUT_DIR, SpectrogramEmotionDataset
from .model import AudioEmotionClassifier


DEFAULT_TRAIN_CSV = DEFAULT_OUTPUT_DIR / "train" / "metadata_train.csv"
DEFAULT_TEST_CSV = DEFAULT_OUTPUT_DIR / "test" / "metadata_test.csv"
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "image_best_model.pt"


@dataclass
class EpochMetrics:
    loss: float
    valence_accuracy: float
    arousal_accuracy: float
    joint_accuracy: float


def move_batch_to_device(
    batch: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def load_split_metadata(csv_path: str | Path) -> pd.DataFrame:
    resolved_path = Path(csv_path).resolve()
    if not resolved_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found: {resolved_path}")

    metadata_df = pd.read_csv(resolved_path)
    required_columns = {
        "image_path",
        "valence_label",
        "arousal_label",
        "quadrant_label",
    }
    missing_columns = required_columns.difference(metadata_df.columns)
    if missing_columns:
        raise ValueError(
            f"Metadata CSV is missing required columns: {sorted(missing_columns)}"
        )

    metadata_df["valence_label"] = metadata_df["valence_label"].astype(float)
    metadata_df["arousal_label"] = metadata_df["arousal_label"].astype(float)
    metadata_df["quadrant_label"] = metadata_df["quadrant_label"].astype(int)

    return metadata_df.reset_index(drop=True)


def build_image_dataloader_from_csv(
    csv_path: str | Path,
    batch_size: int,
    max_width: int,
    shuffle: bool,
    num_workers: int,
    pin_memory: bool,
) -> tuple[pd.DataFrame, SpectrogramEmotionDataset, DataLoader]:
    metadata_df = load_split_metadata(csv_path)
    dataset = SpectrogramEmotionDataset(metadata_df=metadata_df, max_width=max_width)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return metadata_df, dataset, dataloader


def infer_image_height(dataset: SpectrogramEmotionDataset) -> int:
    if len(dataset) == 0:
        raise ValueError("Cannot infer image height from an empty dataset.")
    sample = dataset[0]
    image_tensor = sample["image"]
    return int(image_tensor.size(-2))


def get_binary_label_counts(labels_df: pd.DataFrame, column: str) -> tuple[int, int]:
    values = labels_df[column]
    if values.isna().any():
        raise ValueError(f"Column '{column}' contains missing labels.")

    invalid_values = sorted(
        {
            float(value)
            for value in values.unique().tolist()
            if float(value) not in {0.0, 1.0}
        }
    )
    if invalid_values:
        raise ValueError(
            f"Column '{column}' must contain only binary 0/1 labels, got {invalid_values}."
        )

    positives = int(values.eq(1.0).sum())
    negatives = int(values.eq(0.0).sum())
    return positives, negatives


def summarize_label_distribution(
    labels_df: pd.DataFrame,
) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    total_samples = max(len(labels_df), 1)

    for column in ("valence_label", "arousal_label"):
        positives, negatives = get_binary_label_counts(labels_df=labels_df, column=column)
        summary[column] = {
            "positives": positives,
            "negatives": negatives,
            "positive_ratio": positives / total_samples,
            "negative_ratio": negatives / total_samples,
        }

    return summary


def compute_pos_weight(labels_df: pd.DataFrame) -> torch.Tensor:
    weights: list[float] = []
    for column in ("valence_label", "arousal_label"):
        positives, negatives = get_binary_label_counts(labels_df=labels_df, column=column)
        if positives == 0 or negatives == 0:
            weights.append(1.0)
        else:
            weights.append(negatives / positives)
    return torch.tensor(weights, dtype=torch.float32)


def compute_epoch_metrics(
    logits: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.5,
) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).float()
    return {
        "valence_accuracy": (preds[:, 0] == labels[:, 0]).float().mean().item(),
        "arousal_accuracy": (preds[:, 1] == labels[:, 1]).float().mean().item(),
        "joint_accuracy": ((preds == labels).all(dim=1)).float().mean().item(),
    }


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    threshold: float = 0.5,
    max_grad_norm: float | None = 1.0,
) -> EpochMetrics:
    model.train()

    total_loss = 0.0
    total_valence_correct = 0.0
    total_arousal_correct = 0.0
    total_joint_correct = 0.0
    total_samples = 0

    progress_bar = tqdm(dataloader, desc="Train", leave=False)

    for batch in progress_bar:
        batch = move_batch_to_device(batch, device)
        images = batch["image"]
        labels = batch["labels"].float()

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()

        if max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)

        optimizer.step()

        batch_size = labels.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size

        metrics = compute_epoch_metrics(logits=logits.detach(), labels=labels, threshold=threshold)
        total_valence_correct += metrics["valence_accuracy"] * batch_size
        total_arousal_correct += metrics["arousal_accuracy"] * batch_size
        total_joint_correct += metrics["joint_accuracy"] * batch_size

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            v_acc=f"{total_valence_correct / total_samples:.4f}",
            a_acc=f"{total_arousal_correct / total_samples:.4f}",
            joint=f"{total_joint_correct / total_samples:.4f}",
        )

    return EpochMetrics(
        loss=total_loss / total_samples,
        valence_accuracy=total_valence_correct / total_samples,
        arousal_accuracy=total_arousal_correct / total_samples,
        joint_accuracy=total_joint_correct / total_samples,
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    threshold: float = 0.5,
) -> EpochMetrics:
    model.eval()

    total_loss = 0.0
    total_valence_correct = 0.0
    total_arousal_correct = 0.0
    total_joint_correct = 0.0
    total_samples = 0

    progress_bar = tqdm(dataloader, desc="Val", leave=False)

    for batch in progress_bar:
        batch = move_batch_to_device(batch, device)
        images = batch["image"]
        labels = batch["labels"].float()

        logits = model(images)
        loss = criterion(logits, labels)

        batch_size = labels.size(0)
        total_samples += batch_size
        total_loss += loss.item() * batch_size

        metrics = compute_epoch_metrics(logits=logits, labels=labels, threshold=threshold)
        total_valence_correct += metrics["valence_accuracy"] * batch_size
        total_arousal_correct += metrics["arousal_accuracy"] * batch_size
        total_joint_correct += metrics["joint_accuracy"] * batch_size

        progress_bar.set_postfix(
            loss=f"{loss.item():.4f}",
            v_acc=f"{total_valence_correct / total_samples:.4f}",
            a_acc=f"{total_arousal_correct / total_samples:.4f}",
            joint=f"{total_joint_correct / total_samples:.4f}",
        )

    return EpochMetrics(
        loss=total_loss / total_samples,
        valence_accuracy=total_valence_correct / total_samples,
        arousal_accuracy=total_arousal_correct / total_samples,
        joint_accuracy=total_joint_correct / total_samples,
    )


@torch.no_grad()
def predict(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, torch.Tensor]:
    model.eval()
    model.to(device)

    all_logits: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []
    all_preds: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        logits = model(batch["image"])
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).float()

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


def save_checkpoint(
    checkpoint_path: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    history: dict[str, list[float]],
    image_height: int,
    max_width: int,
    best_val_loss: float,
    epoch: int,
    model_config: dict[str, Any],
    train_args: dict[str, Any],
) -> None:
    checkpoint_path = Path(checkpoint_path).resolve()
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "history": history,
            "image_height": image_height,
            "max_width": max_width,
            "best_val_loss": best_val_loss,
            "epoch": epoch,
            "model_config": model_config,
            "train_args": train_args,
        },
        checkpoint_path,
    )


def fit(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    checkpoint_path: str | Path,
    image_height: int,
    max_width: int,
    model_config: dict[str, Any],
    train_args: dict[str, Any],
    num_epochs: int = 10,
    threshold: float = 0.5,
    max_grad_norm: float | None = 1.0,
) -> dict[str, list[float]]:
    model.to(device)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_valence_accuracy": [],
        "train_arousal_accuracy": [],
        "train_joint_accuracy": [],
        "val_loss": [],
        "val_valence_accuracy": [],
        "val_arousal_accuracy": [],
        "val_joint_accuracy": [],
    }

    best_val_loss = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None

    epoch_bar = tqdm(range(1, num_epochs + 1), desc="Epochs")

    for epoch in epoch_bar:
        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            threshold=threshold,
            max_grad_norm=max_grad_norm,
        )
        val_metrics = evaluate(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
        )

        history["train_loss"].append(train_metrics.loss)
        history["train_valence_accuracy"].append(train_metrics.valence_accuracy)
        history["train_arousal_accuracy"].append(train_metrics.arousal_accuracy)
        history["train_joint_accuracy"].append(train_metrics.joint_accuracy)
        history["val_loss"].append(val_metrics.loss)
        history["val_valence_accuracy"].append(val_metrics.valence_accuracy)
        history["val_arousal_accuracy"].append(val_metrics.arousal_accuracy)
        history["val_joint_accuracy"].append(val_metrics.joint_accuracy)

        if val_metrics.loss < best_val_loss:
            best_val_loss = val_metrics.loss
            best_state_dict = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            save_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                history=history,
                image_height=image_height,
                max_width=max_width,
                best_val_loss=best_val_loss,
                epoch=epoch,
                model_config=model_config,
                train_args=train_args,
            )

        epoch_bar.set_postfix(
            train_loss=f"{train_metrics.loss:.4f}",
            val_loss=f"{val_metrics.loss:.4f}",
            val_joint=f"{val_metrics.joint_accuracy:.4f}",
        )
        print(
            f"Epoch {epoch:03d}/{num_epochs:03d} | "
            f"Train Loss: {train_metrics.loss:.4f} | "
            f"Train V-Acc: {train_metrics.valence_accuracy:.4f} | "
            f"Train A-Acc: {train_metrics.arousal_accuracy:.4f} | "
            f"Train Joint: {train_metrics.joint_accuracy:.4f} || "
            f"Val Loss: {val_metrics.loss:.4f} | "
            f"Val V-Acc: {val_metrics.valence_accuracy:.4f} | "
            f"Val A-Acc: {val_metrics.arousal_accuracy:.4f} | "
            f"Val Joint: {val_metrics.joint_accuracy:.4f}"
        )

    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)

    return history


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the spectrogram image model for valence/arousal prediction."
    )
    parser.add_argument("--train-csv", type=Path, default=DEFAULT_TRAIN_CSV)
    parser.add_argument("--val-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH)
    parser.add_argument("--num-chans-out", type=int, default=64)
    parser.add_argument("--lstm-hidden-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    pin_memory = device.type == "cuda"

    train_df, train_dataset, train_loader = build_image_dataloader_from_csv(
        csv_path=args.train_csv,
        batch_size=args.batch_size,
        max_width=args.max_width,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )
    val_df, val_dataset, val_loader = build_image_dataloader_from_csv(
        csv_path=args.val_csv,
        batch_size=args.batch_size,
        max_width=args.max_width,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
    )

    image_height = infer_image_height(train_dataset)
    pos_weight = compute_pos_weight(train_df).to(device)
    label_summary = summarize_label_distribution(train_df)

    model_config = {
        "image_height": image_height,
        "num_chans_out": args.num_chans_out,
        "lstm_hidden_size": args.lstm_hidden_size,
    }
    model = AudioEmotionClassifier(**model_config)
    model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    first_batch = next(iter(train_loader))
    with torch.no_grad():
        sanity_logits = model(first_batch["image"].to(device))

    print(f"Using device: {device}")
    print(f"Train CSV: {Path(args.train_csv).resolve()}")
    print(f"Val CSV: {Path(args.val_csv).resolve()}")
    print(f"Checkpoint path: {Path(args.model_path).resolve()}")
    print(f"Train samples: {len(train_df)}")
    print(f"Val samples: {len(val_df)}")
    print(f"Image height: {image_height}")
    print(f"Max width: {args.max_width}")
    print(
        "Valence train labels -> "
        f"class 0: {label_summary['valence_label']['negatives']} "
        f"({label_summary['valence_label']['negative_ratio']:.2%}) | "
        f"class 1: {label_summary['valence_label']['positives']} "
        f"({label_summary['valence_label']['positive_ratio']:.2%})"
    )
    print(
        "Arousal train labels -> "
        f"class 0: {label_summary['arousal_label']['negatives']} "
        f"({label_summary['arousal_label']['negative_ratio']:.2%}) | "
        f"class 1: {label_summary['arousal_label']['positives']} "
        f"({label_summary['arousal_label']['positive_ratio']:.2%})"
    )
    print(f"Positive class weights [valence, arousal]: {pos_weight.tolist()}")
    print(f"Sanity batch image shape: {tuple(first_batch['image'].shape)}")
    print(f"Sanity batch label shape: {tuple(first_batch['labels'].shape)}")
    print(f"Sanity logits shape: {tuple(sanity_logits.shape)}")

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        device=device,
        checkpoint_path=args.model_path,
        image_height=image_height,
        max_width=args.max_width,
        model_config=model_config,
        train_args=vars(args),
        num_epochs=args.epochs,
        threshold=args.threshold,
        max_grad_norm=args.max_grad_norm,
    )

    final_train_loss = history["train_loss"][-1]
    final_val_loss = history["val_loss"][-1]
    print(f"Training finished. Final train loss: {final_train_loss:.4f}")
    print(f"Training finished. Final val loss: {final_val_loss:.4f}")
    print(f"Best checkpoint saved to: {Path(args.model_path).resolve()}")


if __name__ == "__main__":
    main()
