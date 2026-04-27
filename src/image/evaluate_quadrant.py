from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.sa.config import PROJECT_ROOT

from .dataset import DEFAULT_MAX_WIDTH, DEFAULT_OUTPUT_DIR, SpectrogramEmotionDataset
from .model_quadrant import SpectrogramQuadrantClassifier
from .train import load_split_metadata, move_batch_to_device
from .train_quadrant import DEFAULT_MODEL_PATH, QUADRANT_TO_VA, compute_quadrant_report, quadrant_to_va


DEFAULT_TEST_CSV = DEFAULT_OUTPUT_DIR / "test" / "metadata_test.csv"


@torch.no_grad()
def predict_quadrants(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Run quadrant inference and collect logits, probabilities, predictions, and labels."""
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_probs: list[torch.Tensor] = []
    all_preds: list[torch.Tensor] = []
    all_targets: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        outputs = model(batch["image"])
        logits = outputs["quadrant_logits"]
        probs = torch.softmax(logits, dim=1)
        preds = logits.argmax(dim=1)

        all_logits.append(logits.cpu())
        all_probs.append(probs.cpu())
        all_preds.append(preds.cpu())
        all_targets.append(batch["quadrant_label"].to(dtype=torch.long).cpu())
        all_labels.append(batch["labels"].float().cpu())

    return {
        "logits": torch.cat(all_logits, dim=0),
        "probs": torch.cat(all_probs, dim=0),
        "preds": torch.cat(all_preds, dim=0),
        "targets": torch.cat(all_targets, dim=0),
        "labels": torch.cat(all_labels, dim=0),
    }


def confusion_matrix(preds: torch.Tensor, targets: torch.Tensor, num_classes: int = 4) -> torch.Tensor:
    """Build a row=true, column=pred confusion matrix."""
    matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    for target, pred in zip(targets.to(dtype=torch.long), preds.to(dtype=torch.long)):
        matrix[int(target), int(pred)] += 1
    return matrix


def binary_stats(preds: torch.Tensor, labels: torch.Tensor) -> dict[str, float | int]:
    """Compute binary classification stats for derived valence or arousal labels."""
    preds = preds.to(dtype=torch.int64)
    labels = labels.to(dtype=torch.int64)
    tp = int(((preds == 1) & (labels == 1)).sum().item())
    tn = int(((preds == 0) & (labels == 0)).sum().item())
    fp = int(((preds == 1) & (labels == 0)).sum().item())
    fn = int(((preds == 0) & (labels == 1)).sum().item())
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)
    balanced_accuracy = (recall + specificity) / 2.0
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "positive_support": int((labels == 1).sum().item()),
        "negative_support": int((labels == 0).sum().item()),
        "predicted_positive": int((preds == 1).sum().item()),
        "predicted_negative": int((preds == 0).sum().item()),
    }


def print_binary_report(name: str, preds: torch.Tensor, labels: torch.Tensor) -> None:
    """Print binary metrics and confusion matrix for one derived VA axis."""
    stats = binary_stats(preds=preds, labels=labels)
    print(f"\n{name} metrics:")
    print(
        f"Accuracy: {stats['accuracy']:.4f} | "
        f"Balanced Acc: {stats['balanced_accuracy']:.4f} | "
        f"Precision: {stats['precision']:.4f} | "
        f"Recall: {stats['recall']:.4f} | "
        f"F1: {stats['f1']:.4f}"
    )
    print(
        f"True label counts -> class 0: {stats['negative_support']} | "
        f"class 1: {stats['positive_support']}"
    )
    print(
        f"Pred label counts -> class 0: {stats['predicted_negative']} | "
        f"class 1: {stats['predicted_positive']}"
    )
    print("Confusion matrix [[TN, FP], [FN, TP]]:")
    print(f"[[{stats['tn']}, {stats['fp']}], [{stats['fn']}, {stats['tp']}]]")


def print_quadrant_report(preds: torch.Tensor, targets: torch.Tensor) -> None:
    """Print class distributions and a 4-class confusion matrix."""
    names = ["V0_A0", "V0_A1", "V1_A0", "V1_A1"]
    print("\nQuadrant distribution:")
    for class_id, name in enumerate(names):
        true_count = int((targets == class_id).sum().item())
        pred_count = int((preds == class_id).sum().item())
        print(f"{class_id} {name} -> true: {true_count} | pred: {pred_count}")

    matrix = confusion_matrix(preds=preds, targets=targets)
    print("\nQuadrant confusion matrix rows=true, cols=pred:")
    print(matrix.tolist())


def majority_baseline(targets: torch.Tensor) -> dict[str, Any]:
    """Compute majority-class baseline metrics for the evaluated split."""
    majority_class = int(torch.bincount(targets.to(dtype=torch.long), minlength=4).argmax().item())
    logits = torch.zeros((targets.numel(), 4), dtype=torch.float32)
    logits[:, majority_class] = 1.0
    return {
        "majority_class": majority_class,
        **compute_quadrant_report(logits=logits, targets=targets),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the quadrant spectrogram model.")
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-width", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device) if args.device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.model_path).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model_config = checkpoint.get("model_config", {})
    train_args = checkpoint.get("train_args", {})
    max_width = args.max_width if args.max_width is not None else int(train_args.get("max_width", DEFAULT_MAX_WIDTH))

    test_df = load_split_metadata(args.test_csv)
    test_dataset = SpectrogramEmotionDataset(metadata_df=test_df, max_width=max_width)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    model = SpectrogramQuadrantClassifier(
        num_quadrants=int(model_config.get("num_quadrants", 4)),
        base_channels=int(model_config.get("base_channels", 16)),
        feature_dim=int(model_config.get("feature_dim", 128)),
        dropout=float(model_config.get("dropout", 0.4)),
        use_auxiliary_heads=bool(model_config.get("use_auxiliary_heads", True)),
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    outputs = predict_quadrants(model=model, dataloader=test_loader, device=device)
    logits = outputs["logits"]
    preds = outputs["preds"]
    targets = outputs["targets"]
    labels = outputs["labels"]
    loss = nn.CrossEntropyLoss()(logits, targets).item()
    metrics = compute_quadrant_report(logits=logits, targets=targets)
    baseline = majority_baseline(targets)

    pred_va = quadrant_to_va(preds)
    target_va = labels

    print(f"Using device: {device}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Test CSV: {Path(args.test_csv).resolve()}")
    print(f"Model path: {checkpoint_path}")
    print(f"Max width: {max_width}")
    print(f"Quadrant mapping: {QUADRANT_TO_VA.tolist()}")
    print(
        f"Test Loss: {loss:.4f} | "
        f"Q-Acc: {metrics['quadrant_accuracy']:.4f} | "
        f"Balanced Acc: {metrics['balanced_accuracy']:.4f} | "
        f"Macro-F1: {metrics['macro_f1']:.4f} | "
        f"V-Acc: {metrics['valence_accuracy']:.4f} | "
        f"A-Acc: {metrics['arousal_accuracy']:.4f}"
    )
    print(
        f"Majority baseline class {baseline['majority_class']} -> "
        f"Q-Acc: {baseline['quadrant_accuracy']:.4f} | "
        f"Balanced Acc: {baseline['balanced_accuracy']:.4f} | "
        f"Macro-F1: {baseline['macro_f1']:.4f}"
    )

    print("\nPrediction tensor shapes:")
    print(f"logits: {tuple(outputs['logits'].shape)}")
    print(f"probs: {tuple(outputs['probs'].shape)}")
    print(f"preds: {tuple(outputs['preds'].shape)}")
    print(f"targets: {tuple(outputs['targets'].shape)}")

    print_quadrant_report(preds=preds, targets=targets)
    print_binary_report(name="Valence", preds=pred_va[:, 0], labels=target_va[:, 0])
    print_binary_report(name="Arousal", preds=pred_va[:, 1], labels=target_va[:, 1])


if __name__ == "__main__":
    main()
