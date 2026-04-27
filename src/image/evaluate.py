from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.sa.config import PROJECT_ROOT

from .dataset import DEFAULT_MAX_WIDTH, DEFAULT_OUTPUT_DIR, SpectrogramEmotionDataset
from .model import AudioEmotionClassifier
from .train import DEFAULT_MODEL_PATH, load_split_metadata, predict


DEFAULT_TEST_CSV = DEFAULT_OUTPUT_DIR / "test" / "metadata_test.csv"


def compute_binary_classification_stats(
    preds: torch.Tensor,
    labels: torch.Tensor,
) -> dict[str, float | int]:
    preds = preds.to(dtype=torch.int64)
    labels = labels.to(dtype=torch.int64)

    tp = int(((preds == 1) & (labels == 1)).sum().item())
    tn = int(((preds == 0) & (labels == 0)).sum().item())
    fp = int(((preds == 1) & (labels == 0)).sum().item())
    fn = int(((preds == 0) & (labels == 1)).sum().item())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (
        (2 * precision * recall) / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    accuracy = (tp + tn) / max(tp + tn + fp + fn, 1)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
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


def print_binary_report(
    name: str,
    preds: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    stats = compute_binary_classification_stats(preds=preds, labels=labels)

    print(f"\n{name} metrics:")
    print(
        f"Accuracy: {stats['accuracy']:.4f} | "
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


def print_joint_distribution_report(
    preds: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    class_names = {
        (0, 0): "V0_A0",
        (0, 1): "V0_A1",
        (1, 0): "V1_A0",
        (1, 1): "V1_A1",
    }

    print("\nJoint label distribution:")
    for pair in [(0, 0), (0, 1), (1, 0), (1, 1)]:
        true_count = int(
            ((labels[:, 0] == pair[0]) & (labels[:, 1] == pair[1])).sum().item()
        )
        pred_count = int(
            ((preds[:, 0] == pair[0]) & (preds[:, 1] == pair[1])).sum().item()
        )
        print(f"{class_names[pair]} -> true: {true_count} | pred: {pred_count}")


def evaluate_model(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict[str, Any]:
    outputs = predict(
        model=model,
        dataloader=dataloader,
        device=device,
        threshold=threshold,
    )
    labels = outputs["labels"]
    logits = outputs["logits"]
    probs = outputs["probs"]
    preds = outputs["preds"]

    loss = nn.BCEWithLogitsLoss()(logits, labels).item()
    valence_accuracy = (preds[:, 0] == labels[:, 0]).float().mean().item()
    arousal_accuracy = (preds[:, 1] == labels[:, 1]).float().mean().item()
    joint_accuracy = ((preds == labels).all(dim=1)).float().mean().item()

    return {
        "loss": loss,
        "valence_accuracy": valence_accuracy,
        "arousal_accuracy": arousal_accuracy,
        "joint_accuracy": joint_accuracy,
        "logits": logits,
        "probs": probs,
        "preds": preds,
        "labels": labels,
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the spectrogram image model on the test split."
    )
    parser.add_argument("--test-csv", type=Path, default=DEFAULT_TEST_CSV)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-width", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    if args.device is not None:
        device = torch.device(args.device)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = Path(args.model_path).resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found at: {checkpoint_path}. Train the model first."
        )

    checkpoint = torch.load(checkpoint_path, map_location=device)
    if "model_state_dict" in checkpoint:
        model_state_dict = checkpoint["model_state_dict"]
        model_config = checkpoint.get("model_config", {})
        checkpoint_max_width = checkpoint.get("max_width", DEFAULT_MAX_WIDTH)
        checkpoint_image_height = checkpoint.get("image_height")
    else:
        model_state_dict = checkpoint
        model_config = {}
        checkpoint_max_width = DEFAULT_MAX_WIDTH
        checkpoint_image_height = None

    max_width = args.max_width if args.max_width is not None else checkpoint_max_width

    test_df = load_split_metadata(args.test_csv)
    test_dataset = SpectrogramEmotionDataset(metadata_df=test_df, max_width=max_width)
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    if checkpoint_image_height is None:
        checkpoint_image_height = int(test_dataset[0]["image"].size(-2))

    model = AudioEmotionClassifier(
        image_height=checkpoint_image_height,
        num_chans_out=int(model_config.get("num_chans_out", 64)),
        lstm_hidden_size=int(model_config.get("lstm_hidden_size", 128)),
    )
    model.load_state_dict(model_state_dict)
    model.to(device)

    results = evaluate_model(
        model=model,
        dataloader=test_loader,
        device=device,
        threshold=args.threshold,
    )

    print(f"Using device: {device}")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Test CSV: {Path(args.test_csv).resolve()}")
    print(f"Model path: {checkpoint_path}")
    print(f"Max width: {max_width}")
    print(
        f"Test Loss: {results['loss']:.4f} | "
        f"Test V-Acc: {results['valence_accuracy']:.4f} | "
        f"Test A-Acc: {results['arousal_accuracy']:.4f} | "
        f"Test Joint: {results['joint_accuracy']:.4f}"
    )

    print("Prediction tensor shapes:")
    print(f"logits: {tuple(results['logits'].shape)}")
    print(f"probs: {tuple(results['probs'].shape)}")
    print(f"preds: {tuple(results['preds'].shape)}")
    print(f"labels: {tuple(results['labels'].shape)}")

    print_binary_report(
        name="Valence",
        preds=results["preds"][:, 0],
        labels=results["labels"][:, 0],
    )
    print_binary_report(
        name="Arousal",
        preds=results["preds"][:, 1],
        labels=results["labels"][:, 1],
    )
    print_joint_distribution_report(
        preds=results["preds"],
        labels=results["labels"],
    )


if __name__ == "__main__":
    main()
