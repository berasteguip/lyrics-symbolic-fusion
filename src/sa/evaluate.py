from __future__ import annotations

import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import PROJECT_ROOT, tokenized_split_dir
from .dataset import (
    SymbolicMusicDataset,
    load_tokenized_split,
    symbolic_music_collate_fn,
)
from .model import SymbolicMusicLSTM
from .train import (
    compute_binary_classification_stats,
    evaluate,
    load_thresholds,
    predict,
)


def load_model_config(config_path: str | None) -> dict[str, object]:
    """
    Load the saved SA model configuration and merge it with defaults.

    Args:
        - config_path (str | None): Path to the JSON configuration file. If ``None``,
          default values are used.

    Returns:
        - dict[str, object]: Model configuration dictionary ready to instantiate the model.
    """
    default_config: dict[str, object] = {
        "global_dim": 26,
        "hidden_dim": 128,
        "lstm_num_layers": 1,
        "bidirectional": True,
        "dropout": 0.3,
        "sequence_level": "bar",
        "pooling_method": "attention",
        "max_seq_len": 1024,
        "prediction_mode": "binary_multitask",
    }
    if config_path is None:
        return default_config

    with open(config_path, "r", encoding="utf-8") as fp:
        payload = json.load(fp)

    default_config.update(payload)
    return default_config


def sync_model_config_with_checkpoint(
    model_config: dict[str, object],
    state_dict: dict[str, torch.Tensor],
) -> dict[str, object]:
    synced_config = dict(model_config)

    if "lstm.weight_hh_l0" in state_dict:
        synced_config["hidden_dim"] = int(state_dict["lstm.weight_hh_l0"].shape[1])

    synced_config["bidirectional"] = any(
        key.startswith("lstm.") and key.endswith("_reverse")
        for key in state_dict
    )

    if "pool.score.weight" in state_dict:
        synced_config["pooling_method"] = "attention"
    elif "pool.score.bias" not in state_dict:
        synced_config["pooling_method"] = str(model_config["pooling_method"])

    sequence_output_dim = int(synced_config["hidden_dim"]) * (
        2 if bool(synced_config["bidirectional"]) else 1
    )
    for head_key in ("shared_head.0.weight", "classifier.0.weight"):
        if head_key in state_dict:
            inferred_global_dim = int(state_dict[head_key].shape[1]) - sequence_output_dim
            if inferred_global_dim > 0:
                synced_config["global_dim"] = inferred_global_dim
            break

    if synced_config != model_config:
        print(
            "Checkpoint/config mismatch -> using architecture inferred from checkpoint. "
            f"config: {model_config} | inferred: {synced_config}"
        )

    return synced_config


def print_binary_report(
    name: str,
    preds: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    """
    Print a detailed binary classification report for one target.

    Args:
        - name (str): Human-readable target name.
        - preds (torch.Tensor): Predicted binary labels.
        - labels (torch.Tensor): Ground-truth binary labels.

    Returns:
        - None.
    """
    stats = compute_binary_classification_stats(preds=preds, labels=labels)

    print(f"\n{name} metrics:")
    print(
        f"Accuracy: {stats['accuracy']:.4f} | "
        f"Macro-F1: {stats['macro_f1']:.4f} | "
        f"Balanced Acc: {stats['balanced_accuracy']:.4f}"
    )
    print(
        f"Class 1 -> Precision: {stats['precision_class_1']:.4f} | "
        f"Recall: {stats['recall_class_1']:.4f} | "
        f"F1: {stats['f1_class_1']:.4f}"
    )
    print(
        f"Class 0 -> Precision: {stats['precision_class_0']:.4f} | "
        f"Recall: {stats['recall_class_0']:.4f} | "
        f"F1: {stats['f1_class_0']:.4f}"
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
    print(
        f"[[{stats['tn']}, {stats['fp']}], "
        f"[{stats['fn']}, {stats['tp']}]]"
    )


def print_joint_distribution_report(
    preds: torch.Tensor,
    labels: torch.Tensor,
) -> None:
    """
    Print the true and predicted counts for the four joint quadrants.

    Args:
        - preds (torch.Tensor): Predicted binary labels with shape ``(num_samples, 2)``.
        - labels (torch.Tensor): Ground-truth binary labels with shape ``(num_samples, 2)``.

    Returns:
        - None.
    """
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
        print(
            f"{class_names[pair]} -> true: {true_count} | pred: {pred_count}"
        )


def main() -> None:
    """
    Evaluate the best saved SA checkpoint on the test split.

    Args:
        - None.

    Returns:
        - None.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    test_split_dir = tokenized_split_dir("test")
    best_model_path = PROJECT_ROOT / "models" / "best_model.pt"
    threshold_path = PROJECT_ROOT / "models" / "best_thresholds.json"
    config_path = PROJECT_ROOT / "models" / "best_model_config.json"

    if not best_model_path.exists():
        raise FileNotFoundError(
            f"Best model not found at: {best_model_path}. "
            "Train the model first so that models/best_model.pt exists."
        )

    model_config = load_model_config(
        str(config_path) if config_path.exists() else None
    )

    test_df = load_tokenized_split(test_split_dir)

    test_dataset = SymbolicMusicDataset(
        df=test_df,
        split_dir=test_split_dir,
        max_seq_len=int(model_config["max_seq_len"]),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        collate_fn=symbolic_music_collate_fn,
        num_workers=0,
        pin_memory=False,
    )

    state_dict = torch.load(best_model_path, map_location=device)
    model_config = sync_model_config_with_checkpoint(model_config, state_dict)

    model = SymbolicMusicLSTM(
        global_dim=int(model_config["global_dim"]),
        lstm_hidden_dim=int(model_config["hidden_dim"]),
        lstm_num_layers=int(model_config["lstm_num_layers"]),
        bidirectional=bool(model_config["bidirectional"]),
        dropout=float(model_config["dropout"]),
        sequence_level=str(model_config["sequence_level"]),
        pooling_method=str(model_config["pooling_method"]),
    )
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys or unexpected_keys:
        print(
            "Checkpoint compatibility note -> "
            f"missing: {len(missing_keys)} | unexpected: {len(unexpected_keys)}"
        )
    model.to(device)

    criterion = nn.BCEWithLogitsLoss(reduction="none")
    thresholds = load_thresholds(threshold_path)
    if thresholds is None:
        thresholds = (0.5, 0.5)

    print("Starting evaluation on test set...")
    print(
        "Model config -> "
        f"hidden_dim: {model_config['hidden_dim']} | "
        f"layers: {model_config['lstm_num_layers']} | "
        f"bidirectional: {model_config['bidirectional']} | "
        f"sequence_level: {model_config['sequence_level']} | "
        f"pooling: {model_config['pooling_method']} | "
        f"max_seq_len: {model_config['max_seq_len']} | "
        f"prediction_mode: {model_config['prediction_mode']}"
    )
    print(
        f"Using thresholds -> valence: {thresholds[0]:.2f} | "
        f"arousal: {thresholds[1]:.2f}"
    )

    test_metrics = evaluate(
        model=model,
        dataloader=test_loader,
        criterion=criterion,
        device=device,
        prediction_mode=str(model_config["prediction_mode"]),
        threshold=thresholds,
    )

    print(
        f"Test Loss: {test_metrics.loss:.4f} | "
        f"Test V-Acc: {test_metrics.valence_accuracy:.4f} | "
        f"Test A-Acc: {test_metrics.arousal_accuracy:.4f} | "
        f"Test Joint: {test_metrics.joint_accuracy:.4f} | "
        f"Test V-MacroF1: {test_metrics.valence_macro_f1:.4f} | "
        f"Test A-MacroF1: {test_metrics.arousal_macro_f1:.4f} | "
        f"Test R00: {test_metrics.recall_00:.4f}"
    )

    outputs = predict(
        model=model,
        dataloader=test_loader,
        device=device,
        prediction_mode=str(model_config["prediction_mode"]),
        threshold=thresholds,
    )

    preds = outputs["preds"]
    labels = outputs["labels"]

    print_binary_report(
        name="Valence",
        preds=preds[:, 0],
        labels=labels[:, 0],
    )
    print_binary_report(
        name="Arousal",
        preds=preds[:, 1],
        labels=labels[:, 1],
    )
    print_joint_distribution_report(preds=preds, labels=labels)


if __name__ == "__main__":
    main()
