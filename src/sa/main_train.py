from __future__ import annotations

import os
import random
import json

import pandas as pd
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .config import PROJECT_ROOT, tokenized_split_dir
from .dataset import (
    SymbolicMusicDataset,
    load_tokenized_split,
    symbolic_music_collate_fn,
)
from .model import SymbolicMusicLSTM
from .train import (
    compute_metrics_from_probs,
    find_best_thresholds_from_probs,
    fit,
    predict,
    save_thresholds,
)

BEST_MODEL_FILENAME = "best_model.pt"
BEST_THRESHOLDS_FILENAME = "best_thresholds.json"
BEST_MODEL_CONFIG_FILENAME = "best_model_config.json"

DEFAULT_MODEL_CONFIG: dict[str, object] = {
    "global_dim": 26,
    "hidden_dim": 128,
    "lstm_num_layers": 1,
    "bidirectional": True,
    "dropout": 0.3,
    "sequence_level": "bar",
    "pooling_method": "attention",
    "max_seq_len": 1024,
    "prediction_mode": "binary_multitask",
    "binary_aux_loss_weight": 0.25,
}


def parse_bool_env(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def load_training_model_config(
    config_path: str | os.PathLike[str],
) -> dict[str, object]:
    config = dict(DEFAULT_MODEL_CONFIG)

    if os.path.exists(config_path):
        with open(config_path, "r", encoding="utf-8") as fp:
            config.update(json.load(fp))

    env_overrides: dict[str, tuple[str, object]] = {
        "SA_GLOBAL_DIM": ("global_dim", int),
        "SA_HIDDEN_DIM": ("hidden_dim", int),
        "SA_LSTM_NUM_LAYERS": ("lstm_num_layers", int),
        "SA_BIDIRECTIONAL": ("bidirectional", parse_bool_env),
        "SA_DROPOUT": ("dropout", float),
        "SA_SEQUENCE_LEVEL": ("sequence_level", str),
        "SA_POOLING": ("pooling_method", str),
        "SA_MAX_SEQ_LEN": ("max_seq_len", int),
        "SA_PREDICTION_MODE": ("prediction_mode", str),
        "SA_BINARY_AUX_LOSS_WEIGHT": ("binary_aux_loss_weight", float),
    }

    for env_name, (config_key, caster) in env_overrides.items():
        env_value = os.environ.get(env_name)
        if env_value is not None:
            config[config_key] = caster(env_value)

    return config


def oversample_by_quadrant(
    train_df: pd.DataFrame,
    target_ratio: float = 0.6,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Apply moderate oversampling by ``quadrant_label``.

    The majority class remains unchanged.
    Each minority class is expanded up to:
        target_size = int(max_class_size * target_ratio)

    but only if that class is below the target size.
    """
    if "quadrant_label" not in train_df.columns:
        raise ValueError("Column 'quadrant_label' does not exist in train_df.")

    class_counts = train_df["quadrant_label"].value_counts().sort_index()
    max_class_size = int(class_counts.max())
    target_size = int(max_class_size * target_ratio)

    resampled_parts: list[pd.DataFrame] = []

    for _, group_df in train_df.groupby("quadrant_label"):
        group_df = group_df.copy()
        current_size = len(group_df)

        if current_size < target_size:
            extra_needed = target_size - current_size

            extra_df = group_df.sample(
                n=extra_needed,
                replace=True,
                random_state=random_state,
            )

            group_df = pd.concat(
                [group_df, extra_df],
                axis=0,
                ignore_index=True,
            )

        resampled_parts.append(group_df)

    balanced_df = pd.concat(resampled_parts, axis=0, ignore_index=True)
    balanced_df = balanced_df.sample(
        frac=1.0,
        random_state=random_state,
    ).reset_index(drop=True)

    return balanced_df


def compute_label_value_weights(
    *,
    weight_mode: str,
    valence_zero_count: int,
    valence_one_count: int,
    arousal_zero_count: int,
    arousal_one_count: int,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """
    Compute per-label weights for valence and arousal targets.

    Args:
        - weight_mode (str): Weighting strategy name.
        - valence_zero_count (int): Number of valence class-0 samples.
        - valence_one_count (int): Number of valence class-1 samples.
        - arousal_zero_count (int): Number of arousal class-0 samples.
        - arousal_one_count (int): Number of arousal class-1 samples.

    Returns:
        - tuple containing:
            - tuple[float, float]: Weights for label value 0 in valence and arousal.
            - tuple[float, float]: Weights for label value 1 in valence and arousal.
    """
    if weight_mode == "none":
        return (1.0, 1.0), (1.0, 1.0)

    valence_ratio = valence_one_count / max(valence_zero_count, 1)
    arousal_ratio = arousal_one_count / max(arousal_zero_count, 1)

    if weight_mode in {"sqrt_ratio", "ratio", "mild_sqrt_ratio"}:
        blend = float(os.environ.get("SA_ZERO_WEIGHT_BLEND", "0.35"))
        max_weight = float(os.environ.get("SA_ZERO_WEIGHT_MAX", "1.40"))
        if weight_mode == "sqrt_ratio":
            return (valence_ratio**0.5, arousal_ratio**0.5), (1.0, 1.0)
        if weight_mode == "ratio":
            return (valence_ratio, arousal_ratio), (1.0, 1.0)
        valence_weight = 1.0 + (blend * ((valence_ratio**0.5) - 1.0))
        arousal_weight = 1.0 + (blend * ((arousal_ratio**0.5) - 1.0))
        return (
            min(valence_weight, max_weight),
            min(arousal_weight, max_weight),
        ), (
            1.0,
            1.0,
        )

    if weight_mode == "balanced":
        valence_total = valence_zero_count + valence_one_count
        arousal_total = arousal_zero_count + arousal_one_count
        valence_zero_weight = valence_total / max(2 * valence_zero_count, 1)
        valence_one_weight = valence_total / max(2 * valence_one_count, 1)
        arousal_zero_weight = arousal_total / max(2 * arousal_zero_count, 1)
        arousal_one_weight = arousal_total / max(2 * arousal_one_count, 1)
        return (
            valence_zero_weight,
            arousal_zero_weight,
        ), (
            valence_one_weight,
            arousal_one_weight,
        )

    if weight_mode == "mild_balanced":
        blend = float(os.environ.get("SA_LABEL_WEIGHT_BLEND", "0.35"))
        valence_total = valence_zero_count + valence_one_count
        arousal_total = arousal_zero_count + arousal_one_count
        valence_zero_target = valence_total / max(2 * valence_zero_count, 1)
        valence_one_target = valence_total / max(2 * valence_one_count, 1)
        arousal_zero_target = arousal_total / max(2 * arousal_zero_count, 1)
        arousal_one_target = arousal_total / max(2 * arousal_one_count, 1)
        return (
            1.0 + (blend * (valence_zero_target - 1.0)),
            1.0 + (blend * (arousal_zero_target - 1.0)),
        ), (
            1.0 + (blend * (valence_one_target - 1.0)),
            1.0 + (blend * (arousal_one_target - 1.0)),
        )

    raise ValueError(
        "Unsupported SA_LABEL_WEIGHT_MODE. "
        "Use one of: none, mild_sqrt_ratio, sqrt_ratio, ratio, balanced, mild_balanced."
    )


def compute_joint_class_weights(
    quadrant_counts: pd.Series,
) -> torch.Tensor:
    """
    Compute class weights for the four joint valence-arousal quadrants.

    Args:
        - quadrant_counts (pd.Series): Counts indexed by quadrant label.

    Returns:
        - torch.Tensor: Weight tensor of shape ``(4,)``.
    """
    total = int(quadrant_counts.sum())
    weights: list[float] = []
    quadrant_boosts = [
        float(os.environ.get("SA_JOINT_WEIGHT_Q00", "1.0")),
        float(os.environ.get("SA_JOINT_WEIGHT_Q01", "1.0")),
        float(os.environ.get("SA_JOINT_WEIGHT_Q10", "1.0")),
        float(os.environ.get("SA_JOINT_WEIGHT_Q11", "1.0")),
    ]
    for quadrant in range(4):
        count = int(quadrant_counts.get(quadrant, 0))
        base_weight = total / max(4 * count, 1)
        weights.append(base_weight * quadrant_boosts[quadrant])
    return torch.tensor(weights, dtype=torch.float32)


def save_run_config(
    path: str | os.PathLike[str],
    config: dict[str, object],
) -> None:
    """
    Save the configuration of a training run to disk.

    Args:
        - path (str | os.PathLike[str]): Destination JSON path.
        - config (dict[str, object]): Configuration values to serialize.

    Returns:
        - None.
    """
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(config, fp, indent=2)


def load_compatible_state_dict(
    model: SymbolicMusicLSTM,
    state_dict: dict[str, torch.Tensor],
) -> tuple[list[str], list[str], list[str]]:
    model_state = model.state_dict()
    compatible_state_dict = {
        key: value
        for key, value in state_dict.items()
        if key in model_state and model_state[key].shape == value.shape
    }
    skipped_keys = [
        key
        for key, value in state_dict.items()
        if key not in model_state or model_state[key].shape != value.shape
    ]
    missing_keys, unexpected_keys = model.load_state_dict(
        compatible_state_dict,
        strict=False,
    )
    return missing_keys, unexpected_keys, skipped_keys


def main() -> None:
    """
    Train the symbolic SA model and save the best checkpoint and thresholds.

    Args:
        - None.

    Returns:
        - None.
    """
    seed = int(os.environ.get("SA_SEED", "42"))
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    oversample_ratio = float(os.environ.get("SA_OVERSAMPLE_RATIO", "0.0"))
    sampler_mode = os.environ.get("SA_SAMPLER_MODE", "quadrant_sqrt_inverse")
    batch_size = int(os.environ.get("SA_BATCH_SIZE", "32"))
    num_epochs = int(os.environ.get("SA_NUM_EPOCHS", "40"))
    learning_rate = float(os.environ.get("SA_LR", "1e-3"))
    weight_decay = float(os.environ.get("SA_WEIGHT_DECAY", "1e-4"))
    joint_loss_weight = float(os.environ.get("SA_JOINT_LOSS_WEIGHT", "0.15"))
    init_from_best = os.environ.get("SA_INIT_FROM_BEST", "0") == "1"
    early_stopping_patience_env = os.environ.get("SA_EARLY_STOPPING_PATIENCE")
    early_stopping_patience = (
        int(early_stopping_patience_env)
        if early_stopping_patience_env is not None
        else 4
    )

    generator = torch.Generator().manual_seed(seed)

    train_split_dir = tokenized_split_dir("train")
    val_split_dir = tokenized_split_dir("val")

    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = models_dir / BEST_MODEL_FILENAME
    threshold_path = models_dir / BEST_THRESHOLDS_FILENAME
    run_config_path = models_dir / BEST_MODEL_CONFIG_FILENAME

    model_config = load_training_model_config(run_config_path)
    print(f"Model config source: {run_config_path}")
    global_dim = int(model_config["global_dim"])
    hidden_dim = int(model_config["hidden_dim"])
    lstm_num_layers = int(model_config["lstm_num_layers"])
    bidirectional = bool(model_config["bidirectional"])
    dropout = float(model_config["dropout"])
    sequence_level = str(model_config["sequence_level"])
    pooling_method = str(model_config["pooling_method"])
    max_seq_len = int(model_config["max_seq_len"])
    prediction_mode = str(model_config["prediction_mode"])
    binary_aux_loss_weight = float(model_config["binary_aux_loss_weight"])

    train_df = load_tokenized_split(train_split_dir)
    val_df = load_tokenized_split(val_split_dir)

    print("Original train distribution by quadrant:")
    print(train_df["quadrant_label"].value_counts().sort_index())

    print("Original train distribution by (valence_label, arousal_label):")
    print(
        train_df.groupby(["valence_label", "arousal_label"])
        .size()
        .sort_index()
    )

    if oversample_ratio > 0.0:
        train_df = oversample_by_quadrant(
            train_df=train_df,
            target_ratio=oversample_ratio,
            random_state=seed,
        )
        print(f"Train samples after oversampling: {len(train_df)}")
    else:
        print("Oversampling disabled.")

    print("Train distribution used for training:")
    print(train_df["quadrant_label"].value_counts().sort_index())

    print("Train distribution by (valence_label, arousal_label):")
    print(
        train_df.groupby(["valence_label", "arousal_label"])
        .size()
        .sort_index()
    )

    is_11 = (
        (train_df["valence_label"] == 1.0)
        & (train_df["arousal_label"] == 1.0)
    )

    num_11 = int(is_11.sum())
    num_other = int(len(train_df) - num_11)

    if num_11 == 0:
        raise ValueError("No (1,1) samples found in train_df.")

    if num_other == 0:
        raise ValueError("All samples are (1,1); there are no other classes to reweight.")

    other_weight_mode = os.environ.get("SA_OTHER_WEIGHT_MODE", "unity")
    other_weight_override = os.environ.get("SA_OTHER_WEIGHT_VALUE")
    if other_weight_override is not None:
        other_weight = float(other_weight_override)
        other_weight_mode = f"manual({other_weight:.4f})"
    elif other_weight_mode == "unity":
        other_weight = 1.0
    elif other_weight_mode == "legacy":
        other_weight = num_11 / num_other
    elif other_weight_mode == "sqrt_inverse":
        other_weight = (num_other / num_11) ** 0.5
    elif other_weight_mode == "inverse":
        other_weight = num_other / num_11
    else:
        raise ValueError(
            "Unsupported SA_OTHER_WEIGHT_MODE. "
            "Use one of: unity, legacy, sqrt_inverse, inverse."
        )

    valence_zero_count = int((train_df["valence_label"] == 0.0).sum())
    valence_one_count = int((train_df["valence_label"] == 1.0).sum())
    arousal_zero_count = int((train_df["arousal_label"] == 0.0).sum())
    arousal_one_count = int((train_df["arousal_label"] == 1.0).sum())

    label_weight_mode = os.environ.get("SA_LABEL_WEIGHT_MODE", "mild_balanced")
    zero_label_weights, one_label_weights = compute_label_value_weights(
        weight_mode=label_weight_mode,
        valence_zero_count=valence_zero_count,
        valence_one_count=valence_one_count,
        arousal_zero_count=arousal_zero_count,
        arousal_one_count=arousal_one_count,
    )

    print(
        "Loss reweighting -> "
        f"mode: {other_weight_mode} | "
        f"(1,1): 1.0000 | "
        f"other quadrants: {other_weight:.4f}"
    )
    print(
        "Label weighting -> "
        f"mode: {label_weight_mode} | "
        f"valence zero: {zero_label_weights[0]:.4f} | "
        f"valence one: {one_label_weights[0]:.4f} | "
        f"arousal zero: {zero_label_weights[1]:.4f} | "
        f"arousal one: {one_label_weights[1]:.4f}"
    )
    print(
        "Train config -> "
        f"pooling: {pooling_method} | hidden_dim: {hidden_dim} | "
        f"layers: {lstm_num_layers} | bidirectional: {bidirectional} | "
        f"sequence_level: {sequence_level} | "
        f"prediction_mode: {prediction_mode} | "
        f"dropout: {dropout:.2f} | max_seq_len: {max_seq_len} | "
        f"batch_size: {batch_size} | epochs: {num_epochs} | "
        f"lr: {learning_rate:.5f} | weight_decay: {weight_decay:.5f} | "
        f"sampler: {sampler_mode} | joint_loss: {joint_loss_weight:.2f} | "
        f"binary_aux: {binary_aux_loss_weight:.2f} | "
        f"seed: {seed}"
    )

    joint_class_weights = compute_joint_class_weights(
        train_df["quadrant_label"].value_counts().sort_index()
    )
    print(
        "Joint class weights -> "
        f"00: {joint_class_weights[0]:.4f} | "
        f"01: {joint_class_weights[1]:.4f} | "
        f"10: {joint_class_weights[2]:.4f} | "
        f"11: {joint_class_weights[3]:.4f}"
    )

    train_dataset = SymbolicMusicDataset(
        df=train_df,
        split_dir=train_split_dir,
        max_seq_len=max_seq_len,
    )

    val_dataset = SymbolicMusicDataset(
        df=val_df,
        split_dir=val_split_dir,
        max_seq_len=max_seq_len,
    )

    train_sampler = None
    train_shuffle = True
    if sampler_mode != "none":
        quadrant_counts = train_df["quadrant_label"].value_counts().to_dict()
        sample_weights = train_df["quadrant_label"].map(
            lambda quadrant: 1.0 / float(quadrant_counts[int(quadrant)])
        )
        if sampler_mode == "quadrant_sqrt_inverse":
            sample_weights = sample_weights.pow(0.5)
        elif sampler_mode != "quadrant_inverse":
            raise ValueError(
                "Unsupported SA_SAMPLER_MODE. "
                "Use one of: none, quadrant_inverse, quadrant_sqrt_inverse."
            )

        train_sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights.tolist(), dtype=torch.double),
            num_samples=len(train_df),
            replacement=True,
            generator=generator,
        )
        train_shuffle = False

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        collate_fn=symbolic_music_collate_fn,
        num_workers=0,
        pin_memory=False,
        generator=generator,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=symbolic_music_collate_fn,
        num_workers=0,
        pin_memory=False,
        generator=generator,
    )

    model = SymbolicMusicLSTM(
        global_dim=global_dim,
        lstm_hidden_dim=hidden_dim,
        lstm_num_layers=lstm_num_layers,
        bidirectional=bidirectional,
        dropout=dropout,
        sequence_level=sequence_level,
        pooling_method=pooling_method,
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    if init_from_best and best_model_path.exists():
        state_dict = torch.load(best_model_path, map_location=device)
        missing_keys, unexpected_keys, skipped_keys = load_compatible_state_dict(
            model=model,
            state_dict=state_dict,
        )
        print(
            "Initialized from existing best checkpoint -> "
            f"missing: {len(missing_keys)} | unexpected: {len(unexpected_keys)} | "
            f"shape-skipped: {len(skipped_keys)}"
        )

    print("Datasets, models and optimizers initialized. Starting training...")

    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=num_epochs,
        threshold=0.5,
        other_weight=other_weight,
        zero_label_weights=zero_label_weights,
        one_label_weights=one_label_weights,
        joint_class_weights=joint_class_weights,
        joint_loss_weight=joint_loss_weight,
        binary_aux_loss_weight=binary_aux_loss_weight,
        prediction_mode=prediction_mode,
        early_stopping_patience=early_stopping_patience,
    )

    torch.save(model.state_dict(), best_model_path)
    save_run_config(
        path=run_config_path,
        config=model_config,
    )

    val_outputs = predict(
        model=model,
        dataloader=val_loader,
        device=device,
        prediction_mode=prediction_mode,
        threshold=0.5,
    )
    default_val_metrics = compute_metrics_from_probs(
        probs=val_outputs["probs"],
        labels=val_outputs["labels"],
        threshold=0.5,
    )
    best_threshold_result = find_best_thresholds_from_probs(
        probs=val_outputs["probs"],
        labels=val_outputs["labels"],
    )
    best_thresholds = best_threshold_result["thresholds"]
    best_threshold_metrics = best_threshold_result["metrics"]

    save_thresholds(
        threshold_path=threshold_path,
        thresholds=best_thresholds,
    )

    print("Training finished!")
    print(f"Best model saved to: {best_model_path}")
    print(f"Best model config saved to: {run_config_path}")
    print(f"Best thresholds saved to: {threshold_path}")
    print(
        "Validation metrics at threshold 0.50/0.50 -> "
        f"V-MacroF1: {default_val_metrics.valence_macro_f1:.4f} | "
        f"A-MacroF1: {default_val_metrics.arousal_macro_f1:.4f} | "
        f"R00: {default_val_metrics.recall_00:.4f}"
    )
    print(
        "Best validation thresholds -> "
        f"valence: {best_thresholds['valence']:.2f} | "
        f"arousal: {best_thresholds['arousal']:.2f}"
    )
    print(
        "Validation metrics with tuned thresholds -> "
        f"V-MacroF1: {best_threshold_metrics.valence_macro_f1:.4f} | "
        f"A-MacroF1: {best_threshold_metrics.arousal_macro_f1:.4f} | "
        f"R00: {best_threshold_metrics.recall_00:.4f}"
    )


if __name__ == "__main__":
    main()
