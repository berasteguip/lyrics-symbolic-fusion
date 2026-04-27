from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from PIL import Image

from src.preprocess_data import map_emotion_to_va, va_to_quadrant
from src.sa.config import INDEX_PATH, WORKDATA_ROOT


DEFAULT_SPECTROGRAM_DIR = (WORKDATA_ROOT / "data" / "audio" / "spectrograms").resolve()
DEFAULT_OUTPUT_DIR = (WORKDATA_ROOT / "data" / "image").resolve()
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
DEFAULT_MAX_WIDTH = 15000


def load_mvemo_index(index_path: str | Path = INDEX_PATH) -> dict[str, dict[str, Any]]:
    """Load MVEmo JSONL metadata keyed by YouTube ID.

    Args:
        index_path: Path to the MVEmo JSONL index file.

    Returns:
        A mapping from YouTube IDs to their metadata records.
    """
    samples_by_youtube_id: dict[str, dict[str, Any]] = {}
    resolved_index_path = Path(index_path).resolve()
    malformed_lines = 0

    with resolved_index_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                sample = json.loads(stripped)
            except json.JSONDecodeError as exc:
                malformed_lines += 1
                print(
                    "[WARN] Skipping malformed JSONL record at "
                    f"{resolved_index_path}:{line_number} ({exc})"
                )
                continue

            youtube_id = str(sample.get("youtube_id", "")).strip()
            if not youtube_id:
                continue

            samples_by_youtube_id[youtube_id] = sample

    if malformed_lines:
        print(
            "[WARN] Total malformed MVEmo JSONL records skipped: "
            f"{malformed_lines}"
        )

    return samples_by_youtube_id


def parse_spectrogram_name(file_path: str | Path) -> tuple[str, str]:
    """Parse a spectrogram filename into sample and YouTube identifiers.

    Args:
        file_path: Path to a spectrogram file named ``<id>__<youtube_id>.png``.

    Returns:
        The filename sample ID and YouTube ID.

    Raises:
        ValueError: If the filename does not contain both identifiers.
    """
    stem = Path(file_path).stem
    if "__" not in stem:
        raise ValueError(
            "Expected spectrogram filename in '<id>__<youtube_id>.png' format, "
            f"got '{Path(file_path).name}'."
        )

    sample_id, youtube_id = stem.split("__", 1)
    sample_id = sample_id.strip()
    youtube_id = youtube_id.strip()

    if not sample_id or not youtube_id:
        raise ValueError(
            "Invalid spectrogram filename; both sample id and youtube id must be "
            f"present in '{Path(file_path).name}'."
        )

    return sample_id, youtube_id


# def is_readable_spectrogram(image_path: str | Path) -> bool:
#     try:
#         with warnings.catch_warnings():
#             warnings.simplefilter("error", Image.DecompressionBombWarning)
#             with Image.open(Path(image_path)) as img:
#                 img.load()
#     except (
#         OSError,
#         ValueError,
#         Image.DecompressionBombError,
#         Image.DecompressionBombWarning,
#     ) as exc:
#         print(f"[WARN] Skipping unreadable spectrogram {image_path}: {exc}")
#         return False

#     return True


def build_image_metadata(
    spectrogram_dir: str | Path = DEFAULT_SPECTROGRAM_DIR,
    index_path: str | Path = INDEX_PATH,
) -> pd.DataFrame:
    """Build image-level metadata by matching spectrograms to MVEmo records.

    Args:
        spectrogram_dir: Directory containing spectrogram PNG files.
        index_path: Path to the MVEmo JSONL index file.

    Returns:
        A dataframe with spectrogram paths, source metadata, and emotion labels.

    Raises:
        FileNotFoundError: If ``spectrogram_dir`` does not exist.
        ValueError: If no valid spectrograms can be matched to MVEmo metadata.
    """
    spectrogram_dir = Path(spectrogram_dir).resolve()
    samples_by_youtube_id = load_mvemo_index(index_path=index_path)

    if not spectrogram_dir.exists():
        raise FileNotFoundError(f"Spectrogram directory not found: {spectrogram_dir}")

    rows: list[dict[str, Any]] = []
    missing_metadata = 0
    unmapped_emotions = 0
    unreadable_images = 0

    for image_path in sorted(spectrogram_dir.glob("*.png")):
        try:
            filename_sample_id, youtube_id = parse_spectrogram_name(image_path)
        except ValueError:
            continue

        # if not is_readable_spectrogram(image_path):
        #     unreadable_images += 1
        #     continue

        sample = samples_by_youtube_id.get(youtube_id)
        if sample is None:
            missing_metadata += 1
            continue

        emotion = sample.get("static_emotion_category")
        valence, arousal = map_emotion_to_va(emotion)
        quadrant = va_to_quadrant(valence, arousal)

        if pd.isna(valence) or pd.isna(arousal) or pd.isna(quadrant):
            unmapped_emotions += 1
            continue

        dataset_id = sample.get("id")
        try:
            filename_sample_id_int = int(filename_sample_id)
        except ValueError:
            filename_sample_id_int = filename_sample_id

        rows.append(
            {
                "dataset_id": dataset_id,
                "filename_sample_id": filename_sample_id_int,
                "youtube_id": youtube_id,
                "image_path": str(image_path.resolve()),
                "title": sample.get("title"),
                "artist": sample.get("artist"),
                "genres": sample.get("genres"),
                "language": sample.get("language"),
                "static_emotion_category": emotion,
                "static_emotion_intensity": sample.get("static_emotion_intensity"),
                "valence_label": float(valence),
                "arousal_label": float(arousal),
                "quadrant_label": int(quadrant),
            }
        )

    if not rows:
        raise ValueError(
            "No valid spectrogram samples were matched against the MVEmo index."
        )

    metadata_df = pd.DataFrame(rows).sort_values(
        by=["quadrant_label", "dataset_id", "youtube_id"]
    )
    metadata_df = metadata_df.reset_index(drop=True)

    if missing_metadata:
        print(
            "[WARN] Spectrograms without matching youtube_id in MVEmo index: "
            f"{missing_metadata}"
        )
    if unmapped_emotions:
        print(
            "[WARN] Spectrograms skipped because static_emotion_category could not "
            f"be mapped to valence/arousal: {unmapped_emotions}"
        )
    if unreadable_images:
        print(
            "[WARN] Unreadable spectrogram images skipped: "
            f"{unreadable_images}"
        )

    return metadata_df


def split_image_metadata(
    metadata_df: pd.DataFrame,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split image metadata into train and test dataframes.

    Uses stratification by quadrant label when the class distribution can support
    it; otherwise falls back to an unstratified split.

    Args:
        metadata_df: Metadata dataframe containing a ``quadrant_label`` column.
        test_size: Fraction of samples to reserve for testing.
        random_state: Random seed used by scikit-learn's splitter.

    Returns:
        Train and test metadata dataframes with reset indexes.

    Raises:
        ValueError: If fewer than two samples are available.
    """
    if len(metadata_df) < 2:
        raise ValueError("At least 2 samples are required to create train/test splits.")

    quadrant_counts = metadata_df["quadrant_label"].value_counts()
    n_classes = metadata_df["quadrant_label"].nunique()
    min_test_samples = int(np.ceil(len(metadata_df) * test_size))
    min_train_samples = len(metadata_df) - min_test_samples

    can_stratify = (
        n_classes > 1
        and not quadrant_counts.empty
        and quadrant_counts.min() >= 2
        and min_test_samples >= n_classes
        and min_train_samples >= n_classes
    )

    train_df, test_df = train_test_split(
        metadata_df,
        test_size=test_size,
        random_state=random_state,
        stratify=metadata_df["quadrant_label"] if can_stratify else None,
    )

    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def save_image_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> tuple[Path, Path]:
    """Persist train and test metadata CSV files.

    Args:
        train_df: Training metadata to save.
        test_df: Test metadata to save.
        output_dir: Root directory where ``train`` and ``test`` folders are created.

    Returns:
        Paths to the saved train and test CSV files.
    """
    output_dir = Path(output_dir).resolve()
    train_dir = output_dir / "train"
    test_dir = output_dir / "test"

    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    train_path = train_dir / "metadata_train.csv"
    test_path = test_dir / "metadata_test.csv"

    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    return train_path, test_path


def load_spectrogram_tensor(
    image_path: str | Path,
    max_width: int = DEFAULT_MAX_WIDTH,
) -> torch.Tensor:
    """Load a grayscale spectrogram image as a normalized tensor.

    The returned tensor has shape ``(1, height, max_width)``. Wider images are
    clipped on the right, and narrower images are padded with zeros on the right.

    Args:
        image_path: Path to a grayscale spectrogram image.
        max_width: Target output width.

    Returns:
        A contiguous float tensor with values scaled to ``[0, 1]`` when needed.

    Raises:
        ValueError: If ``max_width`` is not positive or the image is not grayscale.
    """
    if max_width <= 0:
        raise ValueError(f"max_width must be > 0, got {max_width}.")

    with Image.open(Path(image_path)) as img:
        image_array = np.asarray(img, dtype=np.float32)

    if image_array.ndim != 2:
        raise ValueError(
            f"Expected grayscale spectrogram image at {image_path}, "
            f"got shape {tuple(image_array.shape)}."
        )

    image_tensor = torch.from_numpy(image_array).to(dtype=torch.float32)
    if image_tensor.max() > 1.0:
        image_tensor = image_tensor / 255.0

    image_tensor = image_tensor.unsqueeze(0)
    current_width = int(image_tensor.size(-1))

    if current_width > max_width:
        image_tensor = image_tensor[:, :, :max_width]
    elif current_width < max_width:
        image_tensor = F.pad(
            image_tensor,
            pad=(0, max_width - current_width),
            mode="constant",
            value=0.0,
        )

    return image_tensor.contiguous()


class SpectrogramEmotionDataset(Dataset):
    """PyTorch dataset for lazy-loading spectrogram emotion samples."""

    def __init__(
        self,
        metadata_df: pd.DataFrame,
        max_width: int = DEFAULT_MAX_WIDTH,
    ) -> None:
        """Initialize a spectrogram dataset from image metadata.

        Args:
            metadata_df: Dataframe containing image paths, VA labels, quadrant
                labels, and YouTube IDs.
            max_width: Target width used when loading spectrogram tensors.
        """
        self.max_width = max_width
        self.image_paths = metadata_df["image_path"].tolist()
        self.labels = metadata_df[["valence_label", "arousal_label"]].values.astype(np.float32)
        self.quadrants = metadata_df["quadrant_label"].values.astype(np.int64)
        self.youtube_ids = metadata_df["youtube_id"].tolist()

        print(f"Initialized lazy-loading dataset with {len(self.image_paths)} samples.")

    def __len__(self) -> int:
        """Return the number of spectrogram samples in the dataset."""
        return len(self.image_paths)

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return one spectrogram sample and its labels.

        Args:
            index: Position of the sample to load.

        Returns:
            A dictionary containing the image tensor, valence/arousal labels,
            quadrant label, and YouTube ID.
        """
        image_path = self.image_paths[index]
        
        img_tensor = load_spectrogram_tensor(image_path, max_width=self.max_width)
        label_tensor = torch.tensor(self.labels[index])
        quadrant = torch.tensor(self.quadrants[index])
        
        return {
            "image": img_tensor,
            "labels": label_tensor,
            "quadrant_label": quadrant,
            "youtube_id": self.youtube_ids[index],
        }


def build_image_dataloaders(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    batch_size: int = 32,
    max_width: int = DEFAULT_MAX_WIDTH,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> tuple[SpectrogramEmotionDataset, SpectrogramEmotionDataset, DataLoader, DataLoader]:
    """Create spectrogram datasets and dataloaders for train and test metadata.

    Args:
        train_df: Training metadata dataframe.
        test_df: Test metadata dataframe.
        batch_size: Number of samples per dataloader batch.
        max_width: Target width used when loading spectrogram tensors.
        num_workers: Number of PyTorch dataloader worker processes.
        pin_memory: Whether dataloaders should pin memory for faster GPU transfer.

    Returns:
        Train dataset, test dataset, train dataloader, and test dataloader.
    """
    train_dataset = SpectrogramEmotionDataset(train_df, max_width=max_width)
    test_dataset = SpectrogramEmotionDataset(test_df, max_width=max_width)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True
    )

    return train_dataset, test_dataset, train_loader, test_loader


def prepare_image_data(
    spectrogram_dir: str | Path = DEFAULT_SPECTROGRAM_DIR,
    index_path: str | Path = INDEX_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    batch_size: int = 32,
    max_width: int = DEFAULT_MAX_WIDTH,
    num_workers: int = 0,
    pin_memory: bool = False,
    persist_splits: bool = True,
) -> dict[str, Any]:
    """Build metadata, splits, datasets, and dataloaders for image training.

    Args:
        spectrogram_dir: Directory containing spectrogram PNG files.
        index_path: Path to the MVEmo JSONL index file.
        output_dir: Directory where metadata splits are saved when enabled.
        test_size: Fraction of samples reserved for testing.
        random_state: Random seed for splitting metadata.
        batch_size: Number of samples per dataloader batch.
        max_width: Target width used when loading spectrogram tensors.
        num_workers: Number of PyTorch dataloader worker processes.
        pin_memory: Whether dataloaders should pin memory for faster GPU transfer.
        persist_splits: Whether to save train/test metadata CSV files.

    Returns:
        A dictionary containing metadata, datasets, dataloaders, and saved paths.
    """
    metadata_df = build_image_metadata(
        spectrogram_dir=spectrogram_dir,
        index_path=index_path,
    )
    train_df, test_df = split_image_metadata(
        metadata_df=metadata_df,
        test_size=test_size,
        random_state=random_state,
    )

    saved_paths: tuple[Path, Path] | None = None
    if persist_splits:
        saved_paths = save_image_splits(
            train_df=train_df,
            test_df=test_df,
            output_dir=output_dir,
        )

    train_dataset, test_dataset, train_loader, test_loader = build_image_dataloaders(
        train_df=train_df,
        test_df=test_df,
        batch_size=batch_size,
        max_width=max_width,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return {
        "metadata": metadata_df,
        "train_metadata": train_df,
        "test_metadata": test_df,
        "train_dataset": train_dataset,
        "test_dataset": test_dataset,
        "train_loader": train_loader,
        "test_loader": test_loader,
        "saved_paths": saved_paths,
    }


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for image dataset preparation."""
    parser = argparse.ArgumentParser(
        description="Build image metadata, datasets, and dataloaders for MVEmo spectrograms."
    )
    parser.add_argument(
        "--spectrogram-dir",
        type=Path,
        default=DEFAULT_SPECTROGRAM_DIR,
        help="Directory with spectrogram PNG files named '<id>__<youtube_id>.png'.",
    )
    parser.add_argument(
        "--index-path",
        type=Path,
        default=INDEX_PATH,
        help="Path to mvemo_dataset.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where train/test CSV metadata will be stored.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=DEFAULT_TEST_SIZE,
        help="Fraction of samples reserved for test split.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=DEFAULT_RANDOM_STATE,
        help="Random seed for train/test split.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Batch size used when creating dataloaders.",
    )
    parser.add_argument(
        "--max-width",
        type=int,
        default=DEFAULT_MAX_WIDTH,
        help="Target spectrogram width. Wider images are clipped and narrower images are right-padded.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of PyTorch dataloader workers.",
    )
    parser.add_argument(
        "--skip-save-splits",
        action="store_true",
        help="Do not persist CSV metadata splits to disk.",
    )
    return parser.parse_args()


def main() -> None:
    """Run image dataset preparation from the command line."""
    args = _parse_args()
    artifacts = prepare_image_data(
        spectrogram_dir=args.spectrogram_dir,
        index_path=args.index_path,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        batch_size=args.batch_size,
        max_width=args.max_width,
        num_workers=args.num_workers,
        persist_splits=not args.skip_save_splits,
    )

    metadata_df = artifacts["metadata"]
    train_df = artifacts["train_metadata"]
    test_df = artifacts["test_metadata"]
    train_loader = artifacts["train_loader"]
    saved_paths = artifacts["saved_paths"]

    print(f"Total image samples: {len(metadata_df)}")
    print(f"Train samples: {len(train_df)}")
    print(f"Test samples: {len(test_df)}")
    print(f"Using max_width: {args.max_width}")
    print("Quadrant distribution:")
    print(metadata_df["quadrant_label"].value_counts().sort_index())

    first_batch = next(iter(train_loader))
    print(f"Train batch image tensor shape: {tuple(first_batch['image'].shape)}")
    print(f"Train batch label tensor shape: {tuple(first_batch['labels'].shape)}")

    if saved_paths is not None:
        train_path, test_path = saved_paths
        print(f"Saved train metadata to: {train_path}")
        print(f"Saved test metadata to: {test_path}")


if __name__ == "__main__":
    main()
