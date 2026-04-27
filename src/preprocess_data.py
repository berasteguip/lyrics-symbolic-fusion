from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from miditoolkit import MidiFile
from sklearn.model_selection import train_test_split

from src.sa.config import (
    INDEX_PATH,
    ROOT,
    WORKDATA_ROOT,
    audio_spectrogram_path,
    audio_wav_path,
)


OUTPUT_BASE_PATH = (WORKDATA_ROOT / "data").resolve()
TEST_SIZE = 0.2
RANDOM_STATE = 42
MIDI_ROOT = ROOT
MIDI_COLUMN = "music_symbolic_file_name"
MIN_NOTES = 10


EMOTION_TO_VA: dict[str, dict[str, int]] = {
    # positive, high arousal
    "excited": {"valence": 1, "arousal": 1},
    "astonished": {"valence": 1, "arousal": 1},
    "happy": {"valence": 1, "arousal": 1},
    "aroused": {"valence": 1, "arousal": 1},
    # positive, low arousal
    "serene": {"valence": 1, "arousal": 0},
    "calm": {"valence": 1, "arousal": 0},
    "pleased": {"valence": 1, "arousal": 1},
    "delighted": {"valence": 1, "arousal": 1},
    "relaxed": {"valence": 1, "arousal": 0},
    "content": {"valence": 1, "arousal": 0},
    "glad": {"valence": 1, "arousal": 1},
    "satisfied": {"valence": 1, "arousal": 0},
    "at ease": {"valence": 1, "arousal": 0},
    # negative, high arousal
    "annoyed": {"valence": 0, "arousal": 1},
    "afraid": {"valence": 0, "arousal": 1},
    "tense": {"valence": 0, "arousal": 1},
    "angry": {"valence": 0, "arousal": 1},
    "frustrated": {"valence": 0, "arousal": 1},
    "distressed": {"valence": 0, "arousal": 1},
    "alarmed": {"valence": 0, "arousal": 1},
    # negative, low arousal
    "depressed": {"valence": 0, "arousal": 0},
    "miserable": {"valence": 0, "arousal": 0},
    "bored": {"valence": 0, "arousal": 0},
    "sad": {"valence": 0, "arousal": 0},
    "gloomy": {"valence": 0, "arousal": 0},
    "sleepy": {"valence": 0, "arousal": 0},
    "tired": {"valence": 0, "arousal": 0},
    "droopy": {"valence": 0, "arousal": 0},
}


def load_samples(index_path: Path) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []

    with index_path.open("r", encoding="utf-8") as file:
        for line in file:
            samples.append(json.loads(line))

    return samples


def parse_genres(value: Any) -> list[str]:
    """Convert the genres field into a normalized list of strings."""
    if isinstance(value, list):
        return [str(item).strip() for item in value]

    if isinstance(value, str):
        stripped = value.strip()

        if not stripped:
            return []

        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, list):
                return [str(item).strip() for item in parsed]
        except (ValueError, SyntaxError):
            pass

        return [stripped]

    return []


def preprocess_metadata(df: pd.DataFrame) -> pd.DataFrame:
    processed_df = df.copy()

    processed_df = processed_df.replace(
        {
            "": np.nan,
            "Download from Youtube ID": np.nan,
            "[]": np.nan,
        }
    )

    text_cols = [
        "title",
        "artist",
        "genres",
        "language",
        "youtube_id",
        "lyrics_file_name",
        "video_file_name",
        "music_audio_file_name",
        "music_spectrogram_file_name",
        "music_symbolic_file_name",
        "static_emotion_category",
    ]

    for col in text_cols:
        if col in processed_df.columns:
            processed_df[col] = processed_df[col].astype("string").str.strip()

    if "static_emotion_intensity" in processed_df.columns:
        processed_df["static_emotion_intensity"] = pd.to_numeric(
            processed_df["static_emotion_intensity"],
            errors="coerce",
        )

    if "genres" in processed_df.columns:
        processed_df["genres"] = processed_df["genres"].apply(parse_genres)

    return processed_df


def filter_valid_samples(df: pd.DataFrame) -> pd.DataFrame:
    valid_mask = (
        df["music_symbolic_file_name"].notna()
        & df["static_emotion_category"].notna()
        & df["static_emotion_intensity"].notna()
    )
    return df.loc[valid_mask].copy()


def map_emotion_to_va(emotion: str | float | None) -> tuple[float, float]:
    if pd.isna(emotion):
        return np.nan, np.nan

    emotion_str = str(emotion).strip().lower()

    if emotion_str not in EMOTION_TO_VA:
        return np.nan, np.nan

    return (
        float(EMOTION_TO_VA[emotion_str]["valence"]),
        float(EMOTION_TO_VA[emotion_str]["arousal"]),
    )


def va_to_quadrant(valence: float, arousal: float) -> float:
    if pd.isna(valence) or pd.isna(arousal):
        return np.nan

    valence_int = int(valence)
    arousal_int = int(arousal)

    if valence_int == 0 and arousal_int == 0:
        return 0.0
    if valence_int == 0 and arousal_int == 1:
        return 1.0
    if valence_int == 1 and arousal_int == 0:
        return 2.0
    return 3.0


def add_va_labels(df: pd.DataFrame) -> pd.DataFrame:
    labeled_df = df.copy()

    labeled_df["static_emotion_category"] = (
        labeled_df["static_emotion_category"].astype("string").str.strip().str.lower()
    )

    va_values = labeled_df["static_emotion_category"].apply(map_emotion_to_va)

    labeled_df[["valence_label", "arousal_label"]] = pd.DataFrame(
        va_values.tolist(),
        index=labeled_df.index,
    )

    labeled_df["quadrant_label"] = labeled_df.apply(
        lambda row: va_to_quadrant(
            row["valence_label"],
            row["arousal_label"],
        ),
        axis=1,
    )

    labeled_df = labeled_df.dropna(
        subset=["valence_label", "arousal_label", "quadrant_label"]
    ).copy()

    labeled_df["valence_label"] = labeled_df["valence_label"].astype(float)
    labeled_df["arousal_label"] = labeled_df["arousal_label"].astype(float)
    labeled_df["quadrant_label"] = labeled_df["quadrant_label"].astype(int)

    return labeled_df


def add_metadata_features(df: pd.DataFrame) -> pd.DataFrame:
    featured_df = df.copy()

    featured_df["has_lyrics"] = featured_df["lyrics_file_name"].notna()
    featured_df["has_audio"] = featured_df["music_audio_file_name"].notna()
    if "music_spectrogram_file_name" in featured_df.columns:
        featured_df["has_spectrogram"] = (
            featured_df["music_spectrogram_file_name"].notna()
        )
    featured_df["has_symbolic"] = featured_df["music_symbolic_file_name"].notna()
    featured_df["n_genres"] = featured_df["genres"].apply(len)
    featured_df["has_genres"] = featured_df["n_genres"] > 0
    featured_df["language"] = featured_df["language"].fillna("unknown")

    return featured_df


def add_audio_artifact_paths(df: pd.DataFrame) -> pd.DataFrame:
    enriched_df = df.copy()

    wav_paths: list[str | float] = []
    spectrogram_paths: list[str | float] = []

    for sample_id, row in enriched_df.iterrows():
        youtube_id = row.get("youtube_id")
        if pd.isna(youtube_id):
            wav_paths.append(np.nan)
            spectrogram_paths.append(np.nan)
            continue

        wav_paths.append(str(audio_wav_path(sample_id, youtube_id)))
        spectrogram_paths.append(str(audio_spectrogram_path(sample_id, youtube_id)))

    enriched_df["music_audio_file_name"] = wav_paths
    enriched_df["music_spectrogram_file_name"] = spectrogram_paths
    return enriched_df
def build_symbolic_dataset(
    df: pd.DataFrame,
    midi_base_path: str | Path,
) -> list[dict[str, Any]]:
    # Keep this import local so the preprocessing script can be used
    # without importing SA tokenization dependencies unless needed.
    import src.sa.tokenizer_utils as tokenizer_utils

    dataset: list[dict[str, Any]] = []
    midi_base = Path(midi_base_path)

    for song_id, row in df.iterrows():
        midi_rel_path = row["music_symbolic_file_name"]
        midi_path = midi_base / str(midi_rel_path)

        try:
            global_info, local_tokens = tokenizer_utils.tokenize(str(midi_path))

            dataset.append(
                {
                    "id": song_id,
                    "global_info": global_info,
                    "local_tokens": local_tokens,
                    "valence_label": row["valence_label"],
                    "arousal_label": row["arousal_label"],
                    "quadrant_label": row["quadrant_label"],
                    "emotion_category": row["static_emotion_category"],
                    "intensity": row["static_emotion_intensity"],
                    "language": row["language"],
                    "genres": row["genres"],
                }
            )
        except Exception:
            continue

    return dataset


def split_dataset(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["quadrant_label"],
    )

    return train_df.copy(), test_df.copy()


def create_output_dirs(base_path: Path) -> tuple[Path, Path]:
    train_path = base_path / "train"
    test_path = base_path / "test"

    train_path.mkdir(parents=True, exist_ok=True)
    test_path.mkdir(parents=True, exist_ok=True)

    return train_path, test_path


def save_splits(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    base_path: Path,
) -> None:
    train_path, test_path = create_output_dirs(base_path)

    train_df.to_csv(train_path / "metadata_train.csv")
    test_df.to_csv(test_path / "metadata_test.csv")


def resolve_midi_path(midi_value: object, midi_base_path: Path) -> Path | None:
    if pd.isna(midi_value):
        return None

    raw_path = str(midi_value).strip()
    if not raw_path:
        return None

    midi_path = Path(raw_path)
    if midi_path.is_absolute():
        return midi_path

    return midi_base_path / midi_path


def count_non_drum_valid_notes(midi: MidiFile) -> int:
    count = 0

    for instrument in midi.instruments:
        if instrument.is_drum:
            continue

        for note in instrument.notes:
            if note.end <= note.start:
                continue
            count += 1

    return count


def is_valid_midi_file(midi_path: Path, min_notes: int = MIN_NOTES) -> bool:
    if not midi_path.exists() or not midi_path.is_file():
        return False

    try:
        midi = MidiFile(str(midi_path))
    except Exception:
        return False

    non_drum_notes = count_non_drum_valid_notes(midi)
    return non_drum_notes >= min_notes


def clean_csv_file(
    csv_path: Path,
    midi_base_path: Path,
    midi_column: str,
    min_notes: int = MIN_NOTES,
) -> Path:
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    if midi_column not in df.columns:
        raise ValueError(
            f"Column '{midi_column}' does not exist in {csv_path.name}. "
            f"Available columns: {list(df.columns)}"
        )

    resolved_paths = df[midi_column].apply(
        lambda value: resolve_midi_path(value, midi_base_path)
    )

    valid_mask = resolved_paths.apply(
        lambda path: path is not None and is_valid_midi_file(path, min_notes=min_notes)
    )

    cleaned_df = df.loc[valid_mask].copy()

    output_path = csv_path.with_name(f"{csv_path.stem}_cleaned{csv_path.suffix}")
    cleaned_df.to_csv(output_path, index=False)

    return output_path


def clean_saved_splits(
    base_path: Path,
    midi_base_path: Path = MIDI_ROOT,
    midi_column: str = MIDI_COLUMN,
    min_notes: int = MIN_NOTES,
) -> tuple[Path, Path]:
    train_csv_path = base_path / "train" / "metadata_train.csv"
    test_csv_path = base_path / "test" / "metadata_test.csv"

    train_cleaned_path = clean_csv_file(
        csv_path=train_csv_path,
        midi_base_path=midi_base_path,
        midi_column=midi_column,
        min_notes=min_notes,
    )
    test_cleaned_path = clean_csv_file(
        csv_path=test_csv_path,
        midi_base_path=midi_base_path,
        midi_column=midi_column,
        min_notes=min_notes,
    )

    return train_cleaned_path, test_cleaned_path


def main() -> None:
    samples = load_samples(INDEX_PATH)

    samples_df = pd.DataFrame(samples).set_index("id")
    samples_df = preprocess_metadata(samples_df)
    samples_df = add_audio_artifact_paths(samples_df)
    samples_df = filter_valid_samples(samples_df)
    samples_df = add_va_labels(samples_df)
    samples_df = add_metadata_features(samples_df)

    train_df, test_df = split_dataset(samples_df)

    save_splits(train_df, test_df, OUTPUT_BASE_PATH)
    clean_saved_splits(OUTPUT_BASE_PATH)


if __name__ == "__main__":
    main()
