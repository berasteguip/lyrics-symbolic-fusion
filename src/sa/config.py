from __future__ import annotations

from pathlib import Path


SA_DIR = Path(__file__).resolve().parent
SRC_DIR = SA_DIR.parent
PROJECT_ROOT = SRC_DIR.parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
HOME_ROOT = WORKSPACE_ROOT.parent
WORKDATA_ROOT = (HOME_ROOT / "workdata").resolve()

ROOT = (WORKDATA_ROOT / "datasets" / "MVEmo").resolve()
INDEX_PATH = ROOT / "mvemo_dataset.jsonl"

AUDIO_DATA_ROOT = WORKDATA_ROOT / "data" / "audio"
AUDIO_WAV_DIR = AUDIO_DATA_ROOT / "wav"
AUDIO_SPECTROGRAM_DIR = AUDIO_DATA_ROOT / "spectrograms"
AUDIO_MANIFEST_DIR = AUDIO_DATA_ROOT / "manifests"
AUDIO_LOG_DIR = AUDIO_DATA_ROOT / "logs"
AUDIO_MANIFEST_PATH = AUDIO_MANIFEST_DIR / "dataset_status.jsonl"
AUDIO_LOG_PATH = AUDIO_LOG_DIR / "preprocess_audio.log"

TRAIN_CSV_PATH = WORKDATA_ROOT / "data" / "train" / "metadata_train_cleaned.csv"
TEST_CSV_PATH = WORKDATA_ROOT / "data" / "test" / "metadata_test_cleaned.csv"
TOKENIZED_DATA_ROOT = WORKDATA_ROOT / "data" / "tokenized"


def tokenized_split_dir(split_name: str) -> Path:
    """
    Build the absolute path to a tokenized dataset split directory.

    Args:
        - split_name (str): Name of the split, such as ``train``, ``val``, or ``test``.

    Returns:
        - Path: Absolute path to the requested tokenized split directory.
    """
    return TOKENIZED_DATA_ROOT / split_name


def audio_artifact_stem(sample_id: object, youtube_id: object) -> str:
    """
    Build the common filename stem used by audio artifacts.

    Args:
        - sample_id (object): Dataset sample identifier.
        - youtube_id (object): YouTube identifier associated with the sample.

    Returns:
        - str: Filename stem in the format ``sample_id__youtube_id``.
    """
    return f"{sample_id}__{youtube_id}"


def audio_wav_path(sample_id: object, youtube_id: object) -> Path:
    """
    Build the absolute path to a WAV artifact for a sample.

    Args:
        - sample_id (object): Dataset sample identifier.
        - youtube_id (object): YouTube identifier associated with the sample.

    Returns:
        - Path: Absolute path to the WAV file for the sample.
    """
    return AUDIO_WAV_DIR / f"{audio_artifact_stem(sample_id, youtube_id)}.wav"


def audio_spectrogram_path(sample_id: object, youtube_id: object) -> Path:
    """
    Build the absolute path to a spectrogram artifact for a sample.

    Args:
        - sample_id (object): Dataset sample identifier.
        - youtube_id (object): YouTube identifier associated with the sample.

    Returns:
        - Path: Absolute path to the spectrogram image for the sample.
    """
    return AUDIO_SPECTROGRAM_DIR / f"{audio_artifact_stem(sample_id, youtube_id)}.png"
