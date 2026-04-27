from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset


GLOBAL_INFO_COLUMNS = [
    "low_tempo",
    "mid_tempo",
    "is_4_4",
    "is_3_4",
    "n_instruments_1",
    "n_instruments_2_4",
    "n_instruments_5_plus",
    "n_notes_low",
    "n_notes_mid",
    "n_notes_high",
    "has_drums",
    "tonality_C",
    "tonality_Csharp",
    "tonality_D",
    "tonality_Dsharp",
    "tonality_E",
    "tonality_F",
    "tonality_Fsharp",
    "tonality_G",
    "tonality_Gsharp",
    "tonality_A",
    "tonality_Asharp",
    "tonality_B",
    "mode_major",
    "mode_minor",
    "mode_other",
]

LABEL_COLUMNS = [
    "valence_label",
    "arousal_label",
    "quadrant_label",
]


def _derive_song_id(midi_rel_path: object) -> str:
    """
    Derive a song identifier from a relative MIDI path.

    Args:
        - midi_rel_path (object): Relative MIDI path stored in the dataset metadata.

    Returns:
        - str: Filename stem used as the song identifier.
    """
    if pd.isna(midi_rel_path):
        raise ValueError(
            "Found empty 'music_symbolic_file_name' while deriving song_id."
        )
    return Path(str(midi_rel_path)).stem


def load_tokenized_split(split_dir: str | Path) -> pd.DataFrame:
    """
    Load one tokenized dataset split and attach its labels.

    Args:
        - split_dir (str | Path): Path to the split directory containing
          ``metadata.parquet``, ``songs.json``, and ``tokens/``.

    Returns:
        - pd.DataFrame: Merged dataframe with token metadata and target labels.
    """
    split_path = Path(split_dir).resolve()
    metadata_path = split_path / "metadata.parquet"
    songs_path = split_path / "songs.json"
    tokens_dir = split_path / "tokens"

    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata.parquet not found at: {metadata_path}")
    if not songs_path.exists():
        raise FileNotFoundError(f"songs.json not found at: {songs_path}")
    if not tokens_dir.exists():
        raise FileNotFoundError(f"tokens directory not found at: {tokens_dir}")

    metadata_df = pd.read_parquet(metadata_path).copy()
    with open(songs_path, "r", encoding="utf-8") as f:
        songs = json.load(f)

    required_metadata_columns = {"song_id", "n_tokens", *GLOBAL_INFO_COLUMNS}
    missing_metadata_columns = required_metadata_columns.difference(metadata_df.columns)
    if missing_metadata_columns:
        raise ValueError(
            "metadata.parquet is missing required columns: "
            f"{sorted(missing_metadata_columns)}"
        )

    labels_rows: list[dict[str, object]] = []
    for song in songs:
        missing_song_columns = [
            column
            for column in ("music_symbolic_file_name", *LABEL_COLUMNS)
            if column not in song
        ]
        if missing_song_columns:
            raise ValueError(
                "songs.json is missing required fields in at least one record: "
                f"{sorted(missing_song_columns)}"
            )

        labels_rows.append(
            {
                "song_id": _derive_song_id(song["music_symbolic_file_name"]),
                "valence_label": song["valence_label"],
                "arousal_label": song["arousal_label"],
                "quadrant_label": song["quadrant_label"],
            }
        )

    metadata_df["song_id"] = metadata_df["song_id"].astype(str)
    if metadata_df["song_id"].duplicated().any():
        duplicated_song_ids = metadata_df.loc[
            metadata_df["song_id"].duplicated(), "song_id"
        ].tolist()
        raise ValueError(
            "metadata.parquet contains duplicated song_id values: "
            f"{duplicated_song_ids[:5]}"
        )

    labels_df = pd.DataFrame(labels_rows)
    if labels_df["song_id"].duplicated().any():
        duplicated_song_ids = labels_df.loc[
            labels_df["song_id"].duplicated(), "song_id"
        ].tolist()
        raise ValueError(
            "songs.json contains duplicated song_id values: "
            f"{duplicated_song_ids[:5]}"
        )

    merged_df = metadata_df.merge(
        labels_df,
        on="song_id",
        how="left",
        validate="one_to_one",
    )

    if merged_df[LABEL_COLUMNS].isna().any().any():
        missing_labels_df = merged_df.loc[merged_df[LABEL_COLUMNS].isna().any(axis=1)]
        raise ValueError(
            "Missing labels after merging metadata.parquet with songs.json for song_id: "
            f"{missing_labels_df['song_id'].tolist()[:5]}"
        )

    invalid_token_count_df = merged_df.loc[
        merged_df["n_tokens"] <= 0,
        ["song_id", "n_tokens"],
    ]
    if not invalid_token_count_df.empty:
        raise ValueError(
            "Found samples with non-positive n_tokens in metadata.parquet: "
            f"{invalid_token_count_df.to_dict(orient='records')[:5]}"
        )

    token_paths = merged_df["song_id"].map(lambda song_id: tokens_dir / f"{song_id}.pt")
    missing_token_paths = [str(path) for path in token_paths if not path.exists()]
    if missing_token_paths:
        raise FileNotFoundError(
            "Missing token files under split directory: "
            f"{missing_token_paths[:5]}"
        )

    for column in ("valence_label", "arousal_label"):
        merged_df[column] = merged_df[column].astype(float)
    merged_df["quadrant_label"] = merged_df["quadrant_label"].astype(int)

    return merged_df.reset_index(drop=True)


class SymbolicMusicDataset(Dataset):
    """
    PyTorch dataset for symbolic sentiment-analysis samples.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        split_dir: str | Path,
        max_seq_len: int | None = None,
    ) -> None:
        """
        Initialize the symbolic SA dataset wrapper.

        Args:
            - df (pd.DataFrame): Split dataframe with token metadata and labels.
            - split_dir (str | Path): Path to the split directory containing ``tokens/``.
            - max_seq_len (int | None): Optional maximum token length after truncation.

        Returns:
            - None.
        """
        self.df = df.reset_index(drop=True).copy()
        self.split_dir = Path(split_dir).resolve()
        self.tokens_dir = self.split_dir / "tokens"
        self.max_seq_len = max_seq_len

    def __len__(self) -> int:
        """
        Return the number of samples in the dataset.

        Args:
            - None.

        Returns:
            - int: Number of samples.
        """
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        """
        Load one tokenized SA sample and its labels.

        Args:
            - idx (int): Index of the sample to retrieve.

        Returns:
            - dict[str, torch.Tensor] containing:
                - ``local_tokens``: Token tensor with shape ``(seq_len, 6)``.
                - ``global_info``: Global feature tensor.
                - ``labels``: Binary valence-arousal labels.
        """
        row = self.df.iloc[idx]
        song_id = str(row["song_id"])
        token_path = self.tokens_dir / f"{song_id}.pt"

        if not token_path.exists():
            raise FileNotFoundError(
                f"Token file not found for song_id={song_id}: {token_path}"
            )

        token_payload = torch.load(token_path, map_location="cpu")
        if not isinstance(token_payload, dict):
            raise TypeError(
                "Expected token payload dict for "
                f"song_id={song_id}, got {type(token_payload)}"
            )

        if "input_ids" not in token_payload or "length" not in token_payload:
            raise KeyError(
                "Token payload must contain 'input_ids' and 'length' keys for "
                f"song_id={song_id}."
            )

        local_tokens = token_payload["input_ids"]
        if not isinstance(local_tokens, torch.Tensor):
            raise TypeError(
                "Expected 'input_ids' tensor for "
                f"song_id={song_id}, got {type(local_tokens)}"
            )

        if local_tokens.ndim != 2 or local_tokens.size(1) != 6:
            raise ValueError(
                "Expected token tensor with shape (seq_len, 6) for "
                f"song_id={song_id}, got {tuple(local_tokens.shape)}"
            )

        stored_length = int(token_payload["length"])
        if stored_length <= 0:
            raise ValueError(f"Stored token length must be > 0 for song_id={song_id}.")
        if stored_length != local_tokens.size(0):
            raise ValueError(
                "Token length mismatch for "
                f"song_id={song_id}: payload length={stored_length}, "
                f"tensor rows={local_tokens.size(0)}"
            )

        effective_length = stored_length
        if self.max_seq_len is not None:
            effective_length = min(effective_length, self.max_seq_len)

        if effective_length <= 0:
            raise ValueError(
                f"Empty token sequence after truncation for song_id={song_id}."
            )

        if row[GLOBAL_INFO_COLUMNS].isna().any():
            raise ValueError(f"Missing global_info values for song_id={song_id}.")

        local_tokens_tensor = local_tokens[:effective_length].to(dtype=torch.long) + 1
        global_info_tensor = torch.tensor(
            row[GLOBAL_INFO_COLUMNS].tolist(),
            dtype=torch.float32,
        )
        labels_tensor = torch.tensor(
            [row["valence_label"], row["arousal_label"]],
            dtype=torch.float32,
        )

        return {
            "local_tokens": local_tokens_tensor,
            "global_info": global_info_tensor,
            "labels": labels_tensor,
        }


def symbolic_music_collate_fn(
    batch: list[dict[str, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    """
    Pad and stack a batch of symbolic SA samples.

    Args:
        - batch (list[dict[str, torch.Tensor]]): List of dataset samples.

    Returns:
        - dict[str, torch.Tensor] containing:
            - ``local_tokens``: Padded token tensor of shape ``(batch, max_seq_len, 6)``.
            - ``global_info``: Stacked global features.
            - ``labels``: Stacked binary labels.
            - ``lengths``: Original sequence lengths before padding.
    """
    if not batch:
        raise ValueError("Empty batch received in collate_fn.")

    local_tokens_list = [item["local_tokens"] for item in batch]
    global_info_list = [item["global_info"] for item in batch]
    labels_list = [item["labels"] for item in batch]

    lengths = torch.tensor(
        [tokens.size(0) for tokens in local_tokens_list],
        dtype=torch.long,
    )

    max_seq_len = max(lengths).item()
    feature_dim = local_tokens_list[0].size(1)

    padded_local_tokens = torch.zeros(
        (len(batch), max_seq_len, feature_dim),
        dtype=torch.long,
    )

    for i, tokens in enumerate(local_tokens_list):
        seq_len = tokens.size(0)
        padded_local_tokens[i, :seq_len] = tokens

    global_info_tensor = torch.stack(global_info_list)
    labels_tensor = torch.stack(labels_list)

    return {
        "local_tokens": padded_local_tokens,
        "global_info": global_info_tensor,
        "labels": labels_tensor,
        "lengths": lengths,
    }
