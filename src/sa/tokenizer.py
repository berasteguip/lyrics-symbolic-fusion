from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (
    TEST_CSV_PATH,
    TOKENIZED_DATA_ROOT,
    TRAIN_CSV_PATH,
    tokenized_split_dir,
)
from .tokenizer_utils import tokenize_dataset


def main() -> None:
    """
    Create train, validation, and test tokenized splits for the SA pipeline.

    Args:
        - None.

    Returns:
        - None.
    """
    train_csv = TRAIN_CSV_PATH
    test_csv = TEST_CSV_PATH

    output_root = TOKENIZED_DATA_ROOT

    train_output = tokenized_split_dir("train")
    val_output = tokenized_split_dir("val")
    test_output = tokenized_split_dir("test")

    train_output.mkdir(parents=True, exist_ok=True)
    val_output.mkdir(parents=True, exist_ok=True)
    test_output.mkdir(parents=True, exist_ok=True)

    print("Loading CSV files...")
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    print(f"Full train size: {len(train_df)}")
    print(f"Test size: {len(test_df)}")

    stratify_col = None
    for candidate in ("label", "emotion", "target"):
        if candidate in train_df.columns:
            stratify_col = train_df[candidate]
            print(f"Using stratified split with column: {candidate}")
            break

    train_split_df, val_split_df = train_test_split(
        train_df,
        test_size=0.1,
        random_state=42,
        stratify=stratify_col,
    )

    print(f"Train split size: {len(train_split_df)}")
    print(f"Validation split size: {len(val_split_df)}")

    train_json = train_output / "songs.json"
    val_json = val_output / "songs.json"
    test_json = test_output / "songs.json"

    train_split_df.to_json(train_json, orient="records", force_ascii=False, indent=2)
    val_split_df.to_json(val_json, orient="records", force_ascii=False, indent=2)
    test_df.to_json(test_json, orient="records", force_ascii=False, indent=2)

    print("Tokenizing TRAIN split...")
    tokenize_dataset(
        data_path=str(train_output),
        json_path=str(train_json),
    )

    print("Tokenizing VAL split...")
    tokenize_dataset(
        data_path=str(val_output),
        json_path=str(val_json),
    )

    print("Tokenizing TEST split...")
    tokenize_dataset(
        data_path=str(test_output),
        json_path=str(test_json),
    )

    print("Tokenization finished.")
    print(f"Output root: {output_root}")


if __name__ == "__main__":
    main()
