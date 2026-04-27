import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

try:
    from .models_multifeature import MultiInputBiLSTMCRF
    from .multifeature_utils import (
        MultiFeatureNERCollator,
        MultiFeatureNERDataset,
        PAD_CHAR,
        PAD_POS,
        annotate_songs_with_pos,
        build_pretrained_char_embedding_matrix,
        chunk_feature_songs,
        compute_metrics,
        decode_predictions,
        ensure_dir,
        get_logger,
        invert_vocab,
        load_json,
        load_pretrained_word_resources,
        load_song_jsons,
        move_batch_to_device,
        save_json,
        subset_songs_by_ids,
    )
    from .utils import PAD_LABEL, load_checkpoint
except ImportError:
    from models_multifeature import MultiInputBiLSTMCRF
    from multifeature_utils import (
        MultiFeatureNERCollator,
        MultiFeatureNERDataset,
        PAD_CHAR,
        PAD_POS,
        annotate_songs_with_pos,
        build_pretrained_char_embedding_matrix,
        chunk_feature_songs,
        compute_metrics,
        decode_predictions,
        ensure_dir,
        get_logger,
        invert_vocab,
        load_json,
        load_pretrained_word_resources,
        load_song_jsons,
        move_batch_to_device,
        save_json,
        subset_songs_by_ids,
    )
    from utils import PAD_LABEL, load_checkpoint

try:
    from .utils import ner_project_path, resolve_runtime_path
except ImportError:
    from utils import ner_project_path, resolve_runtime_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluación NER multi-input con embeddings preentrenados, char-CNN, POS y CRF")
    parser.add_argument("--data_dir", type=str, default=str(ner_project_path("lyrics_bio")))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split_file", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save_predictions_dir", type=str, default="")
    parser.add_argument("--pos_cache_file", type=str, default="")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:6" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


@torch.no_grad()
def evaluate_model(model, dataloader, device, idx2label, pad_label_id):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    all_pred_seqs = []
    all_gold_seqs = []
    all_prediction_rows: List[Dict[str, Any]] = []

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        loss, emissions = model.compute_loss(
            batch["word_ids"],
            batch["char_ids"],
            batch["pos_ids"],
            batch["lengths"],
            batch["label_ids"],
        )
        total_loss += float(loss.item())
        total_batches += 1

        pred_ids = model.decode(
            batch["word_ids"],
            batch["char_ids"],
            batch["pos_ids"],
            batch["lengths"],
            emissions=emissions,
        )
        pred_seqs, gold_seqs = decode_predictions(
            pred_ids=pred_ids,
            gold_ids=batch["label_ids"],
            lengths=batch["lengths"],
            idx2label=idx2label,
            pad_label_id=pad_label_id,
        )
        all_pred_seqs.extend(pred_seqs)
        all_gold_seqs.extend(gold_seqs)

        for file_id, chunk_id, title, artist, tokens, pos_tags, gold, pred in zip(
            batch["file_ids"],
            batch["chunk_ids"],
            batch["titles"],
            batch["artists"],
            batch["tokens"],
            batch["pos_tags"],
            gold_seqs,
            pred_seqs,
        ):
            all_prediction_rows.append(
                {
                    "file_id": file_id,
                    "chunk_id": int(chunk_id),
                    "title": title,
                    "artist": artist,
                    "tokens": tokens,
                    "pos_tags": pos_tags,
                    "gold_labels": gold,
                    "pred_labels": pred,
                }
            )

    metrics = compute_metrics(all_pred_seqs, all_gold_seqs)
    metrics["loss"] = total_loss / max(total_batches, 1)
    return metrics, all_prediction_rows


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    checkpoint_path = resolve_runtime_path(args.checkpoint)
    data_dir = resolve_runtime_path(args.data_dir)
    split_file = resolve_runtime_path(args.split_file)
    output_dir = ensure_dir(checkpoint_path.resolve().parent.parent / "evaluation")
    logger = get_logger(output_dir / f"evaluate_{args.split}.log", name="ner_multifeature_eval")

    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    label2idx = checkpoint["label2idx"]
    char2idx = checkpoint["char2idx"]
    pos2idx = checkpoint["pos2idx"]
    idx2label = checkpoint.get("idx2label") or invert_vocab(label2idx)
    pad_label_id = label2idx[PAD_LABEL]
    pad_char_id = char2idx[PAD_CHAR]
    pad_pos_id = pos2idx[PAD_POS]

    pos_cache_value = args.pos_cache_file or config["pos_cache_file"]
    pos_cache_file = resolve_runtime_path(pos_cache_value)
    songs = load_song_jsons(data_dir)
    songs = annotate_songs_with_pos(
        songs=songs,
        pos_model_name=config["pos_model_name"],
        cache_path=pos_cache_file,
        device=device,
        logger=logger,
    )
    split = load_json(split_file)
    selected_songs = subset_songs_by_ids(songs, split[args.split])
    selected_chunks = chunk_feature_songs(selected_songs, max_seq_len=config["max_seq_len"])
    logger.info("Split %s | songs=%d | chunks=%d", args.split, len(selected_songs), len(selected_chunks))

    word_tokenizer, pretrained_word_weights = load_pretrained_word_resources(config["pretrained_word_model_name"])
    pretrained_char_weights = build_pretrained_char_embedding_matrix(
        char2idx=char2idx,
        pretrained_word_weights=pretrained_word_weights,
        tokenizer=word_tokenizer,
    )
    pad_word_id = int(word_tokenizer.pad_token_id)

    dataset = MultiFeatureNERDataset(selected_chunks, word_tokenizer, char2idx, pos2idx, label2idx)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=MultiFeatureNERCollator(
            pad_word_id=pad_word_id,
            pad_char_id=pad_char_id,
            pad_pos_id=pad_pos_id,
            pad_label_id=pad_label_id,
        ),
        pin_memory=torch.cuda.is_available(),
    )

    model = MultiInputBiLSTMCRF(
        pretrained_word_weights=pretrained_word_weights,
        pretrained_char_weights=pretrained_char_weights,
        num_pos_tags=len(pos2idx),
        num_labels=len(label2idx),
        pad_word_id=pad_word_id,
        pad_char_id=pad_char_id,
        pad_pos_id=pad_pos_id,
        pad_label_id=pad_label_id,
        word_proj_dim=config["word_proj_dim"],
        char_cnn_dim=config["char_cnn_dim"],
        pos_emb_dim=config["pos_emb_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        freeze_word_embeddings=config["freeze_word_embeddings"],
        freeze_char_embeddings=config["freeze_char_embeddings"],
        use_crf=config["use_crf"],
        auxiliary_loss_weight=config["auxiliary_loss_weight"],
        focal_gamma=config["focal_gamma"],
        class_weights=None,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])

    metrics, prediction_rows = evaluate_model(model, dataloader, device, idx2label, pad_label_id)
    logger.info(
        "%s | loss=%.4f | token_acc=%.4f | entity_f1=%s",
        args.split,
        metrics["loss"],
        metrics["token_accuracy"],
        f"{metrics['entity_f1']:.4f}" if metrics["entity_f1"] is not None else "N/A",
    )

    save_json(metrics, output_dir / f"{args.split}_metrics.json")
    if isinstance(metrics.get("classification_report"), str):
        with open(output_dir / f"{args.split}_classification_report.txt", "w", encoding="utf-8") as f:
            f.write(metrics["classification_report"])

    if args.save_predictions_dir:
        pred_dir = ensure_dir(resolve_runtime_path(args.save_predictions_dir))
        save_json({"rows": prediction_rows}, pred_dir / f"{args.split}_predictions.json")
        logger.info("Predicciones guardadas en %s", pred_dir / f"{args.split}_predictions.json")

    logger.info("Evaluación completada.")


if __name__ == "__main__":
    main()
