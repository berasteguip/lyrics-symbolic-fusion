import argparse
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

from models import BiLSTMTagger
from utils import (
    EncodedNERDataset,
    NERCollator,
    PAD_LABEL,
    PAD_TOKEN,
    UNK_TOKEN,
    build_pretrained_embedding_matrix,
    chunk_songs,
    compute_metrics,
    decode_predictions,
    ensure_dir,
    get_logger,
    invert_vocab,
    load_checkpoint,
    load_json,
    load_song_jsons,
    move_batch_to_device,
    ner_project_path,
    resolve_runtime_path,
    save_json,
    subset_songs_by_ids,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluación de modelo BiLSTM NER")
    parser.add_argument("--data_dir", type=str, default=str(ner_project_path("lyrics_bio")))
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--split_file", type=str, required=True)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--save_predictions_dir", type=str, default="")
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
        loss, emissions = model.compute_loss(batch["input_ids"], batch["lengths"], batch["label_ids"])
        total_loss += float(loss.item())
        total_batches += 1

        pred_ids = model.decode(batch["input_ids"], batch["lengths"], emissions=emissions)
        pred_seqs, gold_seqs = decode_predictions(
            pred_ids=pred_ids,
            gold_ids=batch["label_ids"],
            lengths=batch["lengths"],
            idx2label=idx2label,
            pad_label_id=pad_label_id,
        )
        all_pred_seqs.extend(pred_seqs)
        all_gold_seqs.extend(gold_seqs)

        for file_id, chunk_id, title, artist, tokens, gold, pred in zip(
            batch["file_ids"],
            batch["chunk_ids"],
            batch["titles"],
            batch["artists"],
            batch["tokens"],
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
    logger = get_logger(output_dir / f"evaluate_{args.split}.log", name="ner_eval")

    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    word2idx = checkpoint["word2idx"]
    label2idx = checkpoint["label2idx"]
    idx2label = checkpoint.get("idx2label") or invert_vocab(label2idx)
    pad_label_id = label2idx[PAD_LABEL]
    pretrained_embedding_weights = None
    if config.get("use_pretrained_embeddings", False):
        pretrained_embedding_weights, _ = build_pretrained_embedding_matrix(
            word2idx=word2idx,
            pretrained_model_name=config["pretrained_embedding_model_name"],
            pad_token=PAD_TOKEN,
            unk_token=UNK_TOKEN,
        )

    logger.info("Cargando datos desde %s", data_dir)
    songs = load_song_jsons(data_dir)
    split = load_json(split_file)
    selected_songs = subset_songs_by_ids(songs, split[args.split])
    selected_chunks = chunk_songs(selected_songs, max_seq_len=config["max_seq_len"])
    logger.info("Split %s | songs=%d | chunks=%d", args.split, len(selected_songs), len(selected_chunks))

    dataset = EncodedNERDataset(selected_chunks, word2idx, label2idx)
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=NERCollator(pad_token_id=0, pad_label_id=pad_label_id),
        pin_memory=torch.cuda.is_available(),
    )

    model = BiLSTMTagger(
        vocab_size=len(word2idx),
        num_labels=len(label2idx),
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        padding_idx=0,
        pad_label_id=pad_label_id,
        use_crf=config.get("use_crf", False),
        pretrained_embedding_weights=pretrained_embedding_weights,
        freeze_embeddings=config.get("freeze_pretrained_embeddings", True),
        auxiliary_loss_weight=config.get("auxiliary_loss_weight", 0.0),
        focal_gamma=config.get("focal_gamma", 2.0),
        class_weights=None,
    ).to(device)
    load_result = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
    if load_result.missing_keys or load_result.unexpected_keys:
        logger.warning(
            "Carga parcial del checkpoint | missing=%s | unexpected=%s",
            load_result.missing_keys,
            load_result.unexpected_keys,
        )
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
