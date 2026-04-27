import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict

import torch
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from collections import Counter

from models import BiLSTMTagger
from utils import (
    EncodedNERDataset,
    NERCollator,
    PAD_LABEL,
    PAD_TOKEN,
    UNK_TOKEN,
    build_effective_number_class_weights,
    build_label_vocab,
    build_pretrained_embedding_matrix,
    build_word_vocab,
    chunk_songs,
    compute_metrics,
    count_parameters,
    create_or_load_split,
    decode_predictions,
    ensure_dir,
    get_logger,
    invert_vocab,
    load_song_jsons,
    move_batch_to_device,
    ner_project_path,
    resolve_runtime_path,
    save_checkpoint,
    save_json,
    set_seed,
    subset_songs_by_ids,
)


DEFAULTS = {
    # Datos
    "data_dir": str(ner_project_path("lyrics_bio")),
    "output_dir": str(ner_project_path("runs_bilstm_ner")),
    "split_file": str(ner_project_path("runs_bilstm_ner", "split.json")),
    "train_ratio": 0.8,
    "val_ratio": 0.1,
    "test_ratio": 0.1,
    "max_seq_len": 64,
    "min_word_freq": 1,

    # Modelo
    "embedding_dim": 256,
    "hidden_dim": 512,
    "num_layers": 2,
    "dropout": 0.3,
    "use_crf": True,
    "use_pretrained_embeddings": True,
    "pretrained_embedding_model_name": "bert-base-cased",
    "freeze_pretrained_embeddings": True,
    "auxiliary_loss_weight": 0.25,
    "focal_gamma": 2.0,
    "class_balance_beta": 0.9999,

    # Entrenamiento
    "batch_size": 128,  # subir si entra
    "epochs": 20,
    "lr": 1e-3,
    "weight_decay": 1e-5,
    "grad_clip": 5.0,
    "seed": 42,
    "num_workers": 4,
    "device": "auto",
    "patience": 5,
    "log_every_steps": 50,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento BiLSTM para NER BIO")

    for key, value in DEFAULTS.items():
        arg_name = f"--{key}"
        if isinstance(value, bool):
            parser.add_argument(arg_name, type=lambda x: str(x).lower() == "true", default=value)
        elif isinstance(value, int):
            parser.add_argument(arg_name, type=int, default=value)
        elif isinstance(value, float):
            parser.add_argument(arg_name, type=float, default=value)
        else:
            parser.add_argument(arg_name, type=str, default=value)

    parser.add_argument("--resume_checkpoint", type=str, default="", help="Ruta opcional para reanudar entrenamiento")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda:6" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def make_dataloader(dataset: EncodedNERDataset, batch_size: int, shuffle: bool, num_workers: int, pad_label_id: int) -> DataLoader:
    collator = NERCollator(pad_token_id=0, pad_label_id=pad_label_id)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def evaluate_model(model: BiLSTMTagger, dataloader: DataLoader, device: torch.device, idx2label: Dict[int, str], pad_label_id: int) -> Dict[str, Any]:
    model.eval()
    total_loss = 0.0
    total_batches = 0
    all_pred_seqs = []
    all_gold_seqs = []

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

    metrics = compute_metrics(all_pred_seqs, all_gold_seqs)
    metrics["loss"] = total_loss / max(total_batches, 1)
    return metrics


def train_one_epoch(
    model: BiLSTMTagger,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    idx2label: Dict[int, str],
    pad_label_id: int,
    grad_clip: float,
    writer: SummaryWriter,
    epoch: int,
    log_every_steps: int,
    logger,
    global_step_start: int,
) -> Dict[str, Any]:
    model.train()
    total_loss = 0.0
    total_batches = 0
    all_pred_seqs = []
    all_gold_seqs = []
    global_step = global_step_start

    for step, batch in enumerate(dataloader, start=1):
        batch = move_batch_to_device(batch, device)
        loss, emissions = model.compute_loss(batch["input_ids"], batch["lengths"], batch["label_ids"])

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)

        optimizer.step()

        total_loss += float(loss.item())
        total_batches += 1
        global_step += 1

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

        writer.add_scalar("train/step_loss", float(loss.item()), global_step)

        if step % log_every_steps == 0:
            logger.info(
                "Epoch %d | step %d/%d | loss %.4f",
                epoch,
                step,
                len(dataloader),
                float(loss.item()),
            )

    metrics = compute_metrics(all_pred_seqs, all_gold_seqs)
    metrics["loss"] = total_loss / max(total_batches, 1)
    metrics["global_step"] = global_step
    return metrics


def main() -> None:
    args = parse_args()
    config = vars(args).copy()
    config["data_dir"] = str(resolve_runtime_path(config["data_dir"]))
    config["output_dir"] = str(resolve_runtime_path(config["output_dir"]))
    config["split_file"] = str(resolve_runtime_path(config["split_file"]))
    if config["resume_checkpoint"]:
        config["resume_checkpoint"] = str(resolve_runtime_path(config["resume_checkpoint"]))

    output_dir = ensure_dir(config["output_dir"])
    logs_dir = ensure_dir(output_dir / "tensorboard")
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    logger = get_logger(output_dir / "train.log", name="ner_train")
    writer = SummaryWriter(log_dir=str(logs_dir))

    logger.info("Configuración de entrenamiento:\n%s", json.dumps(config, indent=2, ensure_ascii=False))
    set_seed(config["seed"])
    device = resolve_device(config["device"])
    logger.info("Device seleccionado: %s", device)

    songs = load_song_jsons(config["data_dir"])
    logger.info("Canciones válidas cargadas: %d", len(songs))

    split = create_or_load_split(
        songs=songs,
        split_path=config["split_file"],
        train_ratio=config["train_ratio"],
        val_ratio=config["val_ratio"],
        test_ratio=config["test_ratio"],
        seed=config["seed"],
    )
    logger.info("Split cargado/creado en %s", config["split_file"])

    train_songs = subset_songs_by_ids(songs, split["train"])
    val_songs = subset_songs_by_ids(songs, split["val"])
    test_songs = subset_songs_by_ids(songs, split["test"])
    logger.info("Songs por split | train=%d | val=%d | test=%d", len(train_songs), len(val_songs), len(test_songs))

    train_chunks = chunk_songs(train_songs, max_seq_len=config["max_seq_len"])
    val_chunks = chunk_songs(val_songs, max_seq_len=config["max_seq_len"])
    test_chunks = chunk_songs(test_songs, max_seq_len=config["max_seq_len"])
    logger.info("Chunks por split | train=%d | val=%d | test=%d", len(train_chunks), len(val_chunks), len(test_chunks))

    word2idx = build_word_vocab(train_chunks, min_freq=config["min_word_freq"])
    label2idx = build_label_vocab(songs)
    idx2label = invert_vocab(label2idx)

    pad_label_id = label2idx[PAD_LABEL]
    logger.info("Vocabulario | palabras=%d | labels=%d", len(word2idx), len(label2idx))

    pretrained_embedding_weights = None
    pretrained_tokenizer_name = ""
    if config["use_pretrained_embeddings"]:
        logger.info("Cargando embeddings preentrenados desde %s", config["pretrained_embedding_model_name"])
        pretrained_embedding_weights, pretrained_tokenizer = build_pretrained_embedding_matrix(
            word2idx=word2idx,
            pretrained_model_name=config["pretrained_embedding_model_name"],
            pad_token=PAD_TOKEN,
            unk_token=UNK_TOKEN,
        )
        pretrained_tokenizer_name = pretrained_tokenizer.name_or_path
        logger.info(
            "Embeddings preentrenados cargados | tokenizer=%s | dim=%d",
            pretrained_tokenizer_name,
            int(pretrained_embedding_weights.size(1)),
        )

    train_dataset = EncodedNERDataset(train_chunks, word2idx, label2idx)
    val_dataset = EncodedNERDataset(val_chunks, word2idx, label2idx)
    test_dataset = EncodedNERDataset(test_chunks, word2idx, label2idx)

    train_loader = make_dataloader(train_dataset, config["batch_size"], True, config["num_workers"], pad_label_id)
    val_loader = make_dataloader(val_dataset, config["batch_size"], False, config["num_workers"], pad_label_id)
    test_loader = make_dataloader(test_dataset, config["batch_size"], False, config["num_workers"], pad_label_id)

    model = BiLSTMTagger(
        vocab_size=len(word2idx),
        num_labels=len(label2idx),
        embedding_dim=config["embedding_dim"],
        hidden_dim=config["hidden_dim"],
        num_layers=config["num_layers"],
        dropout=config["dropout"],
        padding_idx=word2idx[PAD_TOKEN],
        pad_label_id=pad_label_id,
        use_crf=config["use_crf"],
        pretrained_embedding_weights=pretrained_embedding_weights,
        freeze_embeddings=config["freeze_pretrained_embeddings"],
        auxiliary_loss_weight=config["auxiliary_loss_weight"],
        focal_gamma=config["focal_gamma"],
        class_weights=build_effective_number_class_weights(
            train_chunks,
            label2idx=label2idx,
            beta=config["class_balance_beta"],
        ),
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    label_counts = Counter()

    for chunk in train_chunks:
        label_counts.update(chunk.labels)

    logger.info("Class balancing:")
    for label, idx in label2idx.items():
        freq = label_counts.get(label, 0)
        weight = float(model.class_weights[idx].item())
        logger.info("%s: count=%d | weight=%.4f", label, freq, weight)
    if config["use_crf"]:
        logger.info(
            "CRF activado con pérdida auxiliar focal/class-balanced | aux_weight=%.3f | gamma=%.3f",
            config["auxiliary_loss_weight"],
            config["focal_gamma"],
        )

    start_epoch = 1
    best_score = -math.inf
    global_step = 0
    epochs_without_improvement = 0

    if config.get("resume_checkpoint"):
        checkpoint = torch.load(config["resume_checkpoint"], map_location=device, weights_only=False)
        load_result = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_score = checkpoint.get("best_score", best_score)
        global_step = checkpoint.get("global_step", 0)
        if load_result.missing_keys or load_result.unexpected_keys:
            logger.warning(
                "Carga parcial del checkpoint | missing=%s | unexpected=%s",
                load_result.missing_keys,
                load_result.unexpected_keys,
            )
        logger.info("Checkpoint reanudado desde %s (epoch=%d)", config["resume_checkpoint"], start_epoch)

    logger.info("Parámetros entrenables: %d", count_parameters(model))
    logger.info("TensorBoard: tensorboard --logdir %s", logs_dir)
    writer.add_text("config/json", json.dumps(config, indent=2, ensure_ascii=False), global_step=0)

    training_state_path = output_dir / "training_state.json"
    save_json(
        {
            "config": config,
            "label2idx": label2idx,
            "word2idx_size": len(word2idx),
            "pretrained_tokenizer_name": pretrained_tokenizer_name,
            "splits": {k: len(v) for k, v in split.items()},
        },
        training_state_path,
    )

    try:
        for epoch in range(start_epoch, config["epochs"] + 1):
            logger.info("========== Epoch %d/%d ==========" , epoch, config["epochs"])
            train_metrics = train_one_epoch(
                model=model,
                dataloader=train_loader,
                optimizer=optimizer,
                device=device,
                idx2label=idx2label,
                pad_label_id=pad_label_id,
                grad_clip=config["grad_clip"],
                writer=writer,
                epoch=epoch,
                log_every_steps=config["log_every_steps"],
                logger=logger,
                global_step_start=global_step,
            )
            global_step = train_metrics.pop("global_step")

            val_metrics = evaluate_model(model, val_loader, device, idx2label, pad_label_id)

            train_entity_f1 = train_metrics["entity_f1"] if train_metrics["entity_f1"] is not None else 0.0
            val_entity_f1 = val_metrics["entity_f1"] if val_metrics["entity_f1"] is not None else 0.0

            logger.info(
                "Train | loss=%.4f | acc=%.4f | f1=%.4f",
                train_metrics["loss"],
                train_metrics["token_accuracy"],
                train_entity_f1,
            )
            logger.info(
                "Val   | loss=%.4f | acc=%.4f | f1=%.4f",
                val_metrics["loss"],
                val_metrics["token_accuracy"],
                val_entity_f1,
            )

            writer.add_scalar("train/epoch_loss", train_metrics["loss"], epoch)
            writer.add_scalar("train/token_accuracy", train_metrics["token_accuracy"], epoch)
            writer.add_scalar("val/loss", val_metrics["loss"], epoch)
            writer.add_scalar("val/token_accuracy", val_metrics["token_accuracy"], epoch)
            if train_metrics["entity_f1"] is not None:
                writer.add_scalar("train/entity_f1", train_metrics["entity_f1"], epoch)
            if val_metrics["entity_f1"] is not None:
                writer.add_scalar("val/entity_f1", val_metrics["entity_f1"], epoch)

            score_to_track = val_metrics["entity_f1"] if val_metrics["entity_f1"] is not None else val_metrics["token_accuracy"]

            checkpoint_state = {
                "epoch": epoch,
                "global_step": global_step,
                "best_score": best_score,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "word2idx": word2idx,
                "label2idx": label2idx,
                "idx2label": idx2label,
                "pretrained_tokenizer_name": pretrained_tokenizer_name,
            }
            save_checkpoint(checkpoint_state, checkpoints_dir / "last.pt")

            if score_to_track > best_score:
                best_score = score_to_track
                epochs_without_improvement = 0
                checkpoint_state["best_score"] = best_score
                save_checkpoint(checkpoint_state, checkpoints_dir / "best.pt")
                logger.info("Nuevo mejor modelo guardado con score %.4f", best_score)
            else:
                epochs_without_improvement += 1
                logger.info("Sin mejora. patience=%d/%d", epochs_without_improvement, config["patience"])

            epoch_metrics_path = output_dir / f"epoch_{epoch:03d}_metrics.json"
            save_json({"train": train_metrics, "val": val_metrics}, epoch_metrics_path)

            if epochs_without_improvement >= config["patience"]:
                logger.info("Early stopping activado.")
                break

    except KeyboardInterrupt:
        logger.warning("Entrenamiento interrumpido manualmente. Guardando checkpoint de emergencia...")
        emergency_state = {
            "epoch": max(start_epoch, 1),
            "global_step": global_step,
            "best_score": best_score,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "word2idx": word2idx,
            "label2idx": label2idx,
            "idx2label": idx2label,
            "pretrained_tokenizer_name": pretrained_tokenizer_name,
        }
        save_checkpoint(emergency_state, checkpoints_dir / "interrupted.pt")
        writer.close()
        logger.info("Checkpoint de interrupción guardado en %s", checkpoints_dir / "interrupted.pt")
        sys.exit(1)

    best_checkpoint_path = checkpoints_dir / "best.pt"
    if best_checkpoint_path.exists():
        best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
        load_result = model.load_state_dict(best_checkpoint["model_state_dict"], strict=False)
        if load_result.missing_keys or load_result.unexpected_keys:
            logger.warning(
                "Carga parcial del mejor checkpoint | missing=%s | unexpected=%s",
                load_result.missing_keys,
                load_result.unexpected_keys,
            )
        logger.info("Mejor checkpoint cargado desde %s", best_checkpoint_path)

    test_metrics = evaluate_model(model, test_loader, device, idx2label, pad_label_id)
    logger.info(
        "Test  | loss=%.4f | acc=%.4f | f1=%s",
        test_metrics["loss"],
        test_metrics["token_accuracy"],
        f"{test_metrics['entity_f1']:.4f}" if test_metrics["entity_f1"] is not None else "N/A",
    )

    writer.add_hparams(
        {
            "embedding_dim": config["embedding_dim"],
            "hidden_dim": config["hidden_dim"],
            "num_layers": config["num_layers"],
            "dropout": config["dropout"],
            "batch_size": config["batch_size"],
            "lr": config["lr"],
            "max_seq_len": config["max_seq_len"],
        },
        {
            "hparam/test_token_accuracy": test_metrics["token_accuracy"],
            "hparam/test_entity_f1": test_metrics["entity_f1"] if test_metrics["entity_f1"] is not None else 0.0,
        },
    )

    save_json(test_metrics, output_dir / "test_metrics.json")
    if isinstance(test_metrics.get("classification_report"), str):
        with open(output_dir / "test_classification_report.txt", "w", encoding="utf-8") as f:
            f.write(test_metrics["classification_report"])

    writer.close()
    logger.info("Entrenamiento finalizado correctamente.")


if __name__ == "__main__":
    main()
