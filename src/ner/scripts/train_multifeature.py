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

try:
    from .models_multifeature import MultiInputBiLSTMCRF
    from .multifeature_utils import (
        MultiFeatureNERCollator,
        MultiFeatureNERDataset,
        PAD_CHAR,
        PAD_POS,
        annotate_songs_with_pos,
        build_char_vocab,
        build_effective_number_class_weights,
        build_pos_vocab,
        build_pretrained_char_embedding_matrix,
        chunk_feature_songs,
        compute_metrics,
        count_parameters,
        create_or_load_split,
        decode_predictions,
        ensure_dir,
        get_logger,
        invert_vocab,
        load_pretrained_word_resources,
        load_song_jsons,
        move_batch_to_device,
        save_checkpoint,
        save_json,
        set_seed,
        subset_songs_by_ids,
    )
    from .utils import PAD_LABEL, build_label_vocab
except ImportError:
    from models_multifeature import MultiInputBiLSTMCRF
    from multifeature_utils import (
        MultiFeatureNERCollator,
        MultiFeatureNERDataset,
        PAD_CHAR,
        PAD_POS,
        annotate_songs_with_pos,
        build_char_vocab,
        build_effective_number_class_weights,
        build_pos_vocab,
        build_pretrained_char_embedding_matrix,
        chunk_feature_songs,
        compute_metrics,
        count_parameters,
        create_or_load_split,
        decode_predictions,
        ensure_dir,
        get_logger,
        invert_vocab,
        load_pretrained_word_resources,
        load_song_jsons,
        move_batch_to_device,
        save_checkpoint,
        save_json,
        set_seed,
        subset_songs_by_ids,
    )
    from utils import PAD_LABEL, build_label_vocab

try:
    from .utils import ner_project_path, resolve_runtime_path
except ImportError:
    from utils import ner_project_path, resolve_runtime_path


DEFAULTS = {
    "data_dir": str(ner_project_path("lyrics_bio")),
    "output_dir": str(ner_project_path("runs_bilstm_multifeature_ner")),
    "split_file": str(ner_project_path("runs_bilstm_multifeature_ner", "split.json")),
    "pos_cache_file": str(ner_project_path("runs_bilstm_multifeature_ner", "pos_cache.json")),
    "train_ratio": 0.8,
    "val_ratio": 0.1,
    "test_ratio": 0.1,
    "max_seq_len": 64,
    "char_min_freq": 1,
    "pretrained_word_model_name": "bert-base-cased",
    "pos_model_name": "vblagoje/bert-english-uncased-finetuned-pos",
    "word_proj_dim": 128,
    "char_cnn_dim": 16,
    "pos_emb_dim": 32,
    "hidden_dim": 384,
    "num_layers": 2,
    "dropout": 0.3,
    "freeze_word_embeddings": True,
    "freeze_char_embeddings": False,
    "use_crf": True,
    "auxiliary_loss_weight": 0.25,
    "focal_gamma": 2.0,
    "class_balance_beta": 0.9999,
    "batch_size": 64,
    "epochs": 20,
    "lr": 5e-4,
    "weight_decay": 1e-5,
    "grad_clip": 5.0,
    "seed": 42,
    "num_workers": 4,
    "device": "auto",
    "patience": 5,
    "log_every_steps": 50,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrenamiento NER multi-input con embeddings preentrenados, char-CNN, POS y CRF")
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


def make_dataloader(
    dataset: MultiFeatureNERDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    pad_word_id: int,
    pad_char_id: int,
    pad_pos_id: int,
    pad_label_id: int,
) -> DataLoader:
    collator = MultiFeatureNERCollator(
        pad_word_id=pad_word_id,
        pad_char_id=pad_char_id,
        pad_pos_id=pad_pos_id,
        pad_label_id=pad_label_id,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=torch.cuda.is_available(),
    )


@torch.no_grad()
def evaluate_model(model, dataloader, device, idx2label, pad_label_id):
    model.eval()
    total_loss = 0.0
    total_batches = 0
    all_pred_seqs = []
    all_gold_seqs = []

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

    metrics = compute_metrics(all_pred_seqs, all_gold_seqs)
    metrics["loss"] = total_loss / max(total_batches, 1)
    return metrics


def train_one_epoch(
    model,
    dataloader,
    optimizer,
    device,
    idx2label,
    pad_label_id,
    grad_clip,
    writer,
    epoch,
    log_every_steps,
    logger,
    global_step_start,
):
    model.train()
    total_loss = 0.0
    total_batches = 0
    all_pred_seqs = []
    all_gold_seqs = []
    global_step = global_step_start

    for step, batch in enumerate(dataloader, start=1):
        batch = move_batch_to_device(batch, device)
        loss, emissions = model.compute_loss(
            batch["word_ids"],
            batch["char_ids"],
            batch["pos_ids"],
            batch["lengths"],
            batch["label_ids"],
        )

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip is not None and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        total_loss += float(loss.item())
        total_batches += 1
        global_step += 1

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
    config["pos_cache_file"] = str(resolve_runtime_path(config["pos_cache_file"]))
    if config["resume_checkpoint"]:
        config["resume_checkpoint"] = str(resolve_runtime_path(config["resume_checkpoint"]))

    output_dir = ensure_dir(config["output_dir"])
    logs_dir = ensure_dir(output_dir / "tensorboard")
    checkpoints_dir = ensure_dir(output_dir / "checkpoints")
    logger = get_logger(output_dir / "train.log", name="ner_multifeature_train")
    writer = SummaryWriter(log_dir=str(logs_dir))

    logger.info("Configuración de entrenamiento:\n%s", json.dumps(config, indent=2, ensure_ascii=False))
    set_seed(config["seed"])
    device = resolve_device(config["device"])
    logger.info("Device seleccionado: %s", device)

    songs = load_song_jsons(config["data_dir"])
    logger.info("Canciones válidas cargadas: %d", len(songs))
    songs = annotate_songs_with_pos(
        songs=songs,
        pos_model_name=config["pos_model_name"],
        cache_path=config["pos_cache_file"],
        device=device,
        logger=logger,
    )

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

    train_chunks = chunk_feature_songs(train_songs, max_seq_len=config["max_seq_len"])
    val_chunks = chunk_feature_songs(val_songs, max_seq_len=config["max_seq_len"])
    test_chunks = chunk_feature_songs(test_songs, max_seq_len=config["max_seq_len"])
    logger.info("Chunks por split | train=%d | val=%d | test=%d", len(train_chunks), len(val_chunks), len(test_chunks))

    label2idx = build_label_vocab(songs)
    idx2label = invert_vocab(label2idx)
    char2idx = build_char_vocab(train_chunks, min_freq=config["char_min_freq"])
    pos2idx = build_pos_vocab(songs)

    pad_label_id = label2idx[PAD_LABEL]
    pad_char_id = char2idx[PAD_CHAR]
    pad_pos_id = pos2idx[PAD_POS]

    word_tokenizer, pretrained_word_weights = load_pretrained_word_resources(config["pretrained_word_model_name"])
    pretrained_char_weights = build_pretrained_char_embedding_matrix(
        char2idx=char2idx,
        pretrained_word_weights=pretrained_word_weights,
        tokenizer=word_tokenizer,
    )
    pad_word_id = int(word_tokenizer.pad_token_id)

    train_dataset = MultiFeatureNERDataset(train_chunks, word_tokenizer, char2idx, pos2idx, label2idx)
    val_dataset = MultiFeatureNERDataset(val_chunks, word_tokenizer, char2idx, pos2idx, label2idx)
    test_dataset = MultiFeatureNERDataset(test_chunks, word_tokenizer, char2idx, pos2idx, label2idx)

    train_loader = make_dataloader(
        train_dataset,
        config["batch_size"],
        True,
        config["num_workers"],
        pad_word_id,
        pad_char_id,
        pad_pos_id,
        pad_label_id,
    )
    val_loader = make_dataloader(
        val_dataset,
        config["batch_size"],
        False,
        config["num_workers"],
        pad_word_id,
        pad_char_id,
        pad_pos_id,
        pad_label_id,
    )
    test_loader = make_dataloader(
        test_dataset,
        config["batch_size"],
        False,
        config["num_workers"],
        pad_word_id,
        pad_char_id,
        pad_pos_id,
        pad_label_id,
    )

    class_weights = build_effective_number_class_weights(
        train_chunks,
        label2idx=label2idx,
        beta=config["class_balance_beta"],
    )
    logger.info("Pesos de clase (effective number):")
    for label, idx in label2idx.items():
        logger.info("%s: %.4f", label, float(class_weights[idx].item()))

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
        class_weights=class_weights,
    ).to(device)

    optimizer = AdamW(model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"])
    start_epoch = 1
    best_score = -math.inf
    global_step = 0
    epochs_without_improvement = 0

    if config.get("resume_checkpoint"):
        checkpoint = torch.load(config["resume_checkpoint"], map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_score = checkpoint.get("best_score", best_score)
        global_step = checkpoint.get("global_step", 0)
        logger.info("Checkpoint reanudado desde %s (epoch=%d)", config["resume_checkpoint"], start_epoch)

    logger.info("Parámetros entrenables: %d", count_parameters(model))
    writer.add_text("config/json", json.dumps(config, indent=2, ensure_ascii=False), global_step=0)

    save_json(
        {
            "config": config,
            "label2idx": label2idx,
            "char2idx": char2idx,
            "pos2idx": pos2idx,
            "splits": {k: len(v) for k, v in split.items()},
        },
        output_dir / "training_state.json",
    )

    try:
        for epoch in range(start_epoch, config["epochs"] + 1):
            logger.info("========== Epoch %d/%d ==========", epoch, config["epochs"])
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
                "label2idx": label2idx,
                "idx2label": idx2label,
                "char2idx": char2idx,
                "pos2idx": pos2idx,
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

            save_json({"train": train_metrics, "val": val_metrics}, output_dir / f"epoch_{epoch:03d}_metrics.json")

            if epochs_without_improvement >= config["patience"]:
                logger.info("Early stopping activado.")
                break

    except KeyboardInterrupt:
        logger.warning("Entrenamiento interrumpido manualmente. Guardando checkpoint de emergencia...")
        save_checkpoint(
            {
                "epoch": max(start_epoch, 1),
                "global_step": global_step,
                "best_score": best_score,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": config,
                "label2idx": label2idx,
                "idx2label": idx2label,
                "char2idx": char2idx,
                "pos2idx": pos2idx,
            },
            checkpoints_dir / "interrupted.pt",
        )
        writer.close()
        sys.exit(1)

    best_checkpoint_path = checkpoints_dir / "best.pt"
    if best_checkpoint_path.exists():
        best_checkpoint = torch.load(best_checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(best_checkpoint["model_state_dict"])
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
            "word_proj_dim": config["word_proj_dim"],
            "char_cnn_dim": config["char_cnn_dim"],
            "pos_emb_dim": config["pos_emb_dim"],
            "hidden_dim": config["hidden_dim"],
            "batch_size": config["batch_size"],
            "lr": config["lr"],
            "max_seq_len": config["max_seq_len"],
            "auxiliary_loss_weight": config["auxiliary_loss_weight"],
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
