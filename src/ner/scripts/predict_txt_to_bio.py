import argparse
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from torch.utils.data import DataLoader

if __package__:
    from .models_multifeature import MultiInputBiLSTMCRF
    from .multifeature_utils import (
        MultiFeatureNERCollator,
        MultiFeatureNERDataset,
        PAD_CHAR,
        PAD_POS,
        annotate_songs_with_pos,
        build_pretrained_char_embedding_matrix,
        chunk_feature_songs,
        ensure_dir,
        get_logger,
        invert_vocab,
        load_pretrained_word_resources,
        move_batch_to_device,
        save_json,
    )
    from .utils import PAD_LABEL, SongSample, load_checkpoint, ner_project_path, resolve_runtime_path
else:
    from models_multifeature import MultiInputBiLSTMCRF
    from multifeature_utils import (
        MultiFeatureNERCollator,
        MultiFeatureNERDataset,
        PAD_CHAR,
        PAD_POS,
        annotate_songs_with_pos,
        build_pretrained_char_embedding_matrix,
        chunk_feature_songs,
        ensure_dir,
        get_logger,
        invert_vocab,
        load_pretrained_word_resources,
        move_batch_to_device,
        save_json,
    )
    from utils import PAD_LABEL, SongSample, load_checkpoint, ner_project_path, resolve_runtime_path


def parse_args() -> argparse.Namespace:
    """Parse command-line options for TXT-to-BIO inference."""
    parser = argparse.ArgumentParser(
        description="Convierte uno o varios TXT en JSON BIO con NER predicho usando el checkpoint multifeature."
    )
    parser.add_argument("--input_path", type=str, required=True, help="Ruta a un .txt o a una carpeta con .txt")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(ner_project_path("models", "best_ner.pt")),
        help="Checkpoint multifeature entrenado.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(ner_project_path("lyrics_bio_inference")),
        help="Carpeta donde se guardarán los JSON en formato BIO.",
    )
    parser.add_argument(
        "--txt_format",
        type=str,
        default="mvemo",
        choices=["mvemo", "plain"],
        help="mvemo: primera línea=title, segunda=artist; plain: todo el archivo es letra.",
    )
    parser.add_argument("--title", type=str, default="", help="Title manual para TXT plano o sobrescritura opcional.")
    parser.add_argument("--artist", type=str, default="", help="Artist manual para TXT plano o sobrescritura opcional.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--pos_cache_file",
        type=str,
        default="",
        help="Cache POS opcional. Si no se indica, se crea en la carpeta de salida.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    """Resolve a device argument into a concrete PyTorch device."""
    if device_arg == "auto":
        return torch.device("cuda:6" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def split_nonempty_lines(text: str) -> List[str]:
    """Split text into stripped non-empty lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def tokenize_lyrics_lines(lines: Sequence[str]) -> List[str]:
    """Tokenize lyric lines with whitespace splitting."""
    tokens: List[str] = []
    for line in lines:
        tokens.extend(line.split())
    return tokens


def build_song_sample(
    txt_path: Path,
    txt_format: str,
    title_override: str,
    artist_override: str,
) -> SongSample:
    """Build a placeholder-labeled song sample from a TXT file."""
    text = txt_path.read_text(encoding="utf-8")
    lines = split_nonempty_lines(text)

    if txt_format == "mvemo":
        title = title_override or (lines[0] if len(lines) > 0 else "")
        artist = artist_override or (lines[1] if len(lines) > 1 else "")
        lyric_lines = lines[2:] if len(lines) > 2 else []
    else:
        title = title_override
        artist = artist_override
        lyric_lines = lines

    tokens = tokenize_lyrics_lines(lyric_lines)
    if not tokens:
        raise ValueError(f"{txt_path.name} no contiene tokens de letra después del parsing.")

    return SongSample(
        file_id=txt_path.stem,
        title=title,
        artist=artist,
        tokens=tokens,
        labels=["O"] * len(tokens),
    )


def collect_txt_files(input_path: Path) -> List[Path]:
    """Collect one TXT file or all TXT files from an input directory."""
    if input_path.is_file():
        if input_path.suffix.lower() != ".txt":
            raise ValueError(f"Se esperaba un archivo .txt, recibido: {input_path}")
        return [input_path]

    if input_path.is_dir():
        txt_files = sorted(input_path.glob("*.txt"))
        if not txt_files:
            raise ValueError(f"No se encontraron archivos .txt en {input_path}")
        return txt_files

    raise FileNotFoundError(f"No existe la ruta de entrada: {input_path}")


@torch.no_grad()
def predict_labels(model, dataloader, device, idx2label):
    """Predict BIO labels for all batches and return per-chunk rows."""
    rows: List[Dict[str, Any]] = []
    model.eval()

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        pred_ids = model.decode(
            batch["word_ids"],
            batch["char_ids"],
            batch["pos_ids"],
            batch["lengths"],
        )

        for file_id, chunk_id, title, artist, tokens, pos_tags, pred_seq in zip(
            batch["file_ids"],
            batch["chunk_ids"],
            batch["titles"],
            batch["artists"],
            batch["tokens"],
            batch["pos_tags"],
            pred_ids,
        ):
            rows.append(
                {
                    "file_id": file_id,
                    "chunk_id": int(chunk_id),
                    "title": title,
                    "artist": artist,
                    "tokens": list(tokens),
                    "pos_tags": list(pos_tags),
                    "pred_labels": [idx2label[int(label_id)] for label_id in pred_seq],
                }
            )

    return rows


def regroup_predictions(prediction_rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Merge chunk-level predictions back into one BIO record per file."""
    grouped: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in prediction_rows:
        grouped[str(row["file_id"])].append(dict(row))

    merged: Dict[str, Dict[str, Any]] = {}
    for file_id, rows in grouped.items():
        ordered = sorted(rows, key=lambda row: int(row["chunk_id"]))
        title = str(ordered[0]["title"])
        artist = str(ordered[0]["artist"])
        tokens: List[str] = []
        labels: List[str] = []

        for row in ordered:
            tokens.extend(row["tokens"])
            labels.extend(row["pred_labels"])

        if len(tokens) != len(labels):
            raise ValueError(f"Predicción desalineada para {file_id}: {len(tokens)} tokens vs {len(labels)} labels.")

        merged[file_id] = {
            "title": title,
            "artist": artist,
            "tokens": tokens,
            "labels": labels,
        }

    return merged


def load_prediction_pipeline(
    checkpoint_path: str | Path,
    device: torch.device,
    logger=None,
) -> Dict[str, Any]:
    checkpoint_path = resolve_runtime_path(checkpoint_path)
    if logger:
        logger.info("Cargando checkpoint NER desde %s", checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path, map_location=device)
    config = checkpoint["config"]
    label2idx = checkpoint["label2idx"]
    char2idx = checkpoint["char2idx"]
    pos2idx = checkpoint["pos2idx"]
    idx2label = checkpoint.get("idx2label") or invert_vocab(label2idx)
    pad_label_id = label2idx[PAD_LABEL]
    pad_char_id = char2idx[PAD_CHAR]
    pad_pos_id = pos2idx[PAD_POS]

    if logger:
        logger.info("Cargando recursos word pretrained: %s", config["pretrained_word_model_name"])
    word_tokenizer, pretrained_word_weights = load_pretrained_word_resources(config["pretrained_word_model_name"])

    if logger:
        logger.info("Construyendo matriz de embeddings char")
    pretrained_char_weights = build_pretrained_char_embedding_matrix(
        char2idx=char2idx,
        pretrained_word_weights=pretrained_word_weights,
        tokenizer=word_tokenizer,
    )
    pad_word_id = int(word_tokenizer.pad_token_id)

    if logger:
        logger.info("Inicializando modelo NER | use_crf=%s | device=%s", config["use_crf"], device)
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
    if logger:
        logger.info("Modelo NER cargado correctamente")

    return {
        "config": config,
        "model": model,
        "label2idx": label2idx,
        "char2idx": char2idx,
        "pos2idx": pos2idx,
        "idx2label": idx2label,
        "pad_label_id": pad_label_id,
        "pad_char_id": pad_char_id,
        "pad_pos_id": pad_pos_id,
        "pad_word_id": pad_word_id,
        "word_tokenizer": word_tokenizer,
    }


def predict_song_samples(
    songs: Sequence[SongSample],
    device: torch.device,
    checkpoint_path: str | Path = ner_project_path("models", "best_ner.pt"),
    batch_size: int = 32,
    num_workers: int = 0,
    pos_cache_file: str | Path = "",
    logger=None,
) -> Dict[str, Dict[str, Any]]:
    if not songs:
        raise ValueError("Se requiere al menos una canción para inferencia.")

    runtime_dir = ensure_dir(ner_project_path("lyrics_bio_inference"))
    logger = logger or get_logger(runtime_dir / "predict_txt_to_bio.log", name="ner_predict_txt_runtime")
    logger.info("Canciones cargadas para inferencia: %d", len(songs))

    pipeline = load_prediction_pipeline(checkpoint_path=checkpoint_path, device=device, logger=logger)

    pos_cache_value = pos_cache_file or (runtime_dir / "pos_cache_inference.json")
    pos_cache_path = resolve_runtime_path(pos_cache_value, base_dir=runtime_dir)
    logger.info("Preparando POS tags | cache=%s", pos_cache_path)
    songs_with_pos = annotate_songs_with_pos(
        songs=songs,
        pos_model_name=pipeline["config"]["pos_model_name"],
        cache_path=pos_cache_path,
        device=device,
        logger=logger,
    )
    chunks = chunk_feature_songs(songs_with_pos, max_seq_len=int(pipeline["config"]["max_seq_len"]))
    logger.info("Chunks generados: %d", len(chunks))

    logger.info("Construyendo dataset y dataloader NER | batch_size=%d | num_workers=%d", batch_size, num_workers)
    dataset = MultiFeatureNERDataset(
        chunks,
        pipeline["word_tokenizer"],
        pipeline["char2idx"],
        pipeline["pos2idx"],
        pipeline["label2idx"],
    )
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=MultiFeatureNERCollator(
            pad_word_id=pipeline["pad_word_id"],
            pad_char_id=pipeline["pad_char_id"],
            pad_pos_id=pipeline["pad_pos_id"],
            pad_label_id=pipeline["pad_label_id"],
        ),
        pin_memory=torch.cuda.is_available(),
    )

    logger.info("Decodificando etiquetas NER")
    prediction_rows = predict_labels(pipeline["model"], dataloader, device, pipeline["idx2label"])
    logger.info("Filas de prediccion NER: %d", len(prediction_rows))
    merged_predictions = regroup_predictions(prediction_rows)
    logger.info("Predicciones reagrupadas: %d cancion(es)", len(merged_predictions))
    return merged_predictions


def predict_txt_file(
    txt_path: str | Path,
    device: torch.device,
    checkpoint_path: str | Path = ner_project_path("models", "best_ner.pt"),
    txt_format: str = "mvemo",
    title_override: str = "",
    artist_override: str = "",
    batch_size: int = 32,
    num_workers: int = 0,
    pos_cache_file: str | Path = "",
    logger=None,
) -> Dict[str, Any]:
    txt_path = resolve_runtime_path(txt_path)
    if logger:
        logger.info("Construyendo SongSample desde %s", txt_path)
    song = build_song_sample(
        txt_path=txt_path,
        txt_format=txt_format,
        title_override=title_override,
        artist_override=artist_override,
    )
    if logger:
        logger.info(
            "SongSample listo | file_id=%s | title=%s | artist=%s | tokens=%d",
            song.file_id,
            song.title,
            song.artist,
            len(song.tokens),
        )
    predictions = predict_song_samples(
        songs=[song],
        device=device,
        checkpoint_path=checkpoint_path,
        batch_size=batch_size,
        num_workers=num_workers,
        pos_cache_file=pos_cache_file,
        logger=logger,
    )
    return predictions[song.file_id]


def main() -> None:
    """Run TXT-to-BIO inference using a trained multi-feature checkpoint."""
    args = parse_args()
    device = resolve_device(args.device)
    input_path = resolve_runtime_path(args.input_path)
    output_dir = ensure_dir(resolve_runtime_path(args.output_dir))
    logger = get_logger(output_dir / "predict_txt_to_bio.log", name="ner_predict_txt")

    txt_files = collect_txt_files(input_path)
    songs = [
        build_song_sample(
            txt_path=txt_path,
            txt_format=args.txt_format,
            title_override=args.title,
            artist_override=args.artist,
        )
        for txt_path in txt_files
    ]
    merged_predictions = predict_song_samples(
        songs=songs,
        device=device,
        checkpoint_path=args.checkpoint,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pos_cache_file=args.pos_cache_file or (output_dir / "pos_cache_inference.json"),
        logger=logger,
    )

    for file_id, output_data in merged_predictions.items():
        output_path = output_dir / f"{file_id}.json"
        save_json(output_data, output_path)
        logger.info("JSON BIO guardado en %s", output_path)

    logger.info("Inferencia completada para %d archivo(s).", len(merged_predictions))


if __name__ == "__main__":
    main()
