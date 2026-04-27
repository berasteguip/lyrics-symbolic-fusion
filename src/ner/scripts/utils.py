import json
import logging
import os
import random
import gc
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import AutoModel, AutoTokenizer


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
PAD_LABEL = "<PAD_LABEL>"
NER_PROJECT_ROOT = Path(__file__).resolve().parent.parent


def ner_project_path(*parts: str | Path) -> Path:
    path = NER_PROJECT_ROOT
    for part in parts:
        path = path / part
    return path


def resolve_runtime_path(path: str | Path, base_dir: Optional[str | Path] = None) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate

    if candidate.exists():
        return candidate.resolve()

    search_dirs: List[Path] = []
    if base_dir is not None:
        search_dirs.append(Path(base_dir).expanduser())
    search_dirs.append(NER_PROJECT_ROOT)

    for search_dir in search_dirs:
        resolved = search_dir / candidate
        if resolved.exists():
            return resolved.resolve()

    if base_dir is not None:
        return Path(base_dir).expanduser() / candidate
    return ner_project_path(candidate)


@dataclass
class SongSample:
    file_id: str
    title: str
    artist: str
    tokens: List[str]
    labels: List[str]


@dataclass
class ChunkSample:
    file_id: str
    chunk_id: int
    title: str
    artist: str
    tokens: List[str]
    labels: List[str]


class EncodedNERDataset(Dataset):
    def __init__(self, samples: Sequence[ChunkSample], word2idx: Dict[str, int], label2idx: Dict[str, int]):
        self.samples = list(samples)
        self.word2idx = word2idx
        self.label2idx = label2idx
        self.encoded: List[Dict[str, Any]] = []

        for sample in self.samples:
            encoded_tokens = [self.word2idx.get(tok, self.word2idx[UNK_TOKEN]) for tok in sample.tokens]
            try:
                encoded_labels = [self.label2idx[label] for label in sample.labels]
            except KeyError as exc:
                raise KeyError(
                    f"Label {exc!s} no está en label2idx. Revisa que train y eval usen el mismo vocabulario de etiquetas."
                ) from exc

            if len(encoded_tokens) != len(encoded_labels):
                raise ValueError(
                    f"Longitud inconsistente en {sample.file_id} chunk {sample.chunk_id}: "
                    f"{len(encoded_tokens)} tokens vs {len(encoded_labels)} labels."
                )

            self.encoded.append(
                {
                    "file_id": sample.file_id,
                    "chunk_id": sample.chunk_id,
                    "title": sample.title,
                    "artist": sample.artist,
                    "tokens": sample.tokens,
                    "labels": sample.labels,
                    "input_ids": encoded_tokens,
                    "label_ids": encoded_labels,
                }
            )

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.encoded[idx]


class NERCollator:
    def __init__(self, pad_token_id: int, pad_label_id: int):
        self.pad_token_id = pad_token_id
        self.pad_label_id = pad_label_id

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        lengths = torch.tensor([len(item["input_ids"]) for item in batch], dtype=torch.long)
        max_len = int(lengths.max().item()) if len(lengths) > 0 else 0

        input_ids = torch.full((len(batch), max_len), self.pad_token_id, dtype=torch.long)
        label_ids = torch.full((len(batch), max_len), self.pad_label_id, dtype=torch.long)

        tokens = []
        labels = []
        file_ids = []
        chunk_ids = []
        titles = []
        artists = []

        for i, item in enumerate(batch):
            seq_len = len(item["input_ids"])
            input_ids[i, :seq_len] = torch.tensor(item["input_ids"], dtype=torch.long)
            label_ids[i, :seq_len] = torch.tensor(item["label_ids"], dtype=torch.long)
            tokens.append(item["tokens"])
            labels.append(item["labels"])
            file_ids.append(item["file_id"])
            chunk_ids.append(item["chunk_id"])
            titles.append(item["title"])
            artists.append(item["artist"])

        return {
            "input_ids": input_ids,
            "label_ids": label_ids,
            "lengths": lengths,
            "tokens": tokens,
            "labels": labels,
            "file_ids": file_ids,
            "chunk_ids": chunk_ids,
            "titles": titles,
            "artists": artists,
        }


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_logger(log_file: Optional[str | Path] = None, name: str = "ner") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_file is not None:
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    return logger


def load_song_jsons(data_dir: str | Path) -> List[SongSample]:
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"No existe la carpeta de datos: {data_dir}")

    samples: List[SongSample] = []
    for file_path in sorted(data_dir.glob("*.json")):
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, dict):
            raise ValueError(f"{file_path.name} debería ser un dict JSON con keys title/artist/tokens/labels.")

        title = data.get("title", "")
        artist = data.get("artist", "")
        tokens = data.get("tokens")
        labels = data.get("labels")

        if tokens is None or labels is None:
            raise KeyError(f"{file_path.name} no contiene 'tokens' y 'labels'.")
        if not isinstance(tokens, list) or not isinstance(labels, list):
            raise TypeError(f"{file_path.name}: 'tokens' y 'labels' deben ser listas.")
        if len(tokens) != len(labels):
            raise ValueError(
                f"{file_path.name}: {len(tokens)} tokens vs {len(labels)} labels. "
                "El dataset BIO no está alineado."
            )
        if len(tokens) == 0:
            # Saltamos archivos vacíos para evitar batches degenerados.
            continue

        samples.append(
            SongSample(
                file_id=file_path.stem,
                title=str(title),
                artist=str(artist),
                tokens=[str(tok) for tok in tokens],
                labels=[str(lbl) for lbl in labels],
            )
        )

    if not samples:
        raise ValueError(f"No se encontraron samples válidos en {data_dir}")

    return samples


def chunk_song(song: SongSample, max_seq_len: int) -> List[ChunkSample]:
    if max_seq_len <= 0:
        raise ValueError("max_seq_len debe ser > 0")

    chunks: List[ChunkSample] = []
    total_len = len(song.tokens)
    chunk_id = 0
    start = 0
    while start < total_len:
        end = min(start + max_seq_len, total_len)

        # Evita partir una entidad BIO para que el siguiente chunk no empiece con I-*.
        if end < total_len:
            while end > start and song.labels[end].startswith("I-"):
                end -= 1

            # Fallback para entidades excepcionalmente largas que exceden max_seq_len.
            if end == start:
                end = min(start + max_seq_len, total_len)

        chunks.append(
            ChunkSample(
                file_id=song.file_id,
                chunk_id=chunk_id,
                title=song.title,
                artist=song.artist,
                tokens=song.tokens[start:end],
                labels=song.labels[start:end],
            )
        )
        chunk_id += 1
        start = end
    return chunks


def chunk_songs(songs: Sequence[SongSample], max_seq_len: int) -> List[ChunkSample]:
    chunks: List[ChunkSample] = []
    for song in songs:
        chunks.extend(chunk_song(song, max_seq_len=max_seq_len))
    return chunks


def build_word_vocab(samples: Sequence[ChunkSample], min_freq: int = 1) -> Dict[str, int]:
    counter: Counter = Counter()
    for sample in samples:
        counter.update(sample.tokens)

    vocab = {PAD_TOKEN: 0, UNK_TOKEN: 1}
    for token, freq in counter.items():
        if freq >= min_freq and token not in vocab:
            vocab[token] = len(vocab)
    return vocab


def load_pretrained_word_resources(model_name: str) -> tuple[Any, torch.Tensor]:
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
    model = AutoModel.from_pretrained(model_name)
    embedding_weight = model.get_input_embeddings().weight.detach().cpu().clone()
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return tokenizer, embedding_weight


def build_pretrained_embedding_matrix(
    word2idx: Dict[str, int],
    pretrained_model_name: str,
    pad_token: str = PAD_TOKEN,
    unk_token: str = UNK_TOKEN,
) -> tuple[torch.Tensor, Any]:
    tokenizer, pretrained_weights = load_pretrained_word_resources(pretrained_model_name)
    matrix = torch.zeros((len(word2idx), pretrained_weights.size(1)), dtype=pretrained_weights.dtype)

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        raise ValueError(f"El tokenizer {pretrained_model_name} no tiene pad_token_id.")

    unk_token_id = tokenizer.unk_token_id
    if unk_token_id is None:
        raise ValueError(f"El tokenizer {pretrained_model_name} no tiene unk_token_id.")

    matrix[word2idx[pad_token]] = pretrained_weights[int(pad_token_id)]
    matrix[word2idx[unk_token]] = pretrained_weights[int(unk_token_id)]

    for token, idx in word2idx.items():
        if token in {pad_token, unk_token}:
            continue

        token_ids = tokenizer(token, add_special_tokens=False)["input_ids"]
        if token_ids:
            matrix[idx] = pretrained_weights[token_ids].mean(dim=0)
        else:
            matrix[idx] = pretrained_weights[int(unk_token_id)]

    return matrix, tokenizer


def build_label_vocab(samples: Sequence[SongSample]) -> Dict[str, int]:
    labels = sorted({label for sample in samples for label in sample.labels})
    vocab = {PAD_LABEL: 0}
    for label in labels:
        if label not in vocab:
            vocab[label] = len(vocab)
    return vocab


def invert_vocab(vocab: Dict[str, int]) -> Dict[int, str]:
    return {idx: token for token, idx in vocab.items()}


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def create_or_load_split(
    songs: Sequence[SongSample],
    split_path: str | Path,
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Dict[str, List[str]]:
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("train_ratio + val_ratio + test_ratio debe sumar 1.0")

    split_path = Path(split_path)
    if split_path.exists():
        split = load_json(split_path)
        required = {"train", "val", "test"}
        if not required.issubset(split.keys()):
            raise KeyError(f"El split existente en {split_path} no tiene train/val/test")
        return split

    file_ids = [song.file_id for song in songs]
    rng = random.Random(seed)
    rng.shuffle(file_ids)

    n_total = len(file_ids)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)
    n_test = n_total - n_train - n_val

    if min(n_train, n_val, n_test) <= 0:
        raise ValueError(
            f"Split inválido para {n_total} samples: train={n_train}, val={n_val}, test={n_test}. "
            "Ajusta ratios o usa más datos."
        )

    split = {
        "train": file_ids[:n_train],
        "val": file_ids[n_train : n_train + n_val],
        "test": file_ids[n_train + n_val :],
    }
    save_json(split, split_path)
    return split


def subset_songs_by_ids(songs: Sequence[SongSample], file_ids: Sequence[str]) -> List[SongSample]:
    id_set = set(file_ids)
    selected = [song for song in songs if song.file_id in id_set]
    if len(selected) != len(id_set):
        missing = sorted(id_set.difference({song.file_id for song in selected}))
        raise ValueError(f"Faltan samples del split: {missing[:10]}")
    return selected


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    batch["input_ids"] = batch["input_ids"].to(device)
    batch["label_ids"] = batch["label_ids"].to(device)
    batch["lengths"] = batch["lengths"].to(device)
    return batch


def decode_predictions(
    pred_ids: torch.Tensor | Sequence[Sequence[int]],
    gold_ids: torch.Tensor,
    lengths: torch.Tensor,
    idx2label: Dict[int, str],
    pad_label_id: int,
) -> Tuple[List[List[str]], List[List[str]]]:
    all_preds: List[List[str]] = []
    all_golds: List[List[str]] = []

    gold_ids = gold_ids.detach().cpu()
    lengths = lengths.detach().cpu()

    if isinstance(pred_ids, torch.Tensor):
        pred_sequences = pred_ids.detach().cpu().tolist()
    else:
        pred_sequences = [list(seq) for seq in pred_ids]

    for pred_seq, gold_seq, length in zip(pred_sequences, gold_ids, lengths):
        seq_len = int(length.item())
        pred_labels = []
        gold_labels = []
        for p, g in zip(pred_seq[:seq_len], gold_seq[:seq_len].tolist()):
            if g == pad_label_id:
                continue
            pred_labels.append(idx2label[p])
            gold_labels.append(idx2label[g])
        all_preds.append(pred_labels)
        all_golds.append(gold_labels)

    return all_preds, all_golds


def compute_token_accuracy(pred_seqs: Sequence[Sequence[str]], gold_seqs: Sequence[Sequence[str]]) -> float:
    total = 0
    correct = 0
    for pred_seq, gold_seq in zip(pred_seqs, gold_seqs):
        for pred_label, gold_label in zip(pred_seq, gold_seq):
            total += 1
            if pred_label == gold_label:
                correct += 1
    return correct / total if total > 0 else 0.0


def compute_metrics(pred_seqs: Sequence[Sequence[str]], gold_seqs: Sequence[Sequence[str]]) -> Dict[str, Any]:
    metrics: Dict[str, Any] = {
        "token_accuracy": compute_token_accuracy(pred_seqs, gold_seqs),
        "entity_precision": None,
        "entity_recall": None,
        "entity_f1": None,
        "classification_report": None,
    }

    try:
        from seqeval.metrics import classification_report, f1_score, precision_score, recall_score

        metrics["entity_precision"] = float(precision_score(gold_seqs, pred_seqs))
        metrics["entity_recall"] = float(recall_score(gold_seqs, pred_seqs))
        metrics["entity_f1"] = float(f1_score(gold_seqs, pred_seqs))
        metrics["classification_report"] = classification_report(gold_seqs, pred_seqs, digits=4)
    except Exception as exc:  # pragma: no cover - fallback intencional
        metrics["classification_report"] = (
            "seqeval no está disponible o falló. Instala 'seqeval' para obtener métricas entity-level. "
            f"Detalle: {exc}"
        )

    return metrics


def build_effective_number_class_weights(
    samples: Sequence[ChunkSample],
    label2idx: Dict[str, int],
    beta: float = 0.9999,
) -> torch.Tensor:
    label_counts = Counter()
    for sample in samples:
        label_counts.update(sample.labels)

    weights = torch.zeros(len(label2idx), dtype=torch.float32)
    non_pad_weights: List[float] = []

    for label, idx in label2idx.items():
        if label == PAD_LABEL:
            weights[idx] = 0.0
            continue

        count = max(int(label_counts.get(label, 0)), 1)
        effective_num = 1.0 - (beta ** count)
        weight = (1.0 - beta) / effective_num
        weights[idx] = float(weight)
        non_pad_weights.append(float(weight))

    if non_pad_weights:
        normalizer = sum(non_pad_weights) / len(non_pad_weights)
        if normalizer > 0:
            weights = weights / normalizer

    return weights


def save_checkpoint(state: Dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    torch.save(state, path)


def load_checkpoint(path: str | Path, map_location: Optional[str | torch.device] = None) -> Dict[str, Any]:
    return torch.load(path, map_location=map_location, weights_only=False)


def count_parameters(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
