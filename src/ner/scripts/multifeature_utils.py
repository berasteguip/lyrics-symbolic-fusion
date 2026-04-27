import gc
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset
from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer

try:
    from .utils import (
        PAD_LABEL,
        SongSample,
        compute_metrics,
        count_parameters,
        create_or_load_split,
        decode_predictions,
        ensure_dir,
        get_logger,
        invert_vocab,
        load_json,
        load_song_jsons,
        save_checkpoint,
        save_json,
        set_seed,
        subset_songs_by_ids,
    )
except ImportError:
    from utils import (
        PAD_LABEL,
        SongSample,
        compute_metrics,
        count_parameters,
        create_or_load_split,
        decode_predictions,
        ensure_dir,
        get_logger,
        invert_vocab,
        load_json,
        load_song_jsons,
        save_checkpoint,
        save_json,
        set_seed,
        subset_songs_by_ids,
    )


PAD_CHAR = "<PAD_CHAR>"
UNK_CHAR = "<UNK_CHAR>"
PAD_POS = "<PAD_POS>"


@dataclass
class FeatureSongSample:
    file_id: str
    title: str
    artist: str
    tokens: List[str]
    labels: List[str]
    pos_tags: List[str]


@dataclass
class FeatureChunkSample:
    file_id: str
    chunk_id: int
    title: str
    artist: str
    tokens: List[str]
    labels: List[str]
    pos_tags: List[str]


class POSTagger:
    def __init__(self, model_name: str, device: torch.device) -> None:
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModelForTokenClassification.from_pretrained(model_name)
        self.model.to(device)
        self.model.eval()
        self.device = device
        self.id2label = {int(k): v for k, v in self.model.config.id2label.items()}
        self.max_model_length = int(getattr(self.tokenizer, "model_max_length", 512) or 512)
        self.available_labels = set(self.id2label.values())

    def _fallback_pos_tag(self, token: str) -> str:
        if not token:
            return "X" if "X" in self.available_labels else "SYM"

        if all(ch.isdigit() for ch in token):
            return "NUM" if "NUM" in self.available_labels else "X"

        categories = [unicodedata.category(ch) for ch in token]
        if all(cat.startswith("P") for cat in categories):
            return "PUNCT" if "PUNCT" in self.available_labels else "SYM"

        if any(cat.startswith("S") for cat in categories):
            return "SYM" if "SYM" in self.available_labels else "X"

        return "X" if "X" in self.available_labels else "PROPN"

    @torch.no_grad()
    def tag_tokens(self, tokens: Sequence[str], max_words_per_batch: int = 128) -> List[str]:
        if not tokens:
            return []

        all_labels: List[str] = []
        start = 0

        while start < len(tokens):
            end = min(start + max_words_per_batch, len(tokens))
            encoded = None
            selected_word_ids = None

            while end > start:
                candidate = self.tokenizer(
                    list(tokens[start:end]),
                    is_split_into_words=True,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_model_length,
                )
                candidate_word_ids = candidate.word_ids(batch_index=0)
                covered_words = sorted({word_id for word_id in candidate_word_ids if word_id is not None})
                expected_len = end - start
                if len(covered_words) == expected_len and covered_words[-1] == expected_len - 1:
                    encoded = candidate
                    selected_word_ids = candidate_word_ids
                    break

                covered_count = len(covered_words)
                if covered_count <= 0:
                    end -= 1
                else:
                    new_end = start + covered_count
                    if new_end >= end:
                        end -= 1
                    else:
                        end = new_end

            if encoded is None:
                all_labels.append(self._fallback_pos_tag(str(tokens[start])))
                start += 1
                continue
            if selected_word_ids is None:
                raise RuntimeError("No se pudo recuperar la alineación de palabras del tokenizer POS.")

            encoded = {k: v.to(self.device) for k, v in encoded.items()}
            logits = self.model(**encoded).logits[0]
            pred_ids = torch.argmax(logits, dim=-1).detach().cpu().tolist()

            current_labels: List[str] = []
            seen_words = set()
            for pred_id, word_id in zip(pred_ids, selected_word_ids):
                if word_id is None or word_id in seen_words:
                    continue
                seen_words.add(word_id)
                current_labels.append(self.id2label[int(pred_id)])

            expected_len = end - start
            if len(current_labels) != expected_len:
                raise ValueError(
                    f"Etiquetado POS desalineado para [{start}:{end}]: "
                    f"{len(current_labels)} etiquetas vs {expected_len} tokens."
                )

            all_labels.extend(current_labels)
            start = end

        if len(all_labels) != len(tokens):
            raise ValueError(f"Etiquetado POS desalineado: {len(all_labels)} etiquetas vs {len(tokens)} tokens.")

        return all_labels


def annotate_songs_with_pos(
    songs: Sequence[SongSample],
    pos_model_name: str,
    cache_path: str | Path,
    device: torch.device,
    logger,
) -> List[FeatureSongSample]:
    cache_path = Path(cache_path)
    cache: Dict[str, List[str]] = {}
    if cache_path.exists():
        cached = load_json(cache_path)
        if isinstance(cached, dict):
            cache = {str(k): list(v) for k, v in cached.items()}

    missing = [song for song in songs if song.file_id not in cache or len(cache[song.file_id]) != len(song.tokens)]
    if missing:
        logger.info("Etiquetando POS con %s para %d canciones sin cache.", pos_model_name, len(missing))
        tagger = POSTagger(pos_model_name, device=device)
        for idx, song in enumerate(missing, start=1):
            cache[song.file_id] = tagger.tag_tokens(song.tokens)
            if idx % 100 == 0 or idx == len(missing):
                logger.info("POS cache %d/%d", idx, len(missing))
                save_json(cache, cache_path)
        save_json(cache, cache_path)
        del tagger
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    else:
        logger.info("POS cache ya disponible en %s", cache_path)

    annotated: List[FeatureSongSample] = []
    for song in songs:
        pos_tags = cache[song.file_id]
        if len(pos_tags) != len(song.tokens):
            raise ValueError(
                f"POS cache inconsistente para {song.file_id}: {len(pos_tags)} POS vs {len(song.tokens)} tokens."
            )
        annotated.append(
            FeatureSongSample(
                file_id=song.file_id,
                title=song.title,
                artist=song.artist,
                tokens=song.tokens,
                labels=song.labels,
                pos_tags=pos_tags,
            )
        )
    return annotated


def chunk_feature_song(song: FeatureSongSample, max_seq_len: int) -> List[FeatureChunkSample]:
    if max_seq_len <= 0:
        raise ValueError("max_seq_len debe ser > 0")

    chunks: List[FeatureChunkSample] = []
    total_len = len(song.tokens)
    chunk_id = 0
    start = 0

    while start < total_len:
        end = min(start + max_seq_len, total_len)

        if end < total_len:
            while end > start and song.labels[end].startswith("I-"):
                end -= 1

            if end == start:
                end = min(start + max_seq_len, total_len)

        chunks.append(
            FeatureChunkSample(
                file_id=song.file_id,
                chunk_id=chunk_id,
                title=song.title,
                artist=song.artist,
                tokens=song.tokens[start:end],
                labels=song.labels[start:end],
                pos_tags=song.pos_tags[start:end],
            )
        )
        chunk_id += 1
        start = end

    return chunks


def chunk_feature_songs(songs: Sequence[FeatureSongSample], max_seq_len: int) -> List[FeatureChunkSample]:
    chunks: List[FeatureChunkSample] = []
    for song in songs:
        chunks.extend(chunk_feature_song(song, max_seq_len=max_seq_len))
    return chunks


def build_char_vocab(samples: Sequence[FeatureChunkSample], min_freq: int = 1) -> Dict[str, int]:
    counter: Counter = Counter()
    for sample in samples:
        for token in sample.tokens:
            counter.update(token)

    vocab = {PAD_CHAR: 0, UNK_CHAR: 1}
    for char, freq in counter.items():
        if freq >= min_freq and char not in vocab:
            vocab[char] = len(vocab)
    return vocab


def build_pos_vocab(songs: Sequence[FeatureSongSample]) -> Dict[str, int]:
    pos_tags = sorted({tag for song in songs for tag in song.pos_tags})
    vocab = {PAD_POS: 0}
    for tag in pos_tags:
        if tag not in vocab:
            vocab[tag] = len(vocab)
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


def encode_words_with_tokenizer(tokens: Sequence[str], tokenizer: Any) -> List[int]:
    if not tokens:
        return []

    encoded = tokenizer(list(tokens), is_split_into_words=True, add_special_tokens=False)
    word_ids = encoded.word_ids()
    token_ids = encoded["input_ids"]

    first_subword_by_word: Dict[int, int] = {}
    for token_id, word_id in zip(token_ids, word_ids):
        if word_id is None or word_id in first_subword_by_word:
            continue
        first_subword_by_word[word_id] = int(token_id)

    unk_token_id = tokenizer.unk_token_id
    if unk_token_id is None:
        raise ValueError(f"El tokenizer {tokenizer.name_or_path} no define unk_token_id.")

    return [first_subword_by_word.get(i, int(unk_token_id)) for i in range(len(tokens))]


def build_pretrained_char_embedding_matrix(
    char2idx: Dict[str, int],
    pretrained_word_weights: torch.Tensor,
    tokenizer: Any,
) -> torch.Tensor:
    char_embedding_dim = pretrained_word_weights.size(1)
    matrix = torch.zeros(len(char2idx), char_embedding_dim, dtype=pretrained_word_weights.dtype)
    vocab = tokenizer.get_vocab()
    token_to_id = sorted(vocab.items(), key=lambda item: item[1])

    for char, idx in char2idx.items():
        if char == PAD_CHAR:
            continue

        matching_ids = []
        for token, token_id in token_to_id:
            normalized = token.replace("##", "")
            if char in normalized:
                matching_ids.append(token_id)

        if matching_ids:
            matrix[idx] = pretrained_word_weights[matching_ids].mean(dim=0)
        else:
            matrix[idx] = pretrained_word_weights.mean(dim=0)

    return matrix


def build_effective_number_class_weights(
    samples: Sequence[FeatureChunkSample],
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


class MultiFeatureNERDataset(Dataset):
    def __init__(
        self,
        samples: Sequence[FeatureChunkSample],
        word_tokenizer: Any,
        char2idx: Dict[str, int],
        pos2idx: Dict[str, int],
        label2idx: Dict[str, int],
    ) -> None:
        self.samples = list(samples)
        self.word_tokenizer = word_tokenizer
        self.char2idx = char2idx
        self.pos2idx = pos2idx
        self.label2idx = label2idx
        self.encoded: List[Dict[str, Any]] = []

        for sample in self.samples:
            word_ids = encode_words_with_tokenizer(sample.tokens, word_tokenizer)
            char_ids = [
                [char2idx.get(char, char2idx[UNK_CHAR]) for char in token] or [char2idx[UNK_CHAR]]
                for token in sample.tokens
            ]
            pos_ids = [self.pos2idx[tag] for tag in sample.pos_tags]
            label_ids = [self.label2idx[label] for label in sample.labels]

            if not (len(word_ids) == len(char_ids) == len(pos_ids) == len(label_ids)):
                raise ValueError(
                    f"Longitud inconsistente en {sample.file_id} chunk {sample.chunk_id}: "
                    f"words={len(word_ids)} chars={len(char_ids)} pos={len(pos_ids)} labels={len(label_ids)}."
                )

            self.encoded.append(
                {
                    "file_id": sample.file_id,
                    "chunk_id": sample.chunk_id,
                    "title": sample.title,
                    "artist": sample.artist,
                    "tokens": sample.tokens,
                    "labels": sample.labels,
                    "pos_tags": sample.pos_tags,
                    "word_ids": word_ids,
                    "char_ids": char_ids,
                    "pos_ids": pos_ids,
                    "label_ids": label_ids,
                }
            )

    def __len__(self) -> int:
        return len(self.encoded)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.encoded[idx]


class MultiFeatureNERCollator:
    def __init__(self, pad_word_id: int, pad_char_id: int, pad_pos_id: int, pad_label_id: int):
        self.pad_word_id = pad_word_id
        self.pad_char_id = pad_char_id
        self.pad_pos_id = pad_pos_id
        self.pad_label_id = pad_label_id

    def __call__(self, batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        lengths = torch.tensor([len(item["word_ids"]) for item in batch], dtype=torch.long)
        max_len = int(lengths.max().item()) if len(lengths) > 0 else 0
        max_word_len = max(
            (len(chars) for item in batch for chars in item["char_ids"]),
            default=1,
        )

        word_ids = torch.full((len(batch), max_len), self.pad_word_id, dtype=torch.long)
        pos_ids = torch.full((len(batch), max_len), self.pad_pos_id, dtype=torch.long)
        label_ids = torch.full((len(batch), max_len), self.pad_label_id, dtype=torch.long)
        char_ids = torch.full((len(batch), max_len, max_word_len), self.pad_char_id, dtype=torch.long)

        tokens = []
        labels = []
        pos_tags = []
        file_ids = []
        chunk_ids = []
        titles = []
        artists = []

        for i, item in enumerate(batch):
            seq_len = len(item["word_ids"])
            word_ids[i, :seq_len] = torch.tensor(item["word_ids"], dtype=torch.long)
            pos_ids[i, :seq_len] = torch.tensor(item["pos_ids"], dtype=torch.long)
            label_ids[i, :seq_len] = torch.tensor(item["label_ids"], dtype=torch.long)

            for j, char_seq in enumerate(item["char_ids"]):
                char_ids[i, j, : len(char_seq)] = torch.tensor(char_seq, dtype=torch.long)

            tokens.append(item["tokens"])
            labels.append(item["labels"])
            pos_tags.append(item["pos_tags"])
            file_ids.append(item["file_id"])
            chunk_ids.append(item["chunk_id"])
            titles.append(item["title"])
            artists.append(item["artist"])

        return {
            "word_ids": word_ids,
            "char_ids": char_ids,
            "pos_ids": pos_ids,
            "label_ids": label_ids,
            "lengths": lengths,
            "tokens": tokens,
            "labels": labels,
            "pos_tags": pos_tags,
            "file_ids": file_ids,
            "chunk_ids": chunk_ids,
            "titles": titles,
            "artists": artists,
        }


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    batch["word_ids"] = batch["word_ids"].to(device)
    batch["char_ids"] = batch["char_ids"].to(device)
    batch["pos_ids"] = batch["pos_ids"].to(device)
    batch["label_ids"] = batch["label_ids"].to(device)
    batch["lengths"] = batch["lengths"].to(device)
    return batch
