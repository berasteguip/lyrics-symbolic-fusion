# Multimodal Music Emotion Analysis and Alert Generation

This repository contains an academic multimodal pipeline built on top of the MVEmo dataset. The project combines symbolic music processing, lyric-based named entity recognition, and LLM-based reasoning to move from raw song metadata to structured alerts. The main research goal is to test whether complementary signals from MIDI structure and song lyrics can be fused into a higher-level interpretation layer. In practice, the repository is organized as a sequence of preprocessing, model training, evaluation, and inference modules. The codebase therefore works both as a set of independent experiments and as an end-to-end prototype.

Pipeline summary: `dataset preprocessing -> sentiment from MIDI -> NER from lyrics -> alert generation`

## Project Overview

The repository studies emotion understanding in music from two different but complementary sources:

- symbolic musical structure, represented as MIDI-derived global features and local note tokens
- lyrics, represented as BIO-tagged token sequences for named entity recognition

The project is divided into three main modeling blocks:

1. A symbolic sentiment analysis module that predicts valence and arousal from MIDI files.
2. A lyric NER module that identifies entities from tokenized song text.
3. An alert generation layer that combines the previous outputs and prompts a generative model to emit a structured JSON alert.

The overall design is intentionally modular: each block can be trained and evaluated on its own, and the `alert_generation` package serves as the integration layer.

## Repository Structure

```text
.
├── src/
│   ├── preprocess_data.py
│   ├── config.py
│   ├── sa/
│   ├── ner/
│   ├── alert_generation/
│   └── image/
├── models/
├── predictions/
├── notebooks/
├── requirements.txt
└── .env.example
```

- `src/`: main source code for preprocessing, symbolic sentiment analysis, lyric NER, alert generation, and optional audio/image utilities.
- `models/`: saved checkpoints for the symbolic sentiment analysis block.
- `src/ner/models/`: saved checkpoints for the lyric NER block.
- `predictions/`: example prediction artifacts, including cached POS tags and lyric BIO-style outputs.
- `notebooks/`: exploratory and experimental notebooks used during data analysis and prototyping.
- `requirements.txt`: Python dependencies currently tracked by the repository.
- `.env.example`: template for the environment variables needed by the alert generation layer.

## Data and Labels

The code expects the MVEmo dataset to be available outside the repository, under a `workdata` directory parallel to the workspace. The main index file used by the code is:

- `$HOME/workdata/datasets/MVEmo/mvemo_dataset.jsonl`

From the codebase, the dataset is used through three main input sources:

- symbolic music files (`music_symbolic_file_name`), used by the sentiment analysis module
- lyric files (`lyrics_file_name`), used by the NER module
- optional audio / YouTube metadata, used by the auxiliary audio branch

The preprocessing stage converts MVEmo emotion categories into a valence-arousal representation and then into quadrant labels:

| Valence | Arousal | Quadrant label | Interpretation |
| --- | --- | --- | --- |
| 0 | 0 | 0 | negative, low arousal |
| 0 | 1 | 1 | negative, high arousal |
| 1 | 0 | 2 | positive, low arousal |
| 1 | 1 | 3 | positive, high arousal |

In the current implementation, emotion labels such as `excited`, `calm`, `angry`, or `sad` are mapped to these binary valence/arousal targets inside `src/preprocess_data.py`.

## Methodology

### 1. Dataset preprocessing

The preprocessing script reads the MVEmo index, normalizes metadata fields, removes invalid or incomplete samples, derives valence/arousal/quadrant labels, and exports cleaned train/test metadata CSV files. It also validates MIDI files by checking that they are readable and contain a minimum number of non-drum notes.

### 2. Symbolic sentiment analysis

The symbolic sentiment model uses two levels of representation:

- global MIDI descriptors, such as tempo bin, time signature, number of instruments, note density, drums, tonality, and modality
- local note tokens encoded as `(bar, position, duration, pitch_class, octave, velocity)`

These local tokens are embedded, processed with an LSTM, pooled with one of several strategies, and concatenated with the global descriptors before a multilayer classifier predicts two binary targets: valence and arousal.

### 3. Lyric NER

The NER subsystem follows a BIO tagging setup and includes two modeling families:

- a baseline BiLSTM-CRF tagger over token sequences
- an enhanced multi-input BiLSTM-CRF that combines pretrained word embeddings, character-level CNN features, POS tags, and CRF decoding

This design allows the project to compare a classical sequence tagger against a richer feature-based architecture better suited for lyric text.

### 4. Alert generation

The alert generation layer orchestrates the symbolic sentiment and NER outputs, then builds a constrained prompt for Gemini. The LLM is asked to return a compact JSON object containing an `alert_type`, `headline`, `body`, and `confidence`, using only the structured evidence extracted upstream.

## Source Code Guide

### `src/preprocess_data.py`

**Goal.** Clean MVEmo metadata, derive valence/arousal/quadrant labels, create train/test splits, and discard invalid MIDI files.

**Architecture.** Deterministic pandas-based preprocessing plus MIDI validation and split export.

**Scripts.**

- `src/preprocess_data.py`: builds cleaned metadata splits and prepares the symbolic-data inputs.

### `src/sa`

**Goal.** Predict valence and arousal from symbolic music.

**Architecture.** Handcrafted global MIDI features plus local note-token embeddings, followed by an LSTM encoder, pooling layer, and MLP classifier for two binary outputs.

**Scripts.**

- `src/sa/config.py`: centralizes dataset, tokenized split, audio artifact, and checkpoint paths.
- `src/sa/tokenizer.py`: converts MIDI files into global descriptors and local note tokens.
- `src/sa/embedings.py`: embeds 6-field note tokens into dense vectors.
- `src/sa/dataset.py`: loads tokenized splits and creates padded PyTorch batches.
- `src/sa/model.py`: defines the LSTM classifier with last, mean, or attention pooling.
- `src/sa/train.py`: implements training, validation, weighted loss, and prediction helpers.
- `src/sa/main_tokenizer.py`: creates train/val/test tokenized splits from cleaned metadata.
- `src/sa/main_train.py`: orchestrates oversampling, training, and checkpoint saving.
- `src/sa/evaluate.py`: evaluates the trained SA model and reports binary and joint metrics.
- `src/sa/utils.py`: provides MIDI loading and inspection helpers.

### `src/ner`

**Goal.** Extract named entities from lyrics in BIO format.

**Architecture.** Two taggers are implemented: a baseline BiLSTM-CRF and an enhanced multi-input BiLSTM-CRF with pretrained word embeddings, char-CNN features, POS tags, and CRF decoding.

**Scripts.**

- `src/ner/scripts/models.py`: baseline BiLSTM-CRF tagger.
- `src/ner/scripts/train.py`: trains the baseline NER model.
- `src/ner/scripts/evaluate.py`: evaluates the baseline checkpoint and can save predictions.
- `src/ner/scripts/utils.py`: shared data loading, chunking, vocabularies, metrics, checkpoints, and logging.
- `src/ner/scripts/models_multifeature.py`: enhanced multi-input BiLSTM-CRF model.
- `src/ner/scripts/multifeature_utils.py`: POS tagging, feature datasets, char/POS vocabularies, and multi-feature helpers.
- `src/ner/scripts/train_multifeature.py`: trains the enhanced NER model.
- `src/ner/scripts/evaluate_multifeature.py`: evaluates the enhanced NER model.
- `src/ner/scripts/predict_txt_to_bio.py`: runs inference on raw lyric `.txt` files and exports BIO-style JSON.
- `src/ner/models/`: stores trained NER checkpoints.
- `src/ner/lyrics/`: contains example lyrics for testing and inference.

### `src/alert_generation`

**Goal.** Fuse symbolic sentiment and lyric entities into a structured alert.

**Architecture.** Orchestration layer that runs both predictors and prompts Gemini to emit constrained JSON alerts.

**Scripts.**

- `src/alert_generation/inference.py`: end-to-end alert generation entrypoint.
- `src/alert_generation/sa_infer.py`: loads the SA model and predicts valence/arousal from MIDI.
- `src/alert_generation/ner_infer.py`: converts lyric-level NER predictions into aggregated entities.
- `src/alert_generation/llm_service.py`: builds the prompt, reads `GENAI_API_KEY`, and calls the generative model.

### `src/image`

**Goal.** Support the optional audio/spectrogram branch.

**Architecture.** Utilities for YouTube audio download, WAV conversion, spectrogram generation, and future image/audio modeling experiments.

**Scripts.**

- `src/image/youtube.py`: downloads audio, creates spectrograms, and logs processing status.
- `src/image/model.py`: placeholder for an image-based model module.

### `src/config.py`

**Goal.** Expose shared dataset root paths outside `src/sa`.

**Architecture.** Minimal path configuration module.

**Scripts.**

- `src/config.py`: points to the MVEmo dataset root and index file.

## Environment Setup

The repository assumes the following layout:

```text
$HOME/
├── workspace/
│   └── final-project-nlp-dl-milky_way
└── workdata/
    ├── datasets/
    │   └── MVEmo/
    │       ├── mvemo_dataset.jsonl
    │       ├── lyrics/
    │       ├── music/
    │       └── imgs/
    └── data/
        ├── train/
        ├── test/
        ├── tokenized/
        └── audio/
```

Recommended setup from the repository root:

```bash
uv venv .venv
source .venv/bin/activate
uv pip install -r requirements.txt --index-url https://download.pytorch.org/whl/cu118
```

Additional packages currently needed by the NER scripts:

```bash
uv pip install tensorboard torchcrf seqeval
```

Environment variables:

```bash
cp .env.example .env
```

Then add your key:

```bash
GENAI_API_KEY=your_api_key_here
```

Notes:

- `uv` is available in the target environment and works well for this project.
- The alert generation layer requires a valid Gemini / Google GenAI key.
- The audio branch requires `ffmpeg` to be available in `PATH`.
- The training scripts currently default to specific CUDA device indices (`cuda:3` and `cuda:6` in several files), so they may need small local adjustments on a different machine.

## How to Reproduce

All commands below are intended to be run from the repository root after activating `.venv`.

### 1. Prepare cleaned metadata

```bash
python -m src.preprocess_data
```

This step reads MVEmo metadata, creates valence/arousal/quadrant labels, exports cleaned train/test CSV files, and removes invalid MIDI samples.

### 2. Train and evaluate symbolic sentiment analysis

```bash
python -m src.sa.main_tokenizer
python -m src.sa.main_train
python -m src.sa.evaluate
```

This pipeline tokenizes MIDI files, trains the symbolic LSTM model, saves the best checkpoint to `models/best_model.pt`, and prints test metrics.

### 3. Train lyric NER models

```bash
python src/ner/scripts/train.py
python src/ner/scripts/train_multifeature.py
```

These scripts train the baseline and the enhanced multi-feature NER models, respectively. They generate their own split files, TensorBoard logs, checkpoints, and evaluation summaries under their run directories.

### 4. Run lyric inference on raw text

```bash
python src/ner/scripts/predict_txt_to_bio.py \
  --input_path src/ner/lyrics/Mockingbird.txt \
  --checkpoint src/ner/models/best_ner.pt
```

This converts a raw lyric `.txt` file into a BIO-style JSON prediction.

### 5. Train image model
```bash
python -m src.image.youtube
python -m src.image.dataset --max-width 15000 --num-workers 6
python -m src.image.train --epochs 20
python -m src.image.evaluate
```

### 6. Run experimental end-to-end alert generation

```bash
python src/alert_generation/inference.py
```

This stage documents the intended integration path for combining SA outputs, lyric entities, and Gemini prompting. In the current repository snapshot, it should be treated as an experimental integration script rather than a fully closed reproduction step.

## Results

### Quantitative snapshot

The symbolic sentiment analysis module was evaluated locally from the repository root with:

```bash
./.venv/bin/python -m src.sa.generate_report_assets
```

Observed metrics:

| Component | Variant | Main metrics | Evidence |
| --- | --- | --- | --- |
| Symbolic sentiment analysis | `SymbolicMusicLSTM` on tokenized MIDI | test loss `0.6059`, valence accuracy `0.7083`, arousal accuracy `0.7207`, joint accuracy `0.6331`, mean macro-F1 `0.5381` | local run of `src.sa.generate_report_assets`; detailed section in `docs/sa_results.md` |
| Lyric NER | BiLSTM-CRF | token accuracy `0.86`, entity F1 `0.6482` | checkpoint filename `bilstm_crf_acc_86_f1_06482.pt` |
| Lyric NER | BiLSTM-CRF + pretrained embeddings + focal loss | token accuracy `0.87`, entity F1 `0.6593` | checkpoint filename `bilstm_crf_pretrained_emb_focal_loss_acc_87_f1_06593.pt` |
| Lyric NER | multi-feature BiLSTM-CRF | token accuracy `0.88`, entity F1 `0.6990` | checkpoint filename `bilstmCNNCRF_acc88_f1_0699.pt` |

The repository also includes example prediction artifacts such as `predictions/Mockingbird.json` and `predictions/pos_cache_inference.json`.

For a fuller symbolic sentiment analysis write-up in English, including interpretation, class-wise tables, confusion matrices, and joint-distribution plots, see `docs/sa_results.md`.

### Example alert JSON

The LLM layer is designed to return JSON in the following format:

```json
{
  "alert_type": "emotional_distress",
  "headline": "Emotional strain in a personal narrative",
  "body": "Negative emotional cues and person-focused references suggest a strained intimate context rather than a concrete public event.",
  "confidence": "medium"
}
```

This example is representative of the expected output schema defined in `src/alert_generation/llm_service.py`.

## Limitations and Future Work

- Several paths are hard-coded around a `workspace` / `workdata` layout, which reduces portability.
- GPU selection is partially hard-coded in the training and evaluation scripts.
- The NER workflow currently depends on extra packages (`tensorboard`, `torchcrf`, `seqeval`) that are not yet pinned in `requirements.txt`.
- The alert generation layer has the intended orchestration structure, but parts of the NER inference bridge are still scaffold-level and would benefit from a fully integrated prediction path.
- The repository stores model checkpoints but not all final evaluation reports, so some results must be reconstructed from saved artifacts or rerun locally.

## Authors / Credits
- Contributors:
      - Antonio de Benito Represa
      - Pablo Berástegui Magallón
      - Santiago Córdoba Artieda
      - Diego Esteve Seivane
- Developed as part of the `ICAI-IMAT-NLP1` final project repository `final-project-nlp-dl-milky_way`.
- Dataset: MVEmo.
- Main libraries and tools: PyTorch, Transformers, miditoolkit, librosa, yt-dlp, and Google GenAI.
