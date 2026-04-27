from __future__ import annotations

import argparse
import json
import logging
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import librosa
import matplotlib.pyplot as plt
import numpy as np
from yt_dlp import YoutubeDL

from src.sa.config import (
    AUDIO_DATA_ROOT,
    AUDIO_LOG_PATH,
    AUDIO_MANIFEST_PATH,
    AUDIO_SPECTROGRAM_DIR,
    AUDIO_WAV_DIR,
    INDEX_PATH,
    audio_spectrogram_path,
    audio_wav_path,
)


LOGGER_NAME = "audio_pipeline"
INVALID_AUDIO_VALUES = {"", "Download from Youtube ID", "[]"}
DEFAULT_WORKERS = 1
DEFAULT_SLEEP_MIN_SECONDS = 3.0
DEFAULT_SLEEP_MAX_SECONDS = 8.0
DEFAULT_ANTI_BOT_RETRIES = 4
DEFAULT_ANTI_BOT_BACKOFF_SECONDS = 60.0
ANTI_BOT_PATTERNS = (
    "sign in to confirm you",
    "not a bot",
    "cookies-from-browser",
)


@dataclass(frozen=True)
class AudioJob:
    dataset_id: int
    youtube_id: str
    url: str
    wav_path: Path
    spectrogram_path: Path

    @property
    def stem(self) -> str:
        return self.wav_path.stem


@dataclass(frozen=True)
class JobResult:
    dataset_id: int
    youtube_id: str
    wav_path: str
    spectrogram_path: str
    status: str
    failed_step: str | None
    error: str | None
    attempts: int
    processed_at: str


def ensure_audio_dirs() -> None:
    for directory in (
        AUDIO_DATA_ROOT,
        AUDIO_WAV_DIR,
        AUDIO_SPECTROGRAM_DIR,
        AUDIO_MANIFEST_PATH.parent,
        AUDIO_LOG_PATH.parent,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def configure_logger() -> logging.Logger:
    ensure_audio_dirs()

    logger = logging.getLogger(LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    file_handler = logging.FileHandler(AUDIO_LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(formatter)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_text(value: object) -> str | None:
    if value is None:
        return None

    normalized = str(value).strip()
    if normalized in INVALID_AUDIO_VALUES:
        return None

    return normalized


def _build_youtube_url(youtube_id: str) -> str:
    return f"https://www.youtube.com/watch?v={youtube_id}"


def load_samples(index_path: Path = INDEX_PATH) -> list[dict[str, Any]]:
    samples: list[dict[str, Any]] = []

    with index_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            samples.append(json.loads(stripped))

    return samples


def build_jobs_from_index(
    index_path: Path = INDEX_PATH,
    dataset_ids: set[int] | None = None,
    limit: int | None = None,
) -> list[AudioJob]:
    jobs: list[AudioJob] = []

    for sample in load_samples(index_path):
        dataset_id = sample.get("id")
        youtube_id = _normalize_text(sample.get("youtube_id"))

        if dataset_id is None or youtube_id is None:
            continue

        try:
            dataset_id = int(dataset_id)
        except (TypeError, ValueError):
            continue

        if dataset_ids is not None and dataset_id not in dataset_ids:
            continue

        jobs.append(
            AudioJob(
                dataset_id=dataset_id,
                youtube_id=youtube_id,
                url=_build_youtube_url(youtube_id),
                wav_path=audio_wav_path(dataset_id, youtube_id),
                spectrogram_path=audio_spectrogram_path(dataset_id, youtube_id),
            )
        )

        if limit is not None and len(jobs) >= limit:
            break

    return jobs


def get_paths(directory: str | Path, extension: str = ".wav") -> list[str]:
    directory_path = Path(directory)
    if not directory_path.exists():
        return []

    return sorted(
        str(path)
        for path in directory_path.iterdir()
        if path.is_file() and path.suffix == extension
    )


def load_manifest_index(
    manifest_path: Path = AUDIO_MANIFEST_PATH,
) -> dict[int, dict[str, Any]]:
    if not manifest_path.exists():
        return {}

    latest_records: dict[int, dict[str, Any]] = {}
    with manifest_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            stripped = raw_line.strip()
            if not stripped:
                continue

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError:
                continue

            dataset_id = record.get("dataset_id")
            if dataset_id is None:
                continue

            try:
                latest_records[int(dataset_id)] = record
            except (TypeError, ValueError):
                continue

    return latest_records


def append_manifest_record(
    record: dict[str, Any],
    manifest_path: Path = AUDIO_MANIFEST_PATH,
) -> None:
    ensure_audio_dirs()
    with manifest_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def should_skip_job(
    job: AudioJob,
    latest_record: dict[str, Any] | None,
    overwrite: bool = False,
) -> bool:
    if overwrite or latest_record is None:
        return False

    return (
        latest_record.get("status") == "success"
        and job.wav_path.exists()
        and job.spectrogram_path.exists()
    )


def _sleep_with_jitter(min_seconds: float, max_seconds: float) -> None:
    lower = max(0.0, min_seconds)
    upper = max(lower, max_seconds)
    if upper <= 0:
        return

    time.sleep(random.uniform(lower, upper))


def _is_antibot_error(exc: Exception) -> bool:
    message = str(exc).lower()
    return all(pattern in message for pattern in ANTI_BOT_PATTERNS[:2]) or (
        ANTI_BOT_PATTERNS[2] in message
    )


def _download_audio(
    job: AudioJob,
    sleep_min_seconds: float,
    sleep_max_seconds: float,
    anti_bot_retries: int,
    anti_bot_backoff_seconds: float,
) -> None:
    if job.wav_path.exists():
        return

    job.wav_path.parent.mkdir(parents=True, exist_ok=True)

    attempts = max(1, anti_bot_retries)

    for attempt in range(1, attempts + 1):
        _sleep_with_jitter(sleep_min_seconds, sleep_max_seconds)

        ydl_opts = {
            "format": "bestaudio/best",
            "outtmpl": str(job.wav_path.parent / f"{job.stem}.%(ext)s"),
            "noplaylist": True,
            "quiet": True,
            "no_warnings": True,
            "postprocessors": [
                {
                    "key": "FFmpegExtractAudio",
                    "preferredcodec": "wav",
                    "preferredquality": "192",
                }
            ],
        }

        try:
            with YoutubeDL(ydl_opts) as ydl:
                ydl.download([job.url])

            if not job.wav_path.exists():
                raise FileNotFoundError(f"WAV file was not created: {job.wav_path}")

            return
        except Exception as exc:
            if not _is_antibot_error(exc) or attempt >= attempts:
                raise

            backoff_seconds = anti_bot_backoff_seconds * (2 ** (attempt - 1))
            _sleep_with_jitter(backoff_seconds, backoff_seconds * 1.25)


def get_spectrogram(audio_path: str | Path) -> np.ndarray:
    y, _ = librosa.load(audio_path, sr=None, mono=True)
    spectrogram = librosa.stft(y)
    return librosa.amplitude_to_db(np.abs(spectrogram), ref=np.max)


def _normalize_spectrogram(spectrogram_db: np.ndarray) -> np.ndarray:
    min_value = float(np.min(spectrogram_db))
    max_value = float(np.max(spectrogram_db))

    if np.isclose(max_value, min_value):
        return np.zeros_like(spectrogram_db, dtype=np.uint8)

    normalized = (spectrogram_db - min_value) / (max_value - min_value)
    return (normalized * 255).astype(np.uint8)


def save_spectrogram_png(
    spectrogram_db: np.ndarray,
    output_path: str | Path,
) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    spectrogram_image = _normalize_spectrogram(spectrogram_db)
    plt.imsave(output, spectrogram_image, cmap="gray", origin="lower", format="png")


def get_spectrogram_img(audio_path: str | Path, output_path: str | Path) -> None:
    spectrogram_db = get_spectrogram(audio_path)
    save_spectrogram_png(spectrogram_db, output_path)


def process_job(
    job: AudioJob,
    attempts: int,
    overwrite: bool = False,
    sleep_min_seconds: float = DEFAULT_SLEEP_MIN_SECONDS,
    sleep_max_seconds: float = DEFAULT_SLEEP_MAX_SECONDS,
    anti_bot_retries: int = DEFAULT_ANTI_BOT_RETRIES,
    anti_bot_backoff_seconds: float = DEFAULT_ANTI_BOT_BACKOFF_SECONDS,
) -> JobResult:
    processed_at = _utc_now()

    try:
        if overwrite and job.wav_path.exists():
            job.wav_path.unlink()
        _download_audio(
            job,
            sleep_min_seconds=sleep_min_seconds,
            sleep_max_seconds=sleep_max_seconds,
            anti_bot_retries=anti_bot_retries,
            anti_bot_backoff_seconds=anti_bot_backoff_seconds,
        )
    except Exception as exc:
        if not job.spectrogram_path.exists() and job.wav_path.exists():
            try:
                job.wav_path.unlink()
            except OSError:
                pass

        return JobResult(
            dataset_id=job.dataset_id,
            youtube_id=job.youtube_id,
            wav_path=str(job.wav_path),
            spectrogram_path=str(job.spectrogram_path),
            status="failed",
            failed_step="download",
            error=str(exc),
            attempts=attempts,
            processed_at=processed_at,
        )

    try:
        if overwrite and job.spectrogram_path.exists():
            job.spectrogram_path.unlink()

        if overwrite or not job.spectrogram_path.exists():
            get_spectrogram_img(job.wav_path, job.spectrogram_path)
    except Exception as exc:
        if job.spectrogram_path.exists():
            try:
                job.spectrogram_path.unlink()
            except OSError:
                pass

        return JobResult(
            dataset_id=job.dataset_id,
            youtube_id=job.youtube_id,
            wav_path=str(job.wav_path),
            spectrogram_path=str(job.spectrogram_path),
            status="failed",
            failed_step="spectrogram",
            error=str(exc),
            attempts=attempts,
            processed_at=processed_at,
        )

    return JobResult(
        dataset_id=job.dataset_id,
        youtube_id=job.youtube_id,
        wav_path=str(job.wav_path),
        spectrogram_path=str(job.spectrogram_path),
        status="success",
        failed_step=None,
        error=None,
        attempts=attempts,
        processed_at=processed_at,
    )


def _result_to_manifest_record(result: JobResult) -> dict[str, Any]:
    return {
        "dataset_id": result.dataset_id,
        "youtube_id": result.youtube_id,
        "wav_path": result.wav_path,
        "spectrogram_path": result.spectrogram_path,
        "status": result.status,
        "failed_step": result.failed_step,
        "error": result.error,
        "attempts": result.attempts,
        "processed_at": result.processed_at,
    }


def _job_attempts(
    job: AudioJob,
    manifest_index: dict[int, dict[str, Any]],
) -> int:
    latest_record = manifest_index.get(job.dataset_id)
    if latest_record is None:
        return 1

    previous_attempts = latest_record.get("attempts", 0)
    try:
        return int(previous_attempts) + 1
    except (TypeError, ValueError):
        return 1


def _log_result(logger: logging.Logger, result: JobResult) -> None:
    if result.status == "success":
        logger.info(
            "Processed sample %s (%s) -> %s | %s",
            result.dataset_id,
            result.youtube_id,
            result.wav_path,
            result.spectrogram_path,
        )
        return

    logger.error(
        "Failed sample %s (%s) at step '%s': %s",
        result.dataset_id,
        result.youtube_id,
        result.failed_step,
        result.error,
    )


def run_pipeline(
    jobs: Iterable[AudioJob],
    workers: int = DEFAULT_WORKERS,
    overwrite: bool = False,
    sleep_min_seconds: float = DEFAULT_SLEEP_MIN_SECONDS,
    sleep_max_seconds: float = DEFAULT_SLEEP_MAX_SECONDS,
    anti_bot_retries: int = DEFAULT_ANTI_BOT_RETRIES,
    anti_bot_backoff_seconds: float = DEFAULT_ANTI_BOT_BACKOFF_SECONDS,
) -> dict[str, int]:
    ensure_audio_dirs()
    logger = configure_logger()
    manifest_index = load_manifest_index()

    pending_jobs: list[tuple[AudioJob, int]] = []
    skipped = 0

    for job in jobs:
        latest_record = manifest_index.get(job.dataset_id)
        if should_skip_job(job, latest_record, overwrite=overwrite):
            skipped += 1
            logger.info(
                "Skipping sample %s (%s): manifest already marked success and files exist.",
                job.dataset_id,
                job.youtube_id,
            )
            continue

        pending_jobs.append((job, _job_attempts(job, manifest_index)))

    if not pending_jobs:
        logger.info("No pending jobs found under %s", AUDIO_DATA_ROOT)
        return {"success": 0, "failed": 0, "skipped": skipped}

    logger.info(
        (
            "Starting audio pipeline with %s pending jobs, workers=%s, "
            "overwrite=%s, sleep_range=(%.1fs, %.1fs), anti_bot_retries=%s, "
            "anti_bot_backoff=%.1fs"
        ),
        len(pending_jobs),
        workers,
        overwrite,
        sleep_min_seconds,
        sleep_max_seconds,
        anti_bot_retries,
        anti_bot_backoff_seconds,
    )

    success_count = 0
    failed_count = 0

    if workers <= 1:
        for job, attempts in pending_jobs:
            result = process_job(
                job,
                attempts=attempts,
                overwrite=overwrite,
                sleep_min_seconds=sleep_min_seconds,
                sleep_max_seconds=sleep_max_seconds,
                anti_bot_retries=anti_bot_retries,
                anti_bot_backoff_seconds=anti_bot_backoff_seconds,
            )
            append_manifest_record(_result_to_manifest_record(result))
            _log_result(logger, result)
            if result.status == "success":
                success_count += 1
            else:
                failed_count += 1
    else:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            future_to_job = {
                executor.submit(
                    process_job,
                    job,
                    attempts,
                    overwrite,
                    sleep_min_seconds,
                    sleep_max_seconds,
                    anti_bot_retries,
                    anti_bot_backoff_seconds,
                ): (job, attempts)
                for job, attempts in pending_jobs
            }

            for future in as_completed(future_to_job):
                job, attempts = future_to_job[future]

                try:
                    result = future.result()
                except Exception as exc:
                    result = JobResult(
                        dataset_id=job.dataset_id,
                        youtube_id=job.youtube_id,
                        wav_path=str(job.wav_path),
                        spectrogram_path=str(job.spectrogram_path),
                        status="failed",
                        failed_step="worker",
                        error=str(exc),
                        attempts=attempts,
                        processed_at=_utc_now(),
                    )

                append_manifest_record(_result_to_manifest_record(result))
                _log_result(logger, result)
                if result.status == "success":
                    success_count += 1
                else:
                    failed_count += 1

    logger.info(
        "Audio pipeline finished: success=%s failed=%s skipped=%s",
        success_count,
        failed_count,
        skipped,
    )
    return {"success": success_count, "failed": failed_count, "skipped": skipped}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download YouTube audio and generate spectrogram PNGs."
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Process only the first N valid jobs from the index.",
    )
    parser.add_argument(
        "--dataset-id",
        type=int,
        action="append",
        default=None,
        help="Process a specific dataset id. Repeat to process multiple ids.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_WORKERS,
        help=f"Number of worker processes to use. Default: {DEFAULT_WORKERS}.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate WAV and PNG files even if they already exist.",
    )
    parser.add_argument(
        "--sleep-min-seconds",
        type=float,
        default=DEFAULT_SLEEP_MIN_SECONDS,
        help=(
            "Minimum random delay before each YouTube download attempt. "
            f"Default: {DEFAULT_SLEEP_MIN_SECONDS}."
        ),
    )
    parser.add_argument(
        "--sleep-max-seconds",
        type=float,
        default=DEFAULT_SLEEP_MAX_SECONDS,
        help=(
            "Maximum random delay before each YouTube download attempt. "
            f"Default: {DEFAULT_SLEEP_MAX_SECONDS}."
        ),
    )
    parser.add_argument(
        "--anti-bot-retries",
        type=int,
        default=DEFAULT_ANTI_BOT_RETRIES,
        help=(
            "Number of retries when YouTube returns the anti-bot challenge. "
            f"Default: {DEFAULT_ANTI_BOT_RETRIES}."
        ),
    )
    parser.add_argument(
        "--anti-bot-backoff-seconds",
        type=float,
        default=DEFAULT_ANTI_BOT_BACKOFF_SECONDS,
        help=(
            "Base backoff after an anti-bot error; each retry doubles it. "
            f"Default: {DEFAULT_ANTI_BOT_BACKOFF_SECONDS}."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_ids = set(args.dataset_id) if args.dataset_id else None
    jobs = build_jobs_from_index(dataset_ids=dataset_ids, limit=args.limit)
    run_pipeline(
        jobs,
        workers=args.workers,
        overwrite=args.overwrite,
        sleep_min_seconds=args.sleep_min_seconds,
        sleep_max_seconds=args.sleep_max_seconds,
        anti_bot_retries=args.anti_bot_retries,
        anti_bot_backoff_seconds=args.anti_bot_backoff_seconds,
    )


if __name__ == "__main__":
    main()
