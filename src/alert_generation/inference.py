import argparse
import json
import logging
from pathlib import Path
from typing import Any

import torch

from src.alert_generation.llm_service import build_prompt, get_client, get_response
from src.config import INDEX_PATH, ROOT


PROJECT_ROOT = Path(__file__).resolve().parents[2]
LOGGER = logging.getLogger(__name__)


def _resolve_existing_path(path: str | Path, base_dirs: list[Path] | None = None) -> Path:
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate

    search_dirs = list(base_dirs or [])
    search_dirs.extend([Path.cwd(), PROJECT_ROOT, ROOT])

    if candidate.exists():
        return candidate.resolve()

    for base_dir in search_dirs:
        resolved = (base_dir / candidate).expanduser()
        if resolved.exists():
            return resolved.resolve()

    return (ROOT / candidate).resolve()


def _load_song_index(metadata_path: str | Path | None = None) -> list[dict]:
    resolved_metadata_path = _resolve_existing_path(metadata_path or INDEX_PATH, base_dirs=[PROJECT_ROOT])

    if resolved_metadata_path.suffix == ".jsonl":
        with resolved_metadata_path.open("r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    with resolved_metadata_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"El metadata file debe contener una lista de canciones: {resolved_metadata_path}")

    return data


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Genera una alerta a partir del MIDI y la letra de una canción.")
    parser.add_argument("--song_id", type=int, default=67, help="ID de la canción en el índice del dataset.")
    parser.add_argument("--midi_path", type=str, default="", help="Ruta directa al MIDI. Si se indica, evita buscar por song_id.")
    parser.add_argument("--txt_path", type=str, default="", help="Ruta directa al TXT. Si se indica, evita buscar por song_id.")
    parser.add_argument(
        "--metadata_path",
        type=str,
        default=str(INDEX_PATH),
        help="Ruta al índice del dataset en formato .json o .jsonl.",
    )
    parser.add_argument("--device", type=str, default="cpu", help="Dispositivo de inferencia, por ejemplo cpu o cuda:0.")
    parser.add_argument("--log_level", type=str, default="INFO", help="Nivel de logs: DEBUG, INFO, WARNING, ERROR.")
    return parser.parse_args()


def setup_logging(log_level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def get_paths(song_id: int, metadata_path: str | Path = INDEX_PATH) -> tuple[Path, Path]:
    """
    Given a song ID, returns the resolved MIDI and TXT paths for that song.
    """

    LOGGER.info("Buscando song_id=%s en %s", song_id, metadata_path)
    songs = _load_song_index(metadata_path)
    song = next((x for x in songs if x.get("id") == song_id), None)

    if not song:
        raise ValueError(f"Song with ID {song_id} not found in {metadata_path}")

    midi_path = _resolve_existing_path(song["music_symbolic_file_name"])
    txt_path = _resolve_existing_path(song["lyrics_file_name"])
    LOGGER.info("Rutas resueltas | midi=%s | txt=%s", midi_path, txt_path)
    return midi_path, txt_path


def infer(midi_path: str | Path, txt_path: str | Path, device: torch.device) -> dict:
    """
    Infers symbolic sentiment and lyric entities for a song.
    """

    from src.alert_generation.ner_infer import infer_entities
    from src.alert_generation.sa_infer import infer_sentiment

    resolved_midi_path = _resolve_existing_path(midi_path)
    resolved_txt_path = _resolve_existing_path(txt_path)

    LOGGER.info("Iniciando inferencia SA con MIDI: %s", resolved_midi_path)
    sentiment = infer_sentiment(midi_path=resolved_midi_path, device=device)
    LOGGER.info("SA completado: %s", sentiment)

    LOGGER.info("Iniciando inferencia NER con TXT: %s", resolved_txt_path)
    entities, title, artist = infer_entities(txt_path=resolved_txt_path, device=device)

    LOGGER.info(entities)
    LOGGER.info("NER completado | title=%s | artist=%s | entity_types=%d", title, artist, len(entities))

    return {
        "title": title,
        "artist": artist,
        "sentiment": sentiment,
        "entities": entities,
    }


def generate_alert(inference_results: dict, client: Any) -> dict:
    """
    Generates an alert based on the inferred sentiment and entities of the song.
    """

    LOGGER.info("Construyendo prompt de alerta")
    prompt = build_prompt(
        title=inference_results.get("title", ""),
        artist=inference_results.get("artist", ""),
        valence=inference_results["sentiment"].get("valence", 0),
        arousal=inference_results["sentiment"].get("arousal", 0),
        entities=inference_results.get("entities", {}),
    )
    LOGGER.info("Solicitando alerta al LLM")
    alert = get_response(prompt, client)
    LOGGER.info("Alerta generada con tipo=%s", alert.get("alert_type", "unknown"))
    return alert


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    device = torch.device(args.device)
    LOGGER.info("Alert generation iniciado | device=%s", device)

    if args.midi_path and args.txt_path:
        midi_path = _resolve_existing_path(args.midi_path)
        txt_path = _resolve_existing_path(args.txt_path)
        LOGGER.info("Usando rutas directas")
    elif args.midi_path or args.txt_path:
        raise ValueError("Debes indicar a la vez --midi_path y --txt_path, o bien usar --song_id.")
    else:
        midi_path, txt_path = get_paths(song_id=args.song_id, metadata_path=args.metadata_path)

    results = infer(midi_path=midi_path, txt_path=txt_path, device=device)
    LOGGER.info("Inicializando cliente LLM")
    alert = generate_alert(results, get_client())

    print("Generated Alert:")
    print(json.dumps(alert, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
