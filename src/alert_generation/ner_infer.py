import logging
from pathlib import Path

import torch

NER_PROJECT_ROOT = Path(__file__).resolve().parents[1] / "ner"
LOGGER = logging.getLogger(__name__)


def _save_entity(entities: dict, entity_name: str | None, entity_value: str) -> None:
    if not entity_name or not entity_value:
        return

    values = entities.setdefault(entity_name, {})
    values[entity_value] = values.get(entity_value, 0) + 1


def get_entities(data: dict) -> dict:
    """
    Processes the predicted BIO labels and groups entities with their counts.
    """

    tokens: list[str] = data["tokens"]
    labels: list[str] = data["labels"]

    entities: dict[str, dict[str, int]] = {}
    current_token = ""
    current_entity: str | None = None

    for token, label in zip(tokens, labels):
        token = token.lower()

        if label == "O":
            _save_entity(entities, current_entity, current_token)
            current_token = ""
            current_entity = None
            continue

        part, entity = label.split("-", maxsplit=1)

        if part == "B" or current_entity != entity:
            _save_entity(entities, current_entity, current_token)
            current_entity = entity
            current_token = token
            continue

        if part == "I":
            current_token = f"{current_token} {token}" if current_token else token

    _save_entity(entities, current_entity, current_token)
    return entities


def infer_entities(
    txt_path: str | Path,
    device: torch.device,
    model_path: str | Path = NER_PROJECT_ROOT / "models" / "best_ner.pt",
    txt_format: str = "mvemo",
    title: str = "",
    artist: str = "",
    batch_size: int = 32,
    num_workers: int = 0,
    pos_cache_file: str | Path | None = None,
) -> tuple[dict, str, str]:
    """
    Given a TXT file, infers song entities with the multifeature NER model.
    """

    LOGGER.info("Preparando predictor NER | checkpoint=%s | txt=%s", model_path, txt_path)
    from src.ner.scripts.predict_txt_to_bio import predict_txt_file

    prediction = predict_txt_file(
        txt_path=txt_path,
        device=device,
        checkpoint_path=model_path,
        txt_format=txt_format,
        title_override=title,
        artist_override=artist,
        batch_size=batch_size,
        num_workers=num_workers,
        pos_cache_file=pos_cache_file or "",
        logger=LOGGER,
    )

    LOGGER.info("Prediccion BIO recibida | tokens=%d | labels=%d", len(prediction["tokens"]), len(prediction["labels"]))
    entities = get_entities(prediction)
    LOGGER.info("Entidades agregadas | tipos=%d | menciones=%d", len(entities), sum(len(v) for v in entities.values()))
    return entities, prediction.get("title", ""), prediction.get("artist", "")
