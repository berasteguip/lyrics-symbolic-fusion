import logging
import json
from pathlib import Path

import torch

from src.sa.config import PROJECT_ROOT
from src.sa.model import SymbolicMusicLSTM
from src.sa.train import load_thresholds
from src.sa.tokenizer_utils import tokenize

LOGGER = logging.getLogger(__name__)


def _load_model_config(config_path: Path) -> dict[str, object]:
    config: dict[str, object] = {
        "global_dim": 26,
        "hidden_dim": 128,
        "lstm_num_layers": 1,
        "bidirectional": False,
        "dropout": 0.2,
        "sequence_level": "note",
        "pooling_method": "mean",
        "max_seq_len": 1024,
    }
    if config_path.exists():
        with config_path.open("r", encoding="utf-8") as fp:
            config.update(json.load(fp))
    return config


def _sync_model_config_with_checkpoint(
    model_config: dict[str, object],
    state_dict: dict[str, torch.Tensor],
) -> dict[str, object]:
    synced_config = dict(model_config)

    if "lstm.weight_hh_l0" in state_dict:
        synced_config["hidden_dim"] = int(state_dict["lstm.weight_hh_l0"].shape[1])

    synced_config["bidirectional"] = any(
        key.startswith("lstm.") and key.endswith("_reverse")
        for key in state_dict
    )

    if "pool.score.weight" in state_dict:
        synced_config["pooling_method"] = "attention"

    sequence_output_dim = int(synced_config["hidden_dim"]) * (
        2 if bool(synced_config["bidirectional"]) else 1
    )

    for head_key in ("shared_head.0.weight", "classifier.0.weight"):
        if head_key in state_dict:
            expected_global_dim = int(state_dict[head_key].shape[1]) - sequence_output_dim
            if expected_global_dim > 0:
                synced_config["global_dim"] = expected_global_dim
            break

    if synced_config != model_config:
        LOGGER.warning(
            "La config SA no coincide con el checkpoint; usando arquitectura inferida del .pt. "
            "config=%s | inferred=%s",
            model_config,
            synced_config,
        )

    return synced_config


def _resolve_model_path(model_path: str | Path) -> Path:
    candidate = Path(model_path).expanduser()
    if candidate.is_absolute():
        return candidate

    if candidate.exists():
        return candidate.resolve()

    project_relative = PROJECT_ROOT / candidate
    if project_relative.exists():
        return project_relative.resolve()

    return project_relative


def infer_sentiment(
    midi_path: str | Path,
    device: torch.device,
    model_path: str | Path = PROJECT_ROOT / "models" / "best_model.pt",
    threshold: float | tuple[float, float] | None = None,
) -> dict[str, int]:
    """
    Infers valence and arousal from a MIDI file using the symbolic SA model.
    """

    LOGGER.info("Tokenizando MIDI: %s", midi_path)
    global_info, local_tokens = tokenize(midi_path)
    LOGGER.info("MIDI tokenizado | global_dim=%d | local_tokens=%d", len(global_info), len(local_tokens))

    resolved_model_path = _resolve_model_path(model_path)
    config_path = resolved_model_path.with_name("best_model_config.json")
    threshold_path = resolved_model_path.with_name("best_thresholds.json")
    model_config = _load_model_config(config_path)
    state_dict = torch.load(resolved_model_path, map_location=device)
    model_config = _sync_model_config_with_checkpoint(model_config, state_dict)

    max_seq_len = int(model_config["max_seq_len"])
    local_tokens = local_tokens[:max_seq_len]

    model = SymbolicMusicLSTM(
        global_dim=int(model_config["global_dim"]),
        lstm_hidden_dim=int(model_config["hidden_dim"]),
        lstm_num_layers=int(model_config["lstm_num_layers"]),
        bidirectional=bool(model_config["bidirectional"]),
        dropout=float(model_config["dropout"]),
        sequence_level=str(model_config["sequence_level"]),
        pooling_method=str(model_config["pooling_method"]),
    )

    LOGGER.info(
        "Cargando modelo SA desde %s | hidden_dim=%s | bidirectional=%s | sequence_level=%s | pooling=%s",
        resolved_model_path,
        model_config["hidden_dim"],
        model_config["bidirectional"],
        model_config["sequence_level"],
        model_config["pooling_method"],
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    LOGGER.info("Modelo SA listo en %s", device)

    if threshold is None:
        threshold = load_thresholds(threshold_path) or (0.5, 0.5)
    if isinstance(threshold, tuple):
        threshold_tensor = torch.tensor(threshold, dtype=torch.float32, device=device)
        threshold_log_value = threshold
    else:
        threshold_tensor = torch.tensor([threshold, threshold], dtype=torch.float32, device=device)
        threshold_log_value = (threshold, threshold)

    with torch.no_grad():
        global_info_tensor = torch.tensor(global_info, dtype=torch.float32).unsqueeze(0).to(device)
        local_tokens_tensor = torch.tensor(local_tokens, dtype=torch.long).unsqueeze(0).to(device) + 1
        lengths_tensor = torch.tensor([local_tokens_tensor.size(1)], dtype=torch.long).to(device)

        logits = model(local_tokens_tensor, global_info_tensor, lengths_tensor)
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold_tensor).to(dtype=torch.int64).cpu().numpy()[0]
        LOGGER.info(
            "SA probs=%s | thresholds=(%.3f, %.3f)",
            probs.detach().cpu().numpy()[0].tolist(),
            threshold_log_value[0],
            threshold_log_value[1],
        )

    return {
        "valence": int(preds[0]),
        "arousal": int(preds[1]),
    }
