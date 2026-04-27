from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Any

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv() -> bool:
        return False

if TYPE_CHECKING:
    from google import genai


GEN_AI_MODEL = "gemini-2.5-flash-lite"

SYSTEM_PROMPT = """
You are an alert generation module.

Generate one concise alert from structured song metadata.

Constraints:
- The headline have the following format:
    - [Artist] in his new song [Song name] ...
- Use only the provided input.
- Infer only high-level implications; do not invent concrete facts.
- Prefer cautious formulations when evidence is limited.
- The alert must reflect the sentiment and the mentioned entities.
- The alert must mention explicitly the entities such as proper nouns and places.
- Output valid JSON only.

Allowed alert types:
- reputation_risk
- interpersonal_conflict
- emotional_distress
- social_tension
- economic_signal
- aspirational_positive_signal
- romantic_breakup_signal
- identity_signal
- generic_negative_signal
- generic_positive_signal
- generic_neutral_signal

Return:
{
  "alert_type": "...",
  "headline": "...",
  "body": "...",
  "confidence": "low|medium|high"
}
"""

load_dotenv()


def _import_genai() -> tuple[Any, Any]:
    try:
        from google import genai
        from google.genai import types
    except ImportError as exc:
        raise RuntimeError(
            "Falta la dependencia `google-genai`. Instala requirements.txt o añade ese paquete al entorno."
        ) from exc

    return genai, types


def build_prompt(title, artist, valence: int, arousal: int, entities):
    return f"""
Input song:
- title: {title}
- artist: {artist}
- sentiment_valence: {"positive" if valence == 1 else "negative"}
- sentiment_arousal: {"high" if arousal == 1 else "low"}
- entities: {entities}

Instructions:
- Use sentiment as the main signal.
- Use entities to determine the alert target or domain.
- Use title and artist as context only.
- Valid assumptions:
  - If "I" is mentioned in lyrics, consider it as the artist's voice.
  - If "you" is mentioned, consider the sentiment as directed towards an external entity.
- If negative sentiment targets a person, organization, or public figure, prefer reputation_risk or interpersonal_conflict.
- If negative sentiment is diffuse and entity evidence is weak, prefer emotional_distress or generic_negative_signal.
- If positive sentiment dominates, produce a positive or aspirational alert.
- Avoid fabricated events, accusations, dates, places, or causes.
- Headline: max 12 words. Avoid mentioning the artist or song title.
- Body: max 30 words.
"""


def get_client() -> "genai.Client":
    genai, _ = _import_genai()

    api_key = os.getenv("GENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Define GENAI_API_KEY o GEMINI_API_KEY en el entorno.")

    return genai.Client(api_key=api_key)


def get_response(prompt: str, client: "genai.Client") -> dict:
    _, types = _import_genai()

    response = client.models.generate_content(
        model=GEN_AI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            temperature=0.2,
        ),
    )

    return json.loads(response.text)
