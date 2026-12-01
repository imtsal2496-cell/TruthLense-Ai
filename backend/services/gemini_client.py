"""Thin async Gemini REST client with graceful error handling."""

import json
import re
from typing import Any, Dict, Optional

import httpx

from config import get_settings
from utils.logger import get_logger

logger = get_logger("truthlens.gemini")


class GeminiError(Exception):
    """Raised when Gemini is unavailable, rate limited, or returns unusable output."""

    def __init__(self, message: str, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited


def gemini_configured() -> bool:
    return bool(get_settings().GEMINI_API_KEY.strip())


async def gemini_generate(prompt: str, system: str = "", json_mode: bool = False,
                          temperature: float = 0.2, timeout: float = 30.0) -> str:
    """Call Gemini generateContent and return the text of the first candidate."""
    settings = get_settings()
    if not settings.GEMINI_API_KEY.strip():
        raise GeminiError("GEMINI_API_KEY is not configured.")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.GEMINI_MODEL}:generateContent"
    body: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            # Key sent as header so it never appears in URLs or logs
            resp = await client.post(url, headers={"x-goog-api-key": settings.GEMINI_API_KEY}, json=body)
    except httpx.HTTPError as exc:
        raise GeminiError(f"Gemini network error: {type(exc).__name__}") from exc
    if resp.status_code == 429:
        raise GeminiError("Gemini rate limit reached. Please retry shortly.", rate_limited=True)
    if resp.status_code != 200:
        raise GeminiError(f"Gemini returned HTTP {resp.status_code}.")
    try:
        parts = resp.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, ValueError) as exc:
        raise GeminiError("Gemini returned an empty or blocked response.") from exc


def parse_json_loose(text: str) -> Optional[Any]:
    """Parse JSON that may be wrapped in markdown fences."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(cleaned)
    except ValueError:
        m = re.search(r"(\{.*\}|\[.*\])", cleaned, flags=re.DOTALL)
        if m:
            try:
                return json.loads(m.group(1))
            except ValueError:
                return None
    return None
