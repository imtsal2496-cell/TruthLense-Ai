"""Thin Gemini REST client (text + vision) with automatic model fallback."""

import base64
import json
import re
from typing import Any, Dict, List, Optional

import httpx

from config import get_settings
from utils.logger import get_logger

logger = get_logger("truthlens.gemini")

_FALLBACK_MODELS = (
    "gemini-flash-lite-latest",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)


class GeminiError(Exception):
    """Raised when Gemini is unavailable, rate limited, or returns unusable output."""

    def __init__(self, message: str, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited


def gemini_configured() -> bool:
    return bool(get_settings().GEMINI_API_KEY.strip())


def _model_candidates() -> List[str]:
    primary = get_settings().GEMINI_MODEL.strip() or "gemini-flash-lite-latest"
    seen = set()
    ordered: List[str] = []
    for name in (primary, *_FALLBACK_MODELS):
        if name and name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _build_body(
    parts: List[Dict[str, Any]],
    system: str = "",
    json_mode: bool = False,
    temperature: float = 0.2,
) -> Dict[str, Any]:
    body: Dict[str, Any] = {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"temperature": temperature},
    }
    if system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    return body


def _extract_text(resp: httpx.Response) -> str:
    try:
        parts = resp.json()["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, ValueError) as exc:
        raise GeminiError("Gemini returned an empty or blocked response.") from exc


async def gemini_generate(
    prompt: str,
    system: str = "",
    json_mode: bool = False,
    temperature: float = 0.2,
    timeout: float = 30.0,
) -> str:
    """Call Gemini generateContent with automatic 404/503 fallback across active models."""
    settings = get_settings()
    api_key = settings.GEMINI_API_KEY.strip()
    if not api_key:
        raise GeminiError("GEMINI_API_KEY is not configured.")

    body = _build_body([{"text": prompt}], system=system, json_mode=json_mode, temperature=temperature)
    last_status = 0

    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in _model_candidates():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=body)
            except httpx.HTTPError as exc:
                raise GeminiError(f"Gemini network error: {type(exc).__name__}") from exc

            last_status = resp.status_code
            if resp.status_code == 200:
                return _extract_text(resp)
            if resp.status_code == 429:
                raise GeminiError("Gemini rate limit reached. Please retry shortly.", rate_limited=True)
            if resp.status_code in (404, 503):
                logger.warning("Gemini model %s returned HTTP %d; trying fallback.", model, resp.status_code)
                continue
            raise GeminiError(f"Gemini returned HTTP {resp.status_code}.")

    raise GeminiError(f"Gemini returned HTTP {last_status or 503}.")


def gemini_generate_vision_sync(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    prompt: str = "",
    system: str = "",
    json_mode: bool = True,
    temperature: float = 0.1,
    timeout: float = 25.0,
) -> str:
    """Synchronous multimodal Gemini call for image forensics inside worker threads."""
    settings = get_settings()
    api_key = settings.GEMINI_API_KEY.strip()
    if not api_key:
        raise GeminiError("GEMINI_API_KEY is not configured.")

    b64 = base64.b64encode(image_bytes).decode("ascii")
    parts = [
        {"inlineData": {"mimeType": mime_type, "data": b64}},
        {"text": prompt},
    ]
    body = _build_body(parts, system=system, json_mode=json_mode, temperature=temperature)
    last_status = 0

    with httpx.Client(timeout=timeout) as client:
        for model in _model_candidates():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            try:
                resp = client.post(url, headers={"x-goog-api-key": api_key}, json=body)
            except httpx.HTTPError as exc:
                raise GeminiError(f"Gemini network error: {type(exc).__name__}") from exc

            last_status = resp.status_code
            if resp.status_code == 200:
                return _extract_text(resp)
            if resp.status_code == 429:
                raise GeminiError("Gemini rate limit reached. Please retry shortly.", rate_limited=True)
            if resp.status_code in (404, 503):
                logger.warning("Gemini vision model %s returned HTTP %d; trying fallback.", model, resp.status_code)
                continue
            raise GeminiError(f"Gemini returned HTTP {resp.status_code}.")

    raise GeminiError(f"Gemini returned HTTP {last_status or 503}.")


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
