"""Thin Gemini REST client (text + vision) with automatic model fallback and error surfacing."""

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
_RETRYABLE_STATUS = (404, 429, 500, 502, 503, 504)


class GeminiError(Exception):
    """Raised when Gemini is unavailable, rate limited, or returns unusable output."""

    def __init__(self, message: str, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited


def gemini_configured() -> bool:
    return bool(get_settings().GEMINI_API_KEY.strip())


def _model_candidates() -> List[str]:
    primary = get_settings().GEMINI_MODEL.strip().removeprefix("models/") or "gemini-flash-lite-latest"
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
    """Extract non-thought text parts cleanly."""
    try:
        parts = resp.json()["candidates"][0]["content"]["parts"]
        text_chunks = [
            p.get("text", "")
            for p in parts
            if p.get("thought") is not True and p.get("text")
        ]
        if not text_chunks:
            text_chunks = [p.get("text", "") for p in parts if p.get("text")]
        return "".join(text_chunks).strip()
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise GeminiError("Gemini returned an empty or blocked response.") from exc


def _extract_error_detail(resp: httpx.Response) -> str:
    """Return a short sanitized Google API error message without exposing secrets."""
    try:
        err = resp.json().get("error", {})
        msg = str(err.get("message") or "").strip().replace("\n", " ")
        if msg:
            return msg[:180]
    except Exception:
        pass
    return (resp.text or "").strip().replace("\n", " ")[:180] or "Request rejected"


async def gemini_generate(
    prompt: str,
    system: str = "",
    json_mode: bool = False,
    temperature: float = 0.2,
    timeout: float = 30.0,
) -> str:
    """Call Gemini generateContent with model fallback, JSON fallback, and clear error text."""
    settings = get_settings()
    api_key = settings.GEMINI_API_KEY.strip()
    if not api_key:
        raise GeminiError("GEMINI_API_KEY is not configured.")

    parts = [{"text": prompt}]
    last_status = 0
    last_detail = ""

    async with httpx.AsyncClient(timeout=timeout) as client:
        for model in _model_candidates():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            body = _build_body(parts, system=system, json_mode=json_mode, temperature=temperature)
            try:
                resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=body)
            except httpx.HTTPError as exc:
                raise GeminiError(f"Gemini network error: {type(exc).__name__}") from exc

            if resp.status_code == 400 and json_mode:
                detail = _extract_error_detail(resp)
                if "responsemimetype" in detail.lower() or "json" in detail.lower():
                    body_plain = _build_body(parts, system=system, json_mode=False, temperature=temperature)
                    resp = await client.post(url, headers={"x-goog-api-key": api_key}, json=body_plain)

            if resp.status_code == 200:
                return _extract_text(resp)

            last_status = resp.status_code
            last_detail = _extract_error_detail(resp)
            if resp.status_code in _RETRYABLE_STATUS:
                logger.warning("Gemini model %s returned HTTP %d; trying fallback.", model, resp.status_code)
                continue
            raise GeminiError(f"Gemini HTTP {resp.status_code}: {last_detail}")

    raise GeminiError(
        f"Gemini HTTP {last_status or 503}: {last_detail or 'All fallback models failed.'}",
        rate_limited=(last_status == 429),
    )


def gemini_generate_vision_sync(
    image_bytes: bytes,
    mime_type: str = "image/jpeg",
    prompt: str = "",
    system: str = "",
    json_mode: bool = True,
    temperature: float = 0.1,
    timeout: float = 25.0,
) -> str:
    """Synchronous multimodal Gemini call for image forensics and OCR inside worker threads."""
    settings = get_settings()
    api_key = settings.GEMINI_API_KEY.strip()
    if not api_key:
        raise GeminiError("GEMINI_API_KEY is not configured.")

    b64 = base64.b64encode(image_bytes).decode("ascii")
    parts = [
        {"inlineData": {"mimeType": mime_type, "data": b64}},
        {"text": prompt},
    ]
    last_status = 0
    last_detail = ""

    with httpx.Client(timeout=timeout) as client:
        for model in _model_candidates():
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            body = _build_body(parts, system=system, json_mode=json_mode, temperature=temperature)
            try:
                resp = client.post(url, headers={"x-goog-api-key": api_key}, json=body)
            except httpx.HTTPError as exc:
                raise GeminiError(f"Gemini network error: {type(exc).__name__}") from exc

            if resp.status_code == 400 and json_mode:
                detail = _extract_error_detail(resp)
                if "responsemimetype" in detail.lower() or "json" in detail.lower():
                    body_plain = _build_body(parts, system=system, json_mode=False, temperature=temperature)
                    resp = client.post(url, headers={"x-goog-api-key": api_key}, json=body_plain)

            if resp.status_code == 200:
                return _extract_text(resp)

            last_status = resp.status_code
            last_detail = _extract_error_detail(resp)
            if resp.status_code in _RETRYABLE_STATUS:
                logger.warning("Gemini vision model %s returned HTTP %d; trying fallback.", model, resp.status_code)
                continue
            raise GeminiError(f"Gemini HTTP {resp.status_code}: {last_detail}")

    raise GeminiError(
        f"Gemini HTTP {last_status or 503}: {last_detail or 'All fallback models failed.'}",
        rate_limited=(last_status == 429),
    )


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
