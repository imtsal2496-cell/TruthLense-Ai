"""Extract up to 5 key checkable claims (Gemini, with heuristic fallback)."""

import re
from typing import List

from services.gemini_client import GeminiError, gemini_configured, gemini_generate, parse_json_loose
from utils.logger import get_logger
from utils.preprocessing import split_sentences

logger = get_logger("truthlens.claims")
MAX_CLAIMS = 5

_SYSTEM = (
    "You extract verifiable factual claims from text. Return ONLY a JSON array of up to 5 short, "
    "self-contained, neutral claim strings in the language of the text. Skip opinions, predictions and "
    "rhetorical statements. Do not add information that is not in the text."
)


def _heuristic_claims(text: str) -> List[str]:
    """Pick the most fact-like sentences: numbers, dates, named entities, attribution verbs."""
    sents = [s for s in split_sentences(text) if 6 <= len(s.split()) <= 60]
    def score(s: str) -> float:
        v = 0.0
        v += 2.0 * bool(re.search(r"\d", s))
        v += 1.5 * bool(re.search(r"\b(said|says|announced|confirmed|reported|killed|died|won|banned|approved|according to)\b", s, re.I))
        v += 0.5 * len(re.findall(r"\b[A-Z][a-z]{2,}\b", s))
        v -= 1.5 * bool(re.search(r"\b(i think|maybe|probably|should|opinion)\b", s, re.I))
        return v
    ranked = sorted(sents, key=score, reverse=True)[:MAX_CLAIMS]
    return [s.strip() for s in ranked] or ([text.strip()[:300]] if text.strip() else [])


async def extract_claims(text: str) -> dict:
    """Return {'claims': [...], 'method': 'gemini'|'heuristic'}."""
    cleaned = (text or "").strip()
    if not cleaned:
        return {"claims": [], "method": "none"}
    # A short input is itself the claim
    if len(cleaned) <= 280 and len(split_sentences(cleaned)) <= 2:
        return {"claims": [cleaned], "method": "direct"}
    if gemini_configured():
        try:
            raw = await gemini_generate(cleaned[:12000], system=_SYSTEM, json_mode=True)
            data = parse_json_loose(raw)
            if isinstance(data, dict):
                data = data.get("claims")
            if isinstance(data, list):
                claims = [str(c).strip() for c in data if str(c).strip()][:MAX_CLAIMS]
                if claims:
                    return {"claims": claims, "method": "gemini"}
        except GeminiError as exc:
            logger.warning("Claim extraction fell back to heuristics: %s", exc)
    return {"claims": _heuristic_claims(cleaned), "method": "heuristic"}
