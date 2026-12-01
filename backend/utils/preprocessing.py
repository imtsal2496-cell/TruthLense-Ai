"""Text preprocessing and multilingual sentence segmentation utilities."""

import re
from typing import List


_ABBREVIATIONS = {
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "vs.", "etc.",
    "e.g.", "i.e.", "u.s.", "u.k.", "st.", "fig.", "no.", "approx.",
}


def normalize_whitespace(text: str) -> str:
    """Normalize excessive spacing while preserving paragraph breaks."""
    cleaned = re.sub(r"\r\n?", "\n", text or "")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def split_sentences(text: str) -> List[str]:
    """Split multilingual text into clean sentences while preserving abbreviations."""
    normalized = normalize_whitespace(text)
    if not normalized:
        return []

    # Split on sentence-ending punctuation across English, Urdu/Arabic, and Hindi
    raw_chunks = re.split(r"(?<=[.!?۔؟।])\s+|\n+", normalized)
    sentences: List[str] = []
    buffer = ""

    for chunk in raw_chunks:
        part = chunk.strip()
        if not part:
            continue
        candidate = f"{buffer} {part}".strip() if buffer else part
        last_word = candidate.split()[-1].lower() if candidate.split() else ""
        if last_word in _ABBREVIATIONS or (len(part) <= 3 and buffer):
            buffer = candidate
            continue
        sentences.append(candidate)
        buffer = ""

    if buffer:
        sentences.append(buffer)

    return sentences


def truncate_for_model(text: str, max_chars: int = 4000) -> str:
    """Safely truncate text for bounded model inference."""
    cleaned = (text or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rsplit(" ", 1)[0]
