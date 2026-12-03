"""Multilingual translation helper using Gemini API or deep-translator fallback."""

import asyncio
from typing import List

from config import get_settings
from services.gemini_client import GeminiError, gemini_generate
from utils.logger import get_logger

logger = get_logger("truthlens.translator")


async def translate_text(text: str, target_lang: str = "en", source_lang: str = "auto") -> str:
    """Translate text cleanly using Gemini if configured, else deep-translator."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    target = (target_lang or "en").lower().split("-")[0]
    source = (source_lang or "auto").lower().split("-")[0]
    if source != "auto" and source == target:
        return cleaned

    settings = get_settings()
    if settings.GEMINI_API_KEY.strip():
        translated = await _translate_with_gemini(cleaned, target)
        if translated:
            return translated

    return await asyncio.to_thread(_translate_with_deep_translator, cleaned, target, source)


async def translate_list(items: List[str], target_lang: str) -> List[str]:
    """Translate a list of short explanation strings to the target language."""
    target = (target_lang or "en").lower().split("-")[0]
    if not items or target == "en":
        return items

    joined = "\n|||SEP|||\n".join(items)
    translated = await translate_text(joined, target_lang=target, source_lang="en")
    parts = [p.strip() for p in translated.split("|||SEP|||")]
    if len(parts) == len(items):
        return parts

    results: List[str] = []
    for item in items:
        results.append(await translate_text(item, target_lang=target, source_lang="en"))
    return results


async def _translate_with_gemini(text: str, target_lang: str) -> str:
    prompt = (
        f"Translate the following text accurately into language code '{target_lang}'. "
        "Preserve any |||SEP||| markers verbatim. Return ONLY the translated text.\n\n"
        f"{text[:8000]}"
    )
    try:
        return await gemini_generate(prompt, temperature=0.1, timeout=15.0)
    except GeminiError as exc:
        logger.warning("Gemini translation failed, falling back: %s", exc)
        return ""


def _translate_with_deep_translator(text: str, target_lang: str, source_lang: str) -> str:
    try:
        from deep_translator import GoogleTranslator

        src = "auto" if source_lang == "auto" else source_lang
        translator = GoogleTranslator(source=src, target=target_lang)
        if len(text) <= 4500:
            return translator.translate(text) or text
        chunks = [text[i : i + 4500] for i in range(0, len(text), 4500)]
        translated_chunks = [translator.translate(chunk) or chunk for chunk in chunks[:4]]
        return " ".join(translated_chunks)
    except Exception as exc:
        logger.warning("Fallback translation unavailable: %s", type(exc).__name__)
        return text
