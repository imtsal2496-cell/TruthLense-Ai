"""Language detection and script identification utilities."""

import re
from typing import Any, Dict

try:
    from langdetect import DetectorFactory, detect_langs

    DetectorFactory.seed = 0
    _HAS_LANGDETECT = True
except ImportError:
    _HAS_LANGDETECT = False

LANGUAGE_NAMES: Dict[str, str] = {
    "en": "English",
    "ur": "Urdu",
    "ur-Latn": "Roman Urdu",
    "hi": "Hindi",
    "ar": "Arabic",
    "fa": "Persian",
    "fr": "French",
    "es": "Spanish",
    "de": "German",
    "pt": "Portuguese",
    "it": "Italian",
    "tr": "Turkish",
    "ru": "Russian",
    "zh-cn": "Chinese",
    "ja": "Japanese",
    "ko": "Korean",
}

RTL_LANGUAGES = {"ur", "ar", "fa", "he"}

# Common Roman Urdu tokens so short Roman Urdu prompts are not misidentified as Estonian/Indonesian
_ROMAN_URDU_TOKENS = {
    "kya", "kia", "hai", "hy", "nahi", "nhi", "ko", "me", "mein", "samjhao",
    "batao", "kaisy", "kaise", "ho", "zinda", "larki", "larka", "tha", "thi",
    "yeh", "ye", "aap", "tum", "mera", "meri", "urdu", "sach", "jhoot",
    "bhai", "yaar", "karo", "kro", "karna", "krna", "hain", "hun", "hoon",
    "kon", "kaun", "kahan", "kab", "kyun", "ku", "aur", "par", "se",
}

# Urdu-specific characters not used in standard Arabic
_URDU_MARKERS = re.compile(r"[\u0679\u0688\u0691\u06BA\u06BE\u06C1\u06D2\u067E\u0686\u0698\u06AF\u06CC]")
_ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF]")
_DEVANAGARI_SCRIPT = re.compile(r"[\u0900-\u097F]")
_CYRILLIC_SCRIPT = re.compile(r"[\u0400-\u04FF]")


def detect_language(text: str) -> Dict[str, Any]:
    """Detect the primary language of input text with RTL metadata."""
    cleaned = (text or "").strip()
    if not cleaned:
        return {"code": "en", "name": "English", "rtl": False, "confidence": 0.5}

    alpha_count = max(1, sum(1 for ch in cleaned if ch.isalpha()))
    arabic_chars = len(_ARABIC_SCRIPT.findall(cleaned))
    devanagari_chars = len(_DEVANAGARI_SCRIPT.findall(cleaned))
    cyrillic_chars = len(_CYRILLIC_SCRIPT.findall(cleaned))

    if devanagari_chars / alpha_count >= 0.2:
        return {"code": "hi", "name": "Hindi", "rtl": False, "confidence": 0.96}

    if arabic_chars / alpha_count >= 0.2:
        if _URDU_MARKERS.search(cleaned):
            return {"code": "ur", "name": "Urdu", "rtl": True, "confidence": 0.95}
        return {"code": "ar", "name": "Arabic", "rtl": True, "confidence": 0.90}

    if cyrillic_chars / alpha_count >= 0.2:
        code = "ru"
        if _HAS_LANGDETECT and len(cleaned) >= 15:
            try:
                top = detect_langs(cleaned)[0]
                code = top.lang
            except Exception:
                pass
        return {
            "code": code,
            "name": LANGUAGE_NAMES.get(code, code.upper()),
            "rtl": False,
            "confidence": 0.88,
        }

    latin_tokens = re.findall(r"\b[a-z]+\b", cleaned.lower())
    if latin_tokens:
        urdu_hits = sum(1 for tok in latin_tokens if tok in _ROMAN_URDU_TOKENS)
        if urdu_hits >= 2:
            return {"code": "ur-Latn", "name": "Roman Urdu", "rtl": False, "confidence": 0.9}

    if _HAS_LANGDETECT and len(cleaned) >= 12:
        try:
            candidates = detect_langs(cleaned)
            if candidates:
                top = candidates[0]
                code = top.lang.lower()
                return {
                    "code": code,
                    "name": LANGUAGE_NAMES.get(code, code.upper()),
                    "rtl": code in RTL_LANGUAGES,
                    "confidence": round(float(top.prob), 3),
                }
        except Exception:
            pass

    return {"code": "en", "name": "English", "rtl": False, "confidence": 0.7}
