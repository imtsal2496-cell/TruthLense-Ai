"""PII detection (regex + checksums + optional Presidio/spaCy NER) and redaction.

Privacy by design: content is processed in memory only and is never logged.
"""

import io
import re
from typing import Any, Dict, List, Optional

from models.loader import model_registry
from utils.logger import get_logger

logger = get_logger("truthlens.privacy")

CATEGORY_WEIGHTS: Dict[str, int] = {
    "CREDIT_CARD": 30, "CNIC": 28, "PASSPORT": 24, "IBAN": 26, "DATE_OF_BIRTH": 12,
    "EMAIL": 10, "PHONE": 10, "ADDRESS": 12, "IP_ADDRESS": 6, "PERSON": 5, "ORGANIZATION": 2,
}
CATEGORY_LABELS: Dict[str, str] = {
    "CREDIT_CARD": "Credit card", "CNIC": "CNIC", "PASSPORT": "Passport", "IBAN": "IBAN",
    "DATE_OF_BIRTH": "Date of birth", "EMAIL": "Email", "PHONE": "Phone number",
    "ADDRESS": "Address", "IP_ADDRESS": "IP address", "PERSON": "Person name",
    "ORGANIZATION": "Organization",
}
PRIORITY = ["CREDIT_CARD", "IBAN", "CNIC", "EMAIL", "PASSPORT", "DATE_OF_BIRTH", "PHONE",
            "IP_ADDRESS", "ADDRESS", "PERSON", "ORGANIZATION"]

_EMAIL = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CNIC = re.compile(r"(?<!\d)\d{5}-\d{7}-\d(?!\d)")
_PK_PHONE = re.compile(r"(?<![\w+])(?:\+92[\s-]?|0092[\s-]?|0)3\d{2}[\s-]?\d{7}(?!\d)")
_INTL_PHONE = re.compile(r"(?<![\w+])\+(?!92)\d{1,3}[\s-]?\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{3,4}(?!\d)")
_CARD = re.compile(r"(?<![\d-])(?:\d[ -]?){13,19}(?![\d-])")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){2,7}(?:[ ]?[A-Z0-9]{1,3})?\b")
_IPV4 = re.compile(r"(?<!\d)(?<!\d\.)(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\d|\.\d)")
_IPV6 = re.compile(r"\b(?:[A-Fa-f0-9]{1,4}:){7}[A-Fa-f0-9]{1,4}\b")
_PASSPORT_CTX = re.compile(r"(?i)passport(?:\s*(?:no\.?|number|#))?\s*[:\-]?\s*([A-Z]{1,2}\d{6,9})\b")
_PASSPORT_PK = re.compile(r"\b[A-Z]{2}\d{7}\b")
_DOB_CTX = re.compile(
    r"(?i)(?:d\.?o\.?b\.?|date of birth|born(?: on)?|birth ?date)\s*[:\-]?\s*"
    r"(\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|\d{4}[/\-.]\d{1,2}[/\-.]\d{1,2}|"
    r"\d{1,2}\s+[A-Za-z]{3,9}\.?,?\s+\d{4}|[A-Za-z]{3,9}\.?\s+\d{1,2},?\s+\d{4})")
_ADDRESS = re.compile(
    r"(?i)\b(?:house|h\.?\s?no\.?|flat|plot|street|st\.|road|rd\.|block|sector|phase|avenue|ave\.|lane)"
    r"[\s#:.,-]*[\w/-]*\s*(?:[,\s]+[A-Za-z0-9#/-]+){1,7}")
_ADDRESS_NUM = re.compile(
    r"\b\d{1,5}[A-Za-z]?\s+[A-Z][A-Za-z]+(?:\s[A-Z][A-Za-z]+)*\s(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln|Boulevard|Blvd|Drive|Dr)\b")


def luhn_valid(number: str) -> bool:
    """Return True if digit string passes the Luhn checksum."""
    digits = [int(c) for c in number if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def iban_valid(value: str) -> bool:
    """Return True if string is a valid IBAN (ISO 13616 mod-97)."""
    s = re.sub(r"\s", "", value).upper()
    if not 15 <= len(s) <= 34 or not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]+", s):
        return False
    rearranged = s[4:] + s[:4]
    numeric = "".join(str(int(c, 36)) for c in rearranged)
    return int(numeric) % 97 == 1


def _find_regex(text: str) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []

    def add(cat: str, m: "re.Match[str]", group: int = 0) -> None:
        out.append({"category": cat, "start": m.start(group), "end": m.end(group),
                    "text": m.group(group), "source": "regex"})

    for m in _EMAIL.finditer(text):
        add("EMAIL", m)
    for m in _CNIC.finditer(text):
        add("CNIC", m)
    for m in _CARD.finditer(text):
        if luhn_valid(m.group()):
            add("CREDIT_CARD", m)
    for m in _IBAN.finditer(text):
        cand = m.group().rstrip()
        # Trim trailing groups until the mod-97 checksum validates (avoids over-capture)
        while cand and not iban_valid(cand):
            cut = cand.rstrip().rfind(" ")
            cand = cand[:cut] if cut > 0 else ""
        if cand:
            out.append({"category": "IBAN", "start": m.start(), "end": m.start() + len(cand),
                        "text": cand, "source": "regex+mod97"})
    for m in _IPV4.finditer(text):
        add("IP_ADDRESS", m)
    for m in _IPV6.finditer(text):
        add("IP_ADDRESS", m)
    for m in _PK_PHONE.finditer(text):
        add("PHONE", m)
    for m in _INTL_PHONE.finditer(text):
        add("PHONE", m)
    for m in _PASSPORT_CTX.finditer(text):
        add("PASSPORT", m, 1)
    for m in _DOB_CTX.finditer(text):
        add("DATE_OF_BIRTH", m, 1)
    for m in _ADDRESS_NUM.finditer(text):
        add("ADDRESS", m)
    for m in _ADDRESS.finditer(text):
        if len(m.group().split()) >= 3:
            add("ADDRESS", m)
    return out


def _find_ner(text: str) -> List[Dict[str, Any]]:
    """Person/organization names via Presidio (spaCy NER) when available."""
    analyzer = model_registry.get_presidio_analyzer()
    if analyzer is None:
        return []
    try:
        results = analyzer.analyze(text=text[:100000], language="en",
                                   entities=["PERSON", "ORGANIZATION", "LOCATION", "NRP"])
    except Exception as exc:
        logger.warning("NER analysis failed: %s", type(exc).__name__)
        return []
    mapping = {"PERSON": "PERSON", "ORGANIZATION": "ORGANIZATION", "LOCATION": "ADDRESS"}
    found = []
    for r in results:
        cat = mapping.get(r.entity_type)
        if cat and r.score >= 0.6:
            found.append({"category": cat, "start": r.start, "end": r.end,
                          "text": text[r.start:r.end], "source": "ner"})
    # Location-only hits are weak; keep only when long enough to look like a place string
    return [f for f in found if f["category"] != "ADDRESS" or len(f["text"]) > 6]


def _resolve_overlaps(findings: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep the highest-priority, then longest, non-overlapping findings."""
    rank = {c: i for i, c in enumerate(PRIORITY)}
    ordered = sorted(findings, key=lambda f: (rank.get(f["category"], 99), -(f["end"] - f["start"])))
    kept: List[Dict[str, Any]] = []
    for f in ordered:
        if all(f["end"] <= k["start"] or f["start"] >= k["end"] for k in kept):
            kept.append(f)
    return sorted(kept, key=lambda f: f["start"])


def _mask_value(category: str, value: str, style: str) -> str:
    if style == "mask":
        keep = 4 if category in ("CREDIT_CARD", "CNIC", "PHONE", "IBAN") else 0
        stars = "".join("*" if c.isalnum() else c for c in value[: max(0, len(value) - keep)])
        return stars + (value[-keep:] if keep else "")
    return f"[{category}]"


def scan_text(text: str, style: str = "label") -> Dict[str, Any]:
    """Detect PII in text and return findings, risk score and a redacted copy."""
    text = text or ""
    findings = _resolve_overlaps(_find_regex(text) + _find_ner(text))
    counts: Dict[str, int] = {}
    for f in findings:
        counts[f["category"]] = counts.get(f["category"], 0) + 1

    # Risk score: diminishing returns per category so one category cannot dominate
    score = 0.0
    for cat, n in counts.items():
        w = CATEGORY_WEIGHTS.get(cat, 5)
        score += w * (1 + 0.35 * min(n - 1, 4))
    score = min(100.0, score)
    high_risk = any(c in counts for c in ("CREDIT_CARD", "CNIC", "PASSPORT", "IBAN"))
    if score >= 45 or (high_risk and score >= 28):
        level = "High"
    elif score >= 15:
        level = "Medium"
    else:
        level = "Low"
    if not findings:
        score, level = 0.0, "Low"

    redacted_parts: List[str] = []
    cursor = 0
    for f in findings:
        redacted_parts.append(text[cursor:f["start"]])
        redacted_parts.append(_mask_value(f["category"], f["text"], style))
        cursor = f["end"]
    redacted_parts.append(text[cursor:])

    by_category = [
        {"category": c, "label": CATEGORY_LABELS.get(c, c), "count": n,
         "examples": [_mask_value(c, f["text"], "mask") for f in findings if f["category"] == c][:3]}
        for c, n in sorted(counts.items(), key=lambda kv: -CATEGORY_WEIGHTS.get(kv[0], 0))
    ]
    return {
        "modality": "privacy",
        "risk_level": level,
        "risk_score": round(score, 1),
        "total_findings": len(findings),
        "by_category": by_category,
        # Offsets let the UI highlight; original values are only returned to the same requester
        "findings": [{"category": f["category"], "start": f["start"], "end": f["end"],
                      "text": f["text"], "source": f["source"]} for f in findings],
        "redacted_text": "".join(redacted_parts),
        "ner_available": model_registry.get_presidio_analyzer() is not None,
        "notice": "Processed in memory only. Your content is never stored or logged.",
    }


def ocr_image_bytes(data: bytes) -> str:
    """OCR an image (English + Urdu) using EasyOCR; returns '' if OCR is unavailable."""
    reader = model_registry.get_easyocr_reader()
    if reader is None:
        return ""
    import numpy as np
    from PIL import Image

    img = Image.open(io.BytesIO(data)).convert("RGB")
    if max(img.size) > 2000:
        img.thumbnail((2000, 2000))
    lines = reader.readtext(np.asarray(img), detail=0, paragraph=True)
    return "\n".join(lines)
