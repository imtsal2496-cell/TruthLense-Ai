"""PDF analysis: per-page text AI detection + deduplicated embedded image forensics."""

import asyncio
from typing import Any, Dict, List

import pymupdf as fitz  # PyMuPDF

from services.ensemble import SignalScore, fuse_signals
from services.image_detector import analyze_image_bytes
from services.text_detector import analyze_text
from utils.explain import PROBABILITY_DISCLAIMER
from utils.logger import get_logger

logger = get_logger("truthlens.pdf")

MAX_PAGES = 15
MAX_ANALYZED_TEXT_PAGES = 8
MAX_IMAGES = 10
MIN_IMAGE_SIDE = 128
MIN_WORDS_FOR_TEXT = 40


def extract_pdf(data: bytes) -> Dict[str, Any]:
    """Extract per-page text and deduplicated embedded images from PDF bytes (in memory)."""
    try:
        doc = fitz.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise ValueError("Could not read PDF. It may be corrupted or encrypted.") from exc
    if doc.needs_pass:
        doc.close()
        raise ValueError("PDF is password-protected.")
    pages: List[Dict[str, Any]] = []
    images: List[Dict[str, Any]] = []
    seen_xrefs = set()
    total = doc.page_count
    for i in range(min(total, MAX_PAGES)):
        page = doc[i]
        text = page.get_text("text") or ""
        pages.append({"page": i + 1, "text": text.strip()})
        for img in page.get_images(full=True):
            if len(images) >= MAX_IMAGES:
                break
            xref = img[0]
            if xref in seen_xrefs:
                continue
            try:
                info = doc.extract_image(xref)
            except Exception:
                continue
            if min(info.get("width", 0), info.get("height", 0)) < MIN_IMAGE_SIDE:
                continue
            seen_xrefs.add(xref)
            images.append({"page": i + 1, "bytes": info["image"], "ext": info.get("ext", "png")})
    doc.close()
    return {"pages": pages, "images": images, "total_pages": total}


async def analyze_pdf(data: bytes) -> Dict[str, Any]:
    """Run text and image detectors across a PDF and fuse an overall score."""
    extracted = await asyncio.to_thread(extract_pdf, data)
    page_rows: List[Dict[str, Any]] = []
    text_scores: List[tuple] = []  # (ai_prob, words)

    for p in extracted["pages"]:
        words = len(p["text"].split())
        row: Dict[str, Any] = {
            "page": p["page"], "words": words, "images": 0,
            "text_ai": None, "image_ai": None, "note": "",
        }
        if words >= MIN_WORDS_FOR_TEXT and len(text_scores) < MAX_ANALYZED_TEXT_PAGES:
            try:
                res = await analyze_text(p["text"][:6000], explain_language="en")
                row["text_ai"] = res["ai_probability"]
                text_scores.append((res["ai_probability"], words))
            except Exception as exc:
                row["note"] = f"Text analysis failed ({type(exc).__name__})"
        elif words >= MIN_WORDS_FOR_TEXT:
            row["note"] = "Skipped text scan (per-document page cap reached)"
        elif words == 0:
            row["note"] = "No extractable text (possibly scanned or image-only)"
        else:
            row["note"] = f"Too little text (<{MIN_WORDS_FOR_TEXT} words) for reliable detection"
        page_rows.append(row)

    image_rows: List[Dict[str, Any]] = []
    for idx, im in enumerate(extracted["images"]):
        try:
            res = await asyncio.to_thread(analyze_image_bytes, im["bytes"], False, idx < 3)
        except Exception:
            continue
        image_rows.append({
            "page": im["page"],
            "ai_probability": res["ai_probability"],
            "verdict": res["verdict"],
            "category": res["category_label"],
        })
        for row in page_rows:
            if row["page"] == im["page"]:
                row["images"] += 1
                prev = row["image_ai"]
                row["image_ai"] = res["ai_probability"] if prev is None else round(max(prev, res["ai_probability"]), 1)

    text_mean = None
    if text_scores:
        total_words = sum(w for _, w in text_scores)
        text_mean = sum(s * w for s, w in text_scores) / total_words
    image_mean = sum(r["ai_probability"] for r in image_rows) / len(image_rows) if image_rows else None

    signals = [
        SignalScore("Text (per-page detector)", text_mean, 0.65, f"{len(text_scores)} pages analysed"),
        SignalScore("Embedded images", image_mean, 0.35, f"{len(image_rows)} images analysed"),
    ]
    quality = min(1.0, max(0.4, sum(w for _, w in text_scores) / 300.0)) if text_scores else 0.5
    fused = fuse_signals(signals, sample_quality=quality)

    reasons: List[str] = []
    if text_mean is not None:
        reasons.append(f"Text across {len(text_scores)} page(s) averages {text_mean:.0f}% AI likelihood (word-weighted).")
    else:
        reasons.append("Not enough extractable text for a reliable text verdict.")
    if image_mean is not None:
        reasons.append(f"{len(image_rows)} unique embedded image(s) average {image_mean:.0f}% AI likelihood.")
    if extracted["total_pages"] > MAX_PAGES:
        reasons.append(f"Only the first {MAX_PAGES} of {extracted['total_pages']} pages were analysed.")

    return {
        "modality": "pdf",
        "ai_probability": fused["ai_probability"],
        "real_probability": fused["real_probability"],
        "uncertain_band": fused["uncertain_band"],
        "confidence": fused["confidence"],
        "verdict": fused["verdict"],
        "signal_breakdown": fused["signal_breakdown"],
        "total_pages": extracted["total_pages"],
        "pages_analysed": len(page_rows),
        "pages": page_rows,
        "images": image_rows,
        "reasons": reasons,
        "disclaimer": PROBABILITY_DISCLAIMER,
    }
