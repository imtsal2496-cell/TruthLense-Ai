"""Multi-signal AI image detection: HF/Gemini Vision classifier, patch heatmap, ELA, metadata/C2PA, FFT."""

import base64
import io
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image, ImageOps

from models.loader import model_registry
from services.ensemble import SignalScore, fuse_signals
from services.gemini_client import GeminiError, gemini_configured, gemini_generate_vision_sync, parse_json_loose
from utils.explain import PROBABILITY_DISCLAIMER
from utils.logger import get_logger

logger = get_logger("truthlens.image_detector")

MAX_SIDE = 1024
GRID = 4  # patch grid GRID x GRID

_AI_SOFTWARE_HINTS = (
    "midjourney", "dall-e", "dalle", "stable diffusion", "stablediffusion", "firefly",
    "comfyui", "automatic1111", "novelai", "leonardo", "google imagen", "imagen 2", "imagen 3",
    "openai", "runway",
)
_EDIT_SOFTWARE_HINTS = ("photoshop", "gimp", "lightroom", "snapseed", "canva", "pixelmator")
_AI_LABEL_HINTS = ("artificial", "ai", "fake", "generated", "synthetic")
_REAL_LABEL_HINTS = ("human", "real", "authentic")

_VISION_SYSTEM = (
    "You are a digital media forensics analyst. Inspect the image carefully to assess whether it is "
    "a genuine real-world photograph, partially edited/composited, or AI-generated.\n"
    "Calibration rules:\n"
    "- Authentic real photos (real camera lighting, natural skin pores, consistent reflections, genuine "
    "background clutter, normal WhatsApp/social-media JPEG compression) MUST score low: ai_probability 5-28 "
    "and category='real'. Do NOT flag ordinary photos, screenshots, or compressed photos as AI.\n"
    "- Fully AI-generated scenes/portraits/renders (synthetic waxy skin, impossible fingers/text, "
    "unnatural hyper-smooth lighting, painterly diffusion textures): ai_probability 70-95, category='fully_ai'.\n"
    "- Real photo with localized AI inpainting, face swap, or spliced object: ai_probability 55-82, "
    "category='partially_ai_edited'.\n"
    "- Genuinely ambiguous: ai_probability 40-60, category='uncertain'.\n"
    "The image is split into a 4x4 grid indexed 0..15 left-to-right, top-to-bottom. "
    "Return ONLY JSON: {\"ai_probability\": int 0-100, \"category\": \"real\"|\"fully_ai\"|"
    "\"partially_ai_edited\"|\"uncertain\", \"suspicious_cells\": [ints 0..15], \"reasons\": [2-3 concise strings]}."
)


def _prepare_rgb(raw: Image.Image) -> Image.Image:
    """Apply EXIF orientation and resize/upscale into safe patch bounds without re-decoding bytes."""
    img = ImageOps.exif_transpose(raw).convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    if min(img.size) < 32:
        w, h = img.size
        scale = max(32 / max(1, w), 32 / max(1, h))
        img = img.resize((max(32, int(round(w * scale))), max(32, int(round(h * scale)))))
    return img


def _classify_pil(images: List[Image.Image]) -> Optional[List[float]]:
    """Run HF image classifier; return AI probability (0-100) for each image."""
    bundle = model_registry.get_image_classifier()
    if bundle is None:
        return None
    processor, model, device = bundle
    import torch

    id2label = getattr(model.config, "id2label", {})
    ai_idx = real_idx = None
    for idx, label in id2label.items():
        low = str(label).lower()
        if any(h in low for h in _REAL_LABEL_HINTS):
            real_idx = int(idx)
        elif any(h in low for h in _AI_LABEL_HINTS):
            ai_idx = int(idx)

    out: List[float] = []
    with torch.no_grad():
        for i in range(0, len(images), 8):
            batch = images[i : i + 8]
            inputs = processor(images=batch, return_tensors="pt").to(torch.device(device))
            probs = torch.softmax(model(**inputs).logits, dim=-1).cpu().numpy()
            for row in probs:
                if ai_idx is not None:
                    out.append(float(row[ai_idx]) * 100.0)
                elif real_idx is not None:
                    out.append((1.0 - float(row[real_idx])) * 100.0)
                else:
                    out.append(float(row[min(1, len(row) - 1)]) * 100.0)
    return out


def _vision_forensics(img: Image.Image) -> Optional[Dict[str, Any]]:
    """Run Gemini Vision image forensics when local HF model is unavailable."""
    if not gemini_configured():
        return None
    copy = img.copy()
    copy.thumbnail((768, 768))
    buf = io.BytesIO()
    copy.save(buf, "JPEG", quality=85)
    try:
        raw = gemini_generate_vision_sync(
            buf.getvalue(),
            mime_type="image/jpeg",
            prompt="Analyze this image for signs of AI generation or editing.",
            system=_VISION_SYSTEM,
            json_mode=True,
            temperature=0.1,
        )
    except GeminiError as exc:
        logger.warning("Gemini Vision forensics unavailable: %s", exc)
        return None

    data = parse_json_loose(raw)
    if not isinstance(data, dict):
        return None
    try:
        prob = max(0.0, min(100.0, float(data.get("ai_probability", 50.0))))
    except (TypeError, ValueError):
        return None

    cat = str(data.get("category", "uncertain")).strip().lower()
    if cat not in ("real", "fully_ai", "partially_ai_edited", "uncertain"):
        cat = "uncertain"

    cells = [
        int(c) for c in (data.get("suspicious_cells") or [])
        if isinstance(c, int) and 0 <= c < GRID * GRID
    ]
    reasons = [str(r).strip() for r in (data.get("reasons") or []) if str(r).strip()][:3]
    return {
        "ai_probability": round(prob, 1),
        "category": cat,
        "suspicious_cells": cells,
        "reasons": reasons,
    }


def _split_patches(img: Image.Image, grid: int) -> List[Image.Image]:
    w, h = img.size
    pw, ph = w // grid, h // grid
    return [
        img.crop((c * pw, r * ph, (c + 1) * pw, (r + 1) * ph))
        for r in range(grid)
        for c in range(grid)
    ]


def _fft_score(gray: np.ndarray) -> Tuple[float, float]:
    """High-frequency energy ratio and spectral peak score. Returns (ai_score, hf_ratio)."""
    g = cv2.resize(gray, (256, 256)).astype(np.float32)
    g -= g.mean()
    window = np.outer(np.hanning(256), np.hanning(256))
    spec = np.abs(np.fft.fftshift(np.fft.fft2(g * window)))
    spec = np.log1p(spec)
    yy, xx = np.indices(spec.shape)
    rr = np.hypot(yy - 128, xx - 128)
    low = spec[rr < 32].mean()
    high = spec[(rr >= 64) & (rr < 128)].mean()
    hf_ratio = float(high / max(low, 1e-6))
    # Periodic upsampling artifacts: strong isolated spikes in the high band
    band = spec[(rr >= 48) & (rr < 128)]
    peak = float((band.max() - band.mean()) / max(band.std(), 1e-6))

    # Calibrated baseline so normal camera photos (hf_ratio 0.30-0.85, peak < 9.5) stay ~25-46
    score = 38.0
    if peak > 9.5:
        score += min(34.0, (peak - 9.5) * 6.0)
    elif peak < 7.0:
        score -= (7.0 - peak) * 2.5

    if hf_ratio < 0.22:
        score += min(24.0, (0.22 - hf_ratio) * 140.0)
    elif hf_ratio > 0.45:
        score -= min(12.0, (hf_ratio - 0.45) * 22.0)

    return round(max(12.0, min(88.0, score)), 1), round(hf_ratio, 3)


def _ela(img: Image.Image, quality: int = 90) -> Tuple[float, np.ndarray]:
    """Error Level Analysis: returns (ai_score, ela_map normalized 0-1 at image size)."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(img, dtype=np.float32) - np.asarray(resaved, dtype=np.float32)).mean(axis=2)
    mean_err = float(diff.mean())
    ela_map = diff / max(diff.max(), 1e-6)
    # Block-wise variance: localized splices push cv > 1.25; ordinary sky/subject JPEGs sit ~0.3-1.0
    h, w = diff.shape
    bh, bw = max(1, h // 8), max(1, w // 8)
    blocks = [diff[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw].mean() for r in range(8) for c in range(8)]
    cv = float(np.std(blocks) / max(np.mean(blocks), 1e-6))

    score = 36.0 + max(0.0, cv - 0.95) * 28.0
    if cv < 0.55 and mean_err >= 0.9:
        score -= 6.0
    if mean_err < 0.65:
        score += 18.0  # unusually flat error typical of synthetic smoothness
    return round(max(14.0, min(86.0, score)), 1), ela_map


def _metadata_check(data: bytes, img_raw: Image.Image) -> Tuple[Optional[float], Dict[str, Any]]:
    """EXIF, software tags, C2PA/watermark markers. Returns (ai_score or None, info)."""
    info: Dict[str, Any] = {
        "has_exif": False, "camera": None, "software": None,
        "c2pa_manifest": False, "ai_marker": None, "notes": [],
    }
    try:
        exif = img_raw.getexif()
        if exif:
            info["has_exif"] = True
            tags = {ExifTags.TAGS.get(k, k): v for k, v in exif.items()}
            make, model = tags.get("Make"), tags.get("Model")
            if make or model:
                info["camera"] = f"{make or ''} {model or ''}".strip()
            if tags.get("Software"):
                info["software"] = str(tags["Software"])[:80]
    except Exception:
        pass

    lowered = data[:2_000_000].lower()
    if b"c2pa" in lowered or b"jumbf" in lowered or b"contentcredentials" in lowered:
        info["c2pa_manifest"] = True
        info["notes"].append("Content Credentials (C2PA) manifest present; review provenance with a C2PA validator.")
    text_meta = " ".join(str(v) for v in getattr(img_raw, "info", {}).values() if isinstance(v, (str, bytes)))
    haystack = (text_meta.lower() + " " + (info["software"] or "").lower())
    for hint in _AI_SOFTWARE_HINTS:
        if hint in haystack or hint.encode() in lowered[:200_000]:
            info["ai_marker"] = hint
            break
    if b"parameters" in str(getattr(img_raw, "info", {}).keys()).lower().encode() and "steps" in text_meta.lower():
        info["ai_marker"] = info["ai_marker"] or "stable-diffusion-params"

    if info["ai_marker"]:
        info["notes"].append(f"Metadata names an AI generator ({info['ai_marker']}).")
        return 92.0, info
    if info["software"] and any(h in info["software"].lower() for h in _EDIT_SOFTWARE_HINTS):
        info["notes"].append(f"Edited with {info['software']}.")
        return 52.0, info
    if info["camera"]:
        info["notes"].append(f"Camera metadata present ({info['camera']}).")
        return 18.0, info
    info["notes"].append("No camera EXIF found (normal for WhatsApp/social-media photos, screenshots, or AI output).")
    return 48.0, info


def _colorize_heatmap(grid_scores: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Smoothly upsample grid scores to a color heatmap (RGBA uint8)."""
    heat = cv2.resize(grid_scores.astype(np.float32) / 100.0, size, interpolation=cv2.INTER_CUBIC)
    heat = np.clip(heat, 0, 1)
    colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    alpha = (np.clip((heat - 0.35) / 0.65, 0, 1) * 170).astype(np.uint8)
    return np.dstack([colored, alpha])


def _png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def analyze_image_bytes(
    data: bytes,
    with_heatmap: bool = True,
    use_vision_llm: bool = True,
) -> Dict[str, Any]:
    """Analyze one image from raw bytes and return calibrated AI/real probabilities."""
    try:
        raw = Image.open(io.BytesIO(data))
        raw.load()
    except Exception as exc:
        raise ValueError("Could not decode image. File may be corrupted or unsupported.") from exc
    meta_score, meta = _metadata_check(data, raw)
    img = _prepare_rgb(raw)
    gray = np.asarray(img.convert("L"))
    w, h = img.size

    # 1) HF classifier on full image + patch grid (or Gemini Vision when HF disabled)
    patches = _split_patches(img, GRID)
    cls = _classify_pil([img] + patches)
    full_cls: Optional[float] = None
    patch_scores: Optional[np.ndarray] = None
    vision: Optional[Dict[str, Any]] = None

    if cls is not None:
        full_cls = cls[0]
        patch_scores = np.array(cls[1:]).reshape(GRID, GRID)
    elif use_vision_llm:
        vision = _vision_forensics(img)

    # 2) Local forensic patch scores (FFT + ELA per patch)
    fft_score, hf_ratio = _fft_score(gray)
    ela_score, ela_map = _ela(img)
    local_patch = np.zeros((GRID, GRID))
    ph, pw = h // GRID, w // GRID
    for r in range(GRID):
        for c in range(GRID):
            g = gray[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            if g.shape[0] < 16 or g.shape[1] < 16:
                local_patch[r, c] = 42.0
                continue
            s, _ = _fft_score(g)
            e = ela_map[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw].mean()
            local_patch[r, c] = max(8.0, min(92.0, 0.7 * s + 0.3 * (24.0 + e * 90.0)))

    if patch_scores is not None:
        grid = patch_scores * 0.7 + local_patch * 0.3
    elif vision is not None:
        base = max(10.0, min(88.0, vision["ai_probability"]))
        vgrid = np.full((GRID, GRID), base, dtype=float)
        for idx in vision["suspicious_cells"]:
            r, c = divmod(idx, GRID)
            vgrid[r, c] = max(vgrid[r, c], min(95.0, max(72.0, base + 18.0)))
        grid = vgrid * 0.8 + local_patch * 0.2
    else:
        grid = local_patch

    patch_mean = float(grid.mean())
    patch_std = float(grid.std())

    if full_cls is not None:
        cls_name = "AI-Image Classifier (HF)"
        cls_score: Optional[float] = full_cls
        cls_weight = 0.40
        cls_detail = "Vision transformer on full image"
        patch_signal: Optional[float] = patch_mean
        patch_weight = 0.20
    elif vision is not None:
        cls_name = "AI-Image Classifier (Gemini Vision)"
        cls_score = vision["ai_probability"]
        cls_weight = 0.58
        cls_detail = "Multimodal visual forensics assessment"
        patch_signal = patch_mean
        patch_weight = 0.14
    else:
        cls_name = "AI-Image Classifier (HF)"
        cls_score = None
        cls_weight = 0.40
        cls_detail = "Classifier unavailable; forensic heuristics only"
        patch_signal = None
        patch_weight = 0.20

    meta_weight = 0.18 if (meta["camera"] or meta["ai_marker"]) else 0.06

    signals = [
        SignalScore(cls_name, cls_score, cls_weight, cls_detail,
                    round(cls_score, 1) if cls_score is not None else None),
        SignalScore("Patch-Grid Analysis", patch_signal, patch_weight,
                    f"{GRID}x{GRID} patches, spread={patch_std:.1f}", round(patch_mean, 1)),
        SignalScore("Error Level Analysis", ela_score, 0.12, "JPEG re-compression inconsistency", ela_score),
        SignalScore("Metadata / C2PA / Watermark", meta_score, meta_weight,
                    "; ".join(meta["notes"]) or "n/a", meta),
        SignalScore("FFT Frequency Artifacts", fft_score, 0.12, f"HF/LF ratio={hf_ratio}", hf_ratio),
    ]
    quality = 0.95 if cls_score is not None else 0.55
    fused = fuse_signals(signals, sample_quality=quality, verdict_labels={
        "ai": "Likely AI-Generated", "uncertain": "Uncertain / Mixed Signals", "real": "Likely Real Photo"})
    ai_prob = fused["ai_probability"]

    # Fully AI / partially AI-edited / real
    hot = float((grid >= 60).mean())
    if meta["ai_marker"]:
        category = "fully_ai"
    elif fused["uncertain_band"]["in_band"]:
        category = "uncertain"
    elif ai_prob < 40.0:
        category = "real"
    elif vision is not None:
        category = vision["category"]
        if category == "real" and ai_prob >= 60:
            category = "uncertain"
    elif ai_prob >= 60 and hot >= 0.6 and patch_std < 18:
        category = "fully_ai"
    elif ai_prob >= 60 or (hot >= 0.15 and patch_std >= 14):
        category = "partially_ai_edited"
    else:
        category = "real"

    category_label = {
        "fully_ai": "Fully AI-generated",
        "partially_ai_edited": "Partially AI-edited / composited",
        "real": "Likely real / unedited",
        "uncertain": "Uncertain",
    }[category]

    reasons: List[str] = []
    if vision is not None:
        reasons.extend(vision["reasons"])
    elif full_cls is not None:
        reasons.append(f"Image classifier AI likelihood: {full_cls:.0f}%.")
    else:
        reasons.append("Image classifier unavailable; result relies on forensic signals only (lower confidence).")
    reasons.extend(meta["notes"][:2])
    if hot > 0:
        reasons.append(f"{int(hot * GRID * GRID)} of {GRID * GRID} regions look suspicious (score >= 60%).")
    if hf_ratio < 0.35:
        reasons.append("Frequency spectrum is unusually smooth, which can indicate generative upsampling.")
    if patch_std >= 14:
        reasons.append("Large variation between regions suggests local editing or compositing.")

    result: Dict[str, Any] = {
        "modality": "image",
        "ai_probability": ai_prob,
        "real_probability": fused["real_probability"],
        "uncertain_band": fused["uncertain_band"],
        "confidence": fused["confidence"],
        "verdict": fused["verdict"],
        "category": category,
        "category_label": category_label,
        "signal_breakdown": fused["signal_breakdown"],
        "grid": [[round(float(v), 1) for v in row] for row in grid],
        "metadata": meta,
        "image_size": [w, h],
        "reasons": reasons[:6],
        "disclaimer": PROBABILITY_DISCLAIMER,
    }
    if with_heatmap:
        result["heatmap_png"] = _png_b64(_colorize_heatmap(grid, (w, h)))
        buf = io.BytesIO()
        img.save(buf, "JPEG", quality=82)
        result["preview_jpeg"] = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
    return result
