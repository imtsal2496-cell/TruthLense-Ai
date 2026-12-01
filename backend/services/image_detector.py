"""Multi-signal AI image detection: HF classifier, patch grid heatmap, ELA, metadata/C2PA, FFT."""

import base64
import io
import math
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import ExifTags, Image

from models.loader import model_registry
from services.ensemble import SignalScore, clamp_prob, fuse_signals
from utils.explain import PROBABILITY_DISCLAIMER
from utils.logger import get_logger

logger = get_logger("truthlens.image_detector")

MAX_SIDE = 1024
GRID = 4  # patch grid GRID x GRID

_AI_SOFTWARE_HINTS = (
    "midjourney", "dall-e", "dalle", "stable diffusion", "stablediffusion", "firefly",
    "comfyui", "automatic1111", "novelai", "leonardo", "imagen", "openai", "runway",
)
_EDIT_SOFTWARE_HINTS = ("photoshop", "gimp", "lightroom", "snapseed", "canva", "pixelmator")
_AI_LABEL_HINTS = ("artificial", "ai", "fake", "generated", "synthetic")
_REAL_LABEL_HINTS = ("human", "real", "authentic")


def _load_image(data: bytes) -> Image.Image:
    """Decode image bytes safely and downscale for bounded compute."""
    img = Image.open(io.BytesIO(data))
    img.load()
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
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
    # Periodic upsampling artifacts: strong isolated peaks in the high band
    band = spec[(rr >= 48) & (rr < 128)]
    peak = float((band.max() - band.mean()) / max(band.std(), 1e-6))
    score = 50.0
    score += (peak - 6.0) * 4.0
    score += (0.55 - hf_ratio) * 40.0
    return round(max(10.0, min(90.0, score)), 1), round(hf_ratio, 3)


def _ela(img: Image.Image, quality: int = 90) -> Tuple[float, np.ndarray]:
    """Error Level Analysis: returns (ai_score, ela_map normalized 0-1 at image size)."""
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")
    diff = np.abs(np.asarray(img, dtype=np.float32) - np.asarray(resaved, dtype=np.float32)).mean(axis=2)
    mean_err = float(diff.mean())
    ela_map = diff / max(diff.max(), 1e-6)
    # Block-wise variance: edited/composited regions show inconsistent error levels
    h, w = diff.shape
    bh, bw = max(1, h // 8), max(1, w // 8)
    blocks = [diff[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw].mean() for r in range(8) for c in range(8)]
    cv = float(np.std(blocks) / max(np.mean(blocks), 1e-6))
    score = 40.0 + min(35.0, cv * 30.0)
    if mean_err < 1.2:
        score += 8.0  # unusually uniform error, typical of synthetic smoothness
    return round(max(10.0, min(88.0, score)), 1), ela_map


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
        return 55.0, info
    if info["camera"]:
        info["notes"].append(f"Camera metadata present ({info['camera']}).")
        return 22.0, info
    info["notes"].append("No camera EXIF found (common for AI output, screenshots and social-media re-uploads).")
    return 55.0, info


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


def analyze_image_bytes(data: bytes, with_heatmap: bool = True) -> Dict[str, Any]:
    """Analyze one image from raw bytes and return calibrated AI/real probabilities."""
    try:
        raw = Image.open(io.BytesIO(data))
        raw.load()
    except Exception as exc:
        raise ValueError("Could not decode image. File may be corrupted or unsupported.") from exc
    img = _load_image(data)
    gray = np.asarray(img.convert("L"))
    w, h = img.size

    # 1) HF classifier on full image + patch grid (batched together)
    patches = _split_patches(img, GRID)
    cls = _classify_pil([img] + patches)
    full_cls: Optional[float] = None
    patch_scores: Optional[np.ndarray] = None
    if cls is not None:
        full_cls = cls[0]
        patch_scores = np.array(cls[1:]).reshape(GRID, GRID)

    # 2) Local forensic patch scores (FFT + ELA per patch) as fallback/blend
    fft_score, hf_ratio = _fft_score(gray)
    ela_score, ela_map = _ela(img)
    local_patch = np.zeros((GRID, GRID))
    ph, pw = h // GRID, w // GRID
    for r in range(GRID):
        for c in range(GRID):
            g = gray[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw]
            if g.shape[0] < 16 or g.shape[1] < 16:
                local_patch[r, c] = 50.0
                continue
            s, _ = _fft_score(g)
            e = ela_map[r * ph:(r + 1) * ph, c * pw:(c + 1) * pw].mean()
            local_patch[r, c] = max(5.0, min(95.0, 0.7 * s + 0.3 * (30 + e * 120)))
    grid = patch_scores * 0.7 + local_patch * 0.3 if patch_scores is not None else local_patch

    meta_score, meta = _metadata_check(data, raw)

    patch_mean = float(grid.mean())
    patch_std = float(grid.std())
    patch_signal = patch_mean if patch_scores is not None else None

    signals = [
        SignalScore("AI-Image Classifier (HF)", full_cls, 0.40, "Vision transformer on full image",
                    round(full_cls, 1) if full_cls is not None else None),
        SignalScore("Patch-Grid Analysis", patch_signal, 0.20,
                    f"{GRID}x{GRID} patches, spread={patch_std:.1f}", round(patch_mean, 1)),
        SignalScore("Error Level Analysis", ela_score, 0.12, "JPEG re-compression inconsistency", ela_score),
        SignalScore("Metadata / C2PA / Watermark", meta_score, 0.16,
                    "; ".join(meta["notes"]) or "n/a", meta),
        SignalScore("FFT Frequency Artifacts", fft_score, 0.12, f"HF/LF ratio={hf_ratio}", hf_ratio),
    ]
    quality = 1.0 if full_cls is not None else 0.6
    fused = fuse_signals(signals, sample_quality=quality, verdict_labels={
        "ai": "Likely AI-Generated", "uncertain": "Uncertain / Mixed Signals", "real": "Likely Real Photo"})
    ai_prob = fused["ai_probability"]

    # Fully AI / partially AI-edited / real
    hot = float((grid >= 60).mean())
    if fused["uncertain_band"]["in_band"]:
        category = "uncertain"
    elif ai_prob >= 60 and hot >= 0.6 and patch_std < 18:
        category = "fully_ai"
    elif ai_prob >= 60 or (hot >= 0.15 and patch_std >= 14):
        category = "partially_ai_edited"
    else:
        category = "real"
    if meta["ai_marker"]:
        category = "fully_ai"
    category_label = {
        "fully_ai": "Fully AI-generated",
        "partially_ai_edited": "Partially AI-edited / composited",
        "real": "Likely real / unedited",
        "uncertain": "Uncertain",
    }[category]

    reasons: List[str] = []
    if full_cls is not None:
        reasons.append(f"Image classifier AI likelihood: {full_cls:.0f}%.")
    else:
        reasons.append("Image classifier unavailable; result relies on forensic signals only (lower confidence).")
    reasons.extend(meta["notes"][:2])
    if hot > 0:
        reasons.append(f"{int(hot * GRID * GRID)} of {GRID * GRID} regions look suspicious (score >= 60%).")
    if hf_ratio < 0.5:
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
