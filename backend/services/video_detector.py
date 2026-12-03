"""Video AI detection: frame sampling + image pipeline + temporal checks + optional contact-sheet vision."""

import asyncio
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from config import get_settings
from services.ensemble import SignalScore, fuse_signals
from services.gemini_client import GeminiError, gemini_configured, gemini_generate_vision_sync, parse_json_loose
from services.image_detector import analyze_image_bytes
from utils.explain import PROBABILITY_DISCLAIMER
from utils.file_validation import cleanup_temp_file
from utils.logger import get_logger

logger = get_logger("truthlens.video")

JOB_TTL_SECONDS = 3600
_jobs: Dict[str, Dict[str, Any]] = {}
_lock = threading.Lock()


# ---------------- job store ----------------
def create_job() -> str:
    job_id = uuid.uuid4().hex
    with _lock:
        _purge_old()
        _jobs[job_id] = {
            "id": job_id, "status": "queued", "progress": 0, "stage": "Queued",
            "result": None, "error": None, "created": time.time(),
        }
    return job_id


def update_job(job_id: str, **fields: Any) -> None:
    with _lock:
        if job_id in _jobs:
            _jobs[job_id].update(fields)


def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    with _lock:
        job = _jobs.get(job_id)
        return dict(job) if job else None


def _purge_old() -> None:
    now = time.time()
    for jid in [j for j, v in _jobs.items() if now - v["created"] > JOB_TTL_SECONDS]:
        _jobs.pop(jid, None)


# ---------------- analysis ----------------
def audio_metadata_check(path: Path) -> Dict[str, Any]:
    """Inspect container/audio metadata with PyAV. Weak signal: absence of audio is common in AI clips."""
    info: Dict[str, Any] = {
        "has_audio": False, "audio_codec": None, "sample_rate": None, "encoder": None,
        "duration_mismatch_sec": None, "notes": [],
    }
    try:
        import av

        with av.open(str(path)) as container:
            tags = {k.lower(): v for k, v in (container.metadata or {}).items()}
            info["encoder"] = tags.get("encoder") or tags.get("software")
            audio = next((s for s in container.streams if s.type == "audio"), None)
            video = next((s for s in container.streams if s.type == "video"), None)
            if audio is not None:
                info["has_audio"] = True
                info["audio_codec"] = audio.codec_context.name
                info["sample_rate"] = audio.codec_context.sample_rate
            if audio is not None and video is not None and audio.duration and video.duration:
                a = float(audio.duration * audio.time_base)
                v = float(video.duration * video.time_base)
                info["duration_mismatch_sec"] = round(abs(a - v), 2)
    except Exception as exc:
        info["notes"].append(f"Could not read container metadata ({type(exc).__name__}).")
        return info
    score_notes = info["notes"]
    if not info["has_audio"]:
        score_notes.append("No audio track (common for generated or screen-recorded clips; weak signal).")
    elif info["duration_mismatch_sec"] and info["duration_mismatch_sec"] > 1.5:
        score_notes.append(f"Audio and video durations differ by {info['duration_mismatch_sec']}s (possible re-muxing).")
    if info["encoder"]:
        score_notes.append(f"Encoder tag: {info['encoder']}.")
    return info


def _audio_score(info: Dict[str, Any]) -> Optional[float]:
    if info["notes"] and any("Could not read" in n for n in info["notes"]):
        return None
    score = 50.0
    if not info["has_audio"]:
        score += 8.0
    if info["duration_mismatch_sec"] and info["duration_mismatch_sec"] > 1.5:
        score += 8.0
    if info["has_audio"] and not info["duration_mismatch_sec"]:
        score -= 6.0
    return round(score, 1)


def _flicker_score(brightness: List[float]) -> tuple:
    """Frame-to-frame brightness instability, normalised. Returns (ai_score, cv)."""
    if len(brightness) < 3:
        return 50.0, 0.0
    diffs = np.abs(np.diff(np.array(brightness)))
    cv = float(diffs.std() / max(diffs.mean(), 1e-6))
    mean_jump = float(diffs.mean())
    score = 40.0 + min(30.0, mean_jump * 2.5) + min(15.0, cv * 6.0)
    return round(max(10.0, min(90.0, score)), 1), round(cv, 3)


def _to_flow_gray(frame: np.ndarray) -> np.ndarray:
    """Convert BGR frame into tiny 256x144 grayscale array immediately to cap RAM usage."""
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (256, 144))


def _flow_smoothness(pairs: List[Tuple[np.ndarray, np.ndarray]]) -> tuple:
    """Optical-flow spatial smoothness between consecutive frames. Returns (ai_score, roughness)."""
    rough: List[float] = []
    for a, b in pairs:
        ga = a if a.ndim == 2 and a.shape == (144, 256) else _to_flow_gray(a)
        gb = b if b.ndim == 2 and b.shape == (144, 256) else _to_flow_gray(b)
        flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.linalg.norm(flow, axis=2)
        gx, gy = np.gradient(mag)
        rough.append(float(np.hypot(gx, gy).mean() / max(mag.mean(), 1e-3)))
    if not rough:
        return 50.0, 0.0
    r = float(np.mean(rough))
    score = 42.0 + min(35.0, max(0.0, r - 0.35) * 40.0)
    if r < 0.05:
        score += 6.0
    return round(max(10.0, min(88.0, score)), 1), round(r, 3)


def _contact_sheet_vision(thumbs: List[np.ndarray]) -> Optional[Dict[str, Any]]:
    """Run a single Gemini Vision call across up to 4 keyframes arranged as a 2x2 contact sheet."""
    if not thumbs or not gemini_configured():
        return None
    tiles = [cv2.resize(t, (320, 180)) for t in thumbs[:4]]
    while len(tiles) < 4:
        tiles.append(tiles[-1])
    top = np.hstack([tiles[0], tiles[1]])
    bot = np.hstack([tiles[2], tiles[3]])
    sheet = np.vstack([top, bot])
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        return None
    try:
        raw = gemini_generate_vision_sync(
            buf.tobytes(),
            mime_type="image/jpeg",
            prompt=(
                "These 4 panels are sequential keyframes from a video clip. Assess whether this looks like "
                "a genuine real-world camera recording (ai_probability 5-28) or an AI-generated / deepfake clip "
                "(ai_probability 68-95). Return ONLY JSON: {\"ai_probability\": int 0-100, \"reason\": string}."
            ),
            json_mode=True,
            temperature=0.1,
            timeout=20.0,
        )
    except GeminiError as exc:
        logger.warning("Video Gemini Vision unavailable: %s", exc)
        return None
    data = parse_json_loose(raw)
    if not isinstance(data, dict):
        return None
    try:
        prob = max(0.0, min(100.0, float(data.get("ai_probability", 50.0))))
    except (TypeError, ValueError):
        return None
    return {"ai_probability": round(prob, 1), "reason": str(data.get("reason") or "").strip()[:220]}


def analyze_video_file(path: Path, progress: Optional[Callable[[int, str], None]] = None) -> Dict[str, Any]:
    """Sample frames, run the image pipeline per frame, add temporal and audio checks."""
    settings = get_settings()
    report = progress or (lambda p, s: None)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Could not open video. The file may be corrupted or use an unsupported codec.")

    frames_out: List[Dict[str, Any]] = []
    brightness: List[float] = []
    pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    thumbs: List[np.ndarray] = []
    fps = 25.0
    duration = 0.0

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        report(5, "Sampling frames")

        sampled_items: List[Tuple[int, np.ndarray]] = []
        if total > 0:
            duration = total / fps
            interval = max(0.2, settings.VIDEO_SAMPLE_INTERVAL_SEC)
            count = min(settings.VIDEO_MAX_FRAMES, max(1, int(duration // interval) + 1))
            step = max(1, int(total / count))
            indices = [min(total - 1, i * step) for i in range(count)]
            for idx in indices:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                ok2, nxt = cap.read()
                if ok2 and nxt is not None:
                    pairs.append((_to_flow_gray(frame), _to_flow_gray(nxt)))
                sampled_items.append((idx, frame))
        else:
            # Handle WebM/MKV/VFR containers where OpenCV reports frame_count <= 0
            step = max(1, int(fps * max(0.5, settings.VIDEO_SAMPLE_INTERVAL_SEC)))
            prev_gray = None
            for idx in range(300):
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                cur_gray = _to_flow_gray(frame)
                if idx % step == 0 and len(sampled_items) < settings.VIDEO_MAX_FRAMES:
                    sampled_items.append((idx, frame))
                elif prev_gray is not None and (idx - 1) % step == 0 and len(pairs) < settings.VIDEO_MAX_FRAMES:
                    pairs.append((prev_gray, cur_gray))
                prev_gray = cur_gray
                duration = (idx + 1) / fps
    finally:
        cap.release()

    if not sampled_items:
        raise ValueError("Video has no readable frames.")

    thumb_stride = max(1, len(sampled_items) // 4)
    for n, (idx, frame) in enumerate(sampled_items):
        if len(thumbs) < 4 and n % thumb_stride == 0:
            thumbs.append(cv2.resize(frame, (320, 180)))
        brightness.append(float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()))
        ok_enc, buf = cv2.imencode(".png", frame)
        if ok_enc:
            try:
                res = analyze_image_bytes(buf.tobytes(), with_heatmap=False, use_vision_llm=False)
                frames_out.append({
                    "index": idx,
                    "timestamp_sec": round(idx / fps, 2),
                    "ai_probability": res["ai_probability"],
                    "verdict": res["verdict"],
                    "category": res["category"],
                })
            except Exception as exc:
                logger.warning("Frame analysis skipped: %s", type(exc).__name__)
        report(5 + int(80 * (n + 1) / len(sampled_items)), f"Analysing frame {n + 1}/{len(sampled_items)}")

    if not frames_out:
        raise ValueError("No frames could be analysed.")

    vision_sheet = None
    if not settings.ALLOW_MODEL_DOWNLOAD:
        report(86, "Visual keyframe check")
        vision_sheet = _contact_sheet_vision(thumbs)

    report(90, "Temporal consistency checks")
    flicker, flicker_cv = _flicker_score(brightness)
    flow, rough = _flow_smoothness(pairs)
    report(94, "Audio metadata")
    audio = audio_metadata_check(path)

    probs = [f["ai_probability"] for f in frames_out]
    frame_mean = float(np.mean(probs))
    frame_signal = 0.7 * frame_mean + 0.3 * float(np.percentile(probs, 75))

    signals = [
        SignalScore("Per-frame image pipeline", frame_signal, 0.48 if vision_sheet else 0.60,
                    f"{len(frames_out)} frames, mean {frame_mean:.1f}%"),
        SignalScore("Flicker / brightness stability", flicker if len(brightness) >= 3 else None, 0.12, f"CV={flicker_cv}"),
        SignalScore("Optical-flow smoothness", flow if pairs else None, 0.16, f"roughness={rough}"),
        SignalScore("Audio / container metadata", _audio_score(audio), 0.10, "; ".join(audio["notes"]) or "ok"),
    ]
    if vision_sheet:
        signals.append(SignalScore("Keyframe Vision Check (Gemini)", vision_sheet["ai_probability"], 0.34,
                                   vision_sheet["reason"] or "2x2 keyframe sheet"))

    quality = min(1.0, (0.65 if vision_sheet else 0.45) + len(frames_out) / 14.0)
    fused = fuse_signals(signals, sample_quality=quality, verdict_labels={
        "ai": "Likely AI-Generated / Manipulated", "uncertain": "Uncertain / Mixed Signals", "real": "Likely Authentic"})

    reasons = [f"{len(frames_out)} frames analysed; average frame AI likelihood {frame_mean:.0f}% "
               f"(peak {max(probs):.0f}%)."]
    if vision_sheet and vision_sheet["reason"]:
        reasons.insert(0, vision_sheet["reason"])
    if flow > 60:
        reasons.append("Optical flow shows irregular motion patterns that can indicate warping or morphing.")
    if flicker > 60:
        reasons.append("Brightness fluctuates unusually between sampled frames.")
    reasons.extend(audio["notes"][:2])
    if len(frames_out) < 4:
        reasons.append("Very few frames were available, which lowers reliability.")

    return {
        "modality": "video",
        "ai_probability": fused["ai_probability"],
        "real_probability": fused["real_probability"],
        "uncertain_band": fused["uncertain_band"],
        "confidence": fused["confidence"],
        "verdict": fused["verdict"],
        "signal_breakdown": fused["signal_breakdown"],
        "duration_sec": round(duration, 2),
        "fps": round(fps, 2),
        "frames": frames_out,
        "audio": audio,
        "reasons": reasons[:6],
        "disclaimer": PROBABILITY_DISCLAIMER,
    }


async def run_video_job(job_id: str, path: Path) -> None:
    """Run analysis for a job in a worker thread; always delete the uploaded file."""
    def progress(p: int, stage: str) -> None:
        update_job(job_id, progress=p, stage=stage)

    update_job(job_id, status="running", stage="Starting")
    try:
        result = await asyncio.to_thread(analyze_video_file, path, progress)
        update_job(job_id, status="done", progress=100, stage="Complete", result=result)
    except ValueError as exc:
        update_job(job_id, status="error", error=str(exc), stage="Failed")
    except Exception as exc:
        logger.error("Video job failed: %s", type(exc).__name__)
        update_job(job_id, status="error", error="Video analysis failed unexpectedly.", stage="Failed")
    finally:
        cleanup_temp_file(path)
