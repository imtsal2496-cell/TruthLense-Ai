"""Video AI detection: frame sampling + image pipeline + temporal checks, run as background jobs."""

import asyncio
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

from config import get_settings
from services.ensemble import SignalScore, fuse_signals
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
        _jobs[job_id] = {"id": job_id, "status": "queued", "progress": 0, "stage": "Queued",
                         "result": None, "error": None, "created": time.time()}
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
    info: Dict[str, Any] = {"has_audio": False, "audio_codec": None, "sample_rate": None, "encoder": None,
                            "duration_mismatch_sec": None, "notes": []}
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


def _flow_smoothness(pairs: List[tuple]) -> tuple:
    """Optical-flow spatial smoothness between consecutive frames. Returns (ai_score, roughness)."""
    rough: List[float] = []
    for a, b in pairs:
        ga, gb = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY), cv2.cvtColor(b, cv2.COLOR_BGR2GRAY)
        ga, gb = cv2.resize(ga, (256, 144)), cv2.resize(gb, (256, 144))
        flow = cv2.calcOpticalFlowFarneback(ga, gb, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        mag = np.linalg.norm(flow, axis=2)
        gx, gy = np.gradient(mag)
        rough.append(float(np.hypot(gx, gy).mean() / max(mag.mean(), 1e-3)))
    if not rough:
        return 50.0, 0.0
    r = float(np.mean(rough))
    # Warping/morphing artifacts raise local flow roughness; static or perfectly smooth is also unusual
    score = 42.0 + min(35.0, max(0.0, r - 0.35) * 40.0)
    if r < 0.05:
        score += 6.0
    return round(max(10.0, min(88.0, score)), 1), round(r, 3)


def analyze_video_file(path: Path, progress: Optional[Callable[[int, str], None]] = None) -> Dict[str, Any]:
    """Sample frames, run the image pipeline per frame, add temporal and audio checks."""
    settings = get_settings()
    report = progress or (lambda p, s: None)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Could not open video. The file may be corrupted or use an unsupported codec.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total > 0 else 0.0
    if total <= 0:
        cap.release()
        raise ValueError("Video has no readable frames.")

    interval = max(0.2, settings.VIDEO_SAMPLE_INTERVAL_SEC)
    count = min(settings.VIDEO_MAX_FRAMES, max(1, int(duration // interval) + 1))
    step = max(1, int(total / count))
    indices = [min(total - 1, i * step) for i in range(count)]

    frames_out: List[Dict[str, Any]] = []
    brightness: List[float] = []
    pairs: List[tuple] = []
    report(5, "Sampling frames")
    for n, idx in enumerate(indices):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok or frame is None:
            continue
        ok2, nxt = cap.read()
        if ok2 and nxt is not None:
            pairs.append((frame, nxt))
        brightness.append(float(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).mean()))
        ok_enc, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok_enc:
            try:
                res = analyze_image_bytes(buf.tobytes(), with_heatmap=False, use_vision_llm=False)
                frames_out.append({"index": idx, "timestamp_sec": round(idx / fps, 2),
                                   "ai_probability": res["ai_probability"], "verdict": res["verdict"],
                                   "category": res["category"]})
            except Exception as exc:
                logger.warning("Frame analysis skipped: %s", type(exc).__name__)
        report(5 + int(80 * (n + 1) / len(indices)), f"Analysing frame {n + 1}/{len(indices)}")
    cap.release()
    if not frames_out:
        raise ValueError("No frames could be analysed.")

    report(88, "Temporal consistency checks")
    flicker, flicker_cv = _flicker_score(brightness)
    flow, rough = _flow_smoothness(pairs)
    report(94, "Audio metadata")
    audio = audio_metadata_check(path)

    probs = [f["ai_probability"] for f in frames_out]
    frame_mean = float(np.mean(probs))
    # Emphasise suspicious frames: mean blended with the 75th percentile
    frame_signal = 0.7 * frame_mean + 0.3 * float(np.percentile(probs, 75))
    signals = [
        SignalScore("Per-frame image pipeline", frame_signal, 0.60, f"{len(frames_out)} frames, mean {frame_mean:.1f}%"),
        SignalScore("Flicker / brightness stability", flicker if len(brightness) >= 3 else None, 0.12, f"CV={flicker_cv}"),
        SignalScore("Optical-flow smoothness", flow if pairs else None, 0.18, f"roughness={rough}"),
        SignalScore("Audio / container metadata", _audio_score(audio), 0.10, "; ".join(audio["notes"]) or "ok"),
    ]
    quality = min(1.0, 0.5 + len(frames_out) / 12.0)
    fused = fuse_signals(signals, sample_quality=quality, verdict_labels={
        "ai": "Likely AI-Generated / Manipulated", "uncertain": "Uncertain / Mixed Signals", "real": "Likely Authentic"})

    reasons = [f"{len(frames_out)} frames analysed; average frame AI likelihood {frame_mean:.0f}% "
               f"(peak {max(probs):.0f}%)."]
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
