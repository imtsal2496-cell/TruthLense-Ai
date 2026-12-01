"""Weighted signal calibration, uncertainty banding, and honesty guards."""

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional


UNCERTAIN_LOW = 40.0
UNCERTAIN_HIGH = 60.0
MIN_PROBABILITY = 1.5
MAX_PROBABILITY = 98.5


@dataclass
class SignalScore:
    """Single detection signal output with weight and availability flag."""

    name: str
    score: Optional[float]  # 0-100 AI likelihood; None if unavailable
    weight: float
    detail: str = ""
    raw_value: Any = None


def clamp_prob(value: float, low: float = MIN_PROBABILITY, high: float = MAX_PROBABILITY) -> float:
    """Keep probabilities strictly probabilistic (never 0% or 100%)."""
    return round(max(low, min(high, float(value))), 1)


def _calibrate_score(raw_score: float, sample_quality: float = 1.0) -> float:
    """Apply gentle temperature compression so borderline or low-evidence inputs stay honest."""
    centered = (raw_score - 50.0) / 50.0
    # Pull toward 50 when sample_quality < 1 (e.g., very short text or fallback-only)
    dampened = centered * (0.65 + 0.35 * max(0.0, min(1.0, sample_quality)))
    # Smooth S-curve compression inside [1.5, 98.5]
    squashed = 50.0 + 48.5 * math.tanh(1.35 * dampened)
    return clamp_prob(squashed)


def fuse_signals(
    signals: List[SignalScore],
    sample_quality: float = 1.0,
    verdict_labels: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Fuse weighted detector signals into calibrated AI/Real percentages and confidence."""
    active = [s for s in signals if s.score is not None and s.weight > 0]
    if not active:
        return {
            "ai_probability": 50.0,
            "real_probability": 50.0,
            "uncertain_band": {"low": UNCERTAIN_LOW, "high": UNCERTAIN_HIGH, "in_band": True},
            "confidence": 20.0,
            "verdict": (verdict_labels or {}).get("uncertain", "Uncertain / Insufficient Signal"),
            "active_signals": 0,
            "signal_breakdown": [],
        }

    total_weight = sum(s.weight for s in active)
    weighted_mean = sum(float(s.score) * s.weight for s in active) / total_weight
    ai_prob = _calibrate_score(weighted_mean, sample_quality=sample_quality)
    real_prob = round(100.0 - ai_prob, 1)

    # Agreement confidence: high when signals agree & coverage is strong
    variance = sum(s.weight * ((float(s.score) - weighted_mean) ** 2) for s in active) / total_weight
    std_dev = math.sqrt(variance)
    coverage_ratio = sum(s.weight for s in active) / max(1e-6, sum(s.weight for s in signals))
    extremity_bonus = abs(ai_prob - 50.0) * 0.45
    raw_confidence = (82.0 - std_dev * 1.15) * (0.55 + 0.45 * coverage_ratio) * (0.6 + 0.4 * sample_quality)
    confidence = round(max(18.0, min(94.0, raw_confidence + extremity_bonus * 0.2)), 1)

    in_uncertain = UNCERTAIN_LOW <= ai_prob <= UNCERTAIN_HIGH
    labels = verdict_labels or {
        "ai": "Likely AI-Generated",
        "uncertain": "Uncertain / Mixed Signals",
        "real": "Likely Human / Authentic",
    }

    if in_uncertain:
        verdict = labels["uncertain"]
    elif ai_prob > UNCERTAIN_HIGH:
        verdict = labels["ai"]
    else:
        verdict = labels["real"]

    breakdown = [
        {
            "name": s.name,
            "score": round(float(s.score), 1) if s.score is not None else None,
            "weight_pct": round((s.weight / total_weight) * 100.0, 1) if s.score is not None else 0.0,
            "available": s.score is not None,
            "detail": s.detail,
            "raw_value": s.raw_value,
        }
        for s in signals
    ]

    return {
        "ai_probability": ai_prob,
        "real_probability": real_prob,
        "uncertain_band": {
            "low": UNCERTAIN_LOW,
            "high": UNCERTAIN_HIGH,
            "in_band": in_uncertain,
        },
        "confidence": confidence,
        "verdict": verdict,
        "active_signals": len(active),
        "signal_breakdown": breakdown,
    }
