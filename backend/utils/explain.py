"""Human-readable explainability helpers and standard probabilistic disclaimers."""

from typing import Any, Dict, List

PROBABILITY_DISCLAIMER = (
    "Probabilistic Estimate Only: AI detection and fact-checking indicators are "
    "statistical signals, not definitive proof. Models can produce false positives "
    "or false negatives—especially on short, edited, or non-English inputs—and "
    "should never be used as sole legal, academic, or disciplinary evidence."
)


def build_text_reasons(metrics: Dict[str, Any], ai_prob: float) -> List[str]:
    """Translate text detection signal metrics into plain-language reasons."""
    reasons: List[str] = []

    hf_score = metrics.get("hf_classifier_score")
    if hf_score is not None:
        if hf_score >= 65:
            reasons.append(
                f"Transformer classifier flagged strong synthetic phrasing patterns ({hf_score:.1f}% AI likelihood)."
            )
        elif hf_score <= 35:
            reasons.append(
                f"Transformer classifier found predominantly natural human phrasing ({100 - hf_score:.1f}% human likelihood)."
            )
        else:
            reasons.append(
                f"Transformer classifier placed phrasing near the boundary ({hf_score:.1f}% AI likelihood)."
            )

    ppl = metrics.get("perplexity")
    if ppl is not None:
        if ppl < 38:
            reasons.append(
                f"Low language-model perplexity ({ppl:.1f}) suggests highly predictable next-token choices common in AI prose."
            )
        elif ppl > 95:
            reasons.append(
                f"Higher language-model perplexity ({ppl:.1f}) reflects less predictable, human-like word selection."
            )
        else:
            reasons.append(f"Moderate perplexity ({ppl:.1f}) sits between typical human and synthetic baselines.")

    burst_cv = metrics.get("burstiness_cv")
    if burst_cv is not None:
        if burst_cv < 0.34:
            reasons.append(
                f"Low sentence-length burstiness (CV={burst_cv:.2f}) shows uniform sentence rhythm typical of LLM output."
            )
        elif burst_cv > 0.55:
            reasons.append(
                f"High sentence-length variation (CV={burst_cv:.2f}) mirrors natural human writing cadence."
            )

    rep_rate = metrics.get("ngram_repetition_pct")
    if rep_rate is not None and rep_rate >= 6.0:
        reasons.append(f"Elevated n-gram repetition ({rep_rate:.1f}%) indicates templated phrasing.")

    ttr = metrics.get("lexical_diversity")
    if ttr is not None and ttr < 0.42:
        reasons.append(f"Compressed vocabulary diversity (MATTR/TTR={ttr:.2f}) reinforces synthetic uniformity.")

    cliche_hits = metrics.get("ai_marker_count", 0)
    if cliche_hits >= 2:
        reasons.append(f"Detected {cliche_hits} frequent LLM transitional/discourse markers.")

    if metrics.get("word_count", 0) < 35:
        reasons.append("Short sample length (<35 words) lowers certainty; longer passages improve calibration.")

    if not reasons:
        if ai_prob >= 60:
            reasons.append("Combined statistical features lean toward AI-generated text.")
        elif ai_prob <= 40:
            reasons.append("Combined statistical features lean toward human-written text.")
        else:
            reasons.append("Signals conflict or fall within the 40–60% uncertain band.")

    return reasons[:5]
