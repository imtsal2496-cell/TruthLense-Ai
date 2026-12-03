"""Multi-signal AI text detection engine with per-sentence scoring."""

import asyncio
import math
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import get_settings
from models.loader import model_registry
from services.ensemble import SignalScore, clamp_prob, fuse_signals
from services.gemini_client import GeminiError, gemini_configured, gemini_generate, parse_json_loose
from services.translator import translate_list, translate_text
from utils.explain import PROBABILITY_DISCLAIMER, build_text_reasons
from utils.language import detect_language
from utils.logger import get_logger
from utils.preprocessing import normalize_whitespace, split_sentences, truncate_for_model

logger = get_logger("truthlens.text_detector")

_AI_TRANSITION_PHRASES = (
    "moreover",
    "furthermore",
    "in conclusion",
    "it is important to note",
    "it is worth noting",
    "additionally",
    "consequently",
    "nevertheless",
    "in summary",
    "as an ai",
    "delve into",
    "testament to",
    "rich tapestry",
    "multifaceted",
    "pivotal role",
    "comprehensive overview",
    "landscape of",
    "paramount importance",
    "underscores the importance",
    "on the other hand",
)

_AI_LABEL_HINTS = ("chatgpt", "ai", "fake", "generated", "machine", "bot", "synthetic")
_HUMAN_LABEL_HINTS = ("human", "real", "original", "authentic")


def _extract_ai_prob_from_logits(logits_row: Any, id2label: Dict[int, str]) -> float:
    """Resolve the AI probability from HF classifier logits using id2label metadata."""
    import torch

    probs = torch.softmax(logits_row, dim=-1).detach().cpu().tolist()
    if len(probs) == 1:
        return float(probs[0]) * 100.0

    ai_idx: Optional[int] = None
    human_idx: Optional[int] = None
    for idx, label in id2label.items():
        low = str(label).lower()
        if any(h in low for h in _AI_LABEL_HINTS):
            ai_idx = int(idx)
        elif any(h in low for h in _HUMAN_LABEL_HINTS):
            human_idx = int(idx)

    if ai_idx is not None:
        return float(probs[ai_idx]) * 100.0
    if human_idx is not None:
        return (1.0 - float(probs[human_idx])) * 100.0
    # Default binary convention: index 1 is positive/AI
    return float(probs[min(1, len(probs) - 1)]) * 100.0


def _score_hf_classifier(texts: List[str]) -> Optional[List[float]]:
    """Run batched RoBERTa AI-text classification on text chunks or sentences."""
    bundle = model_registry.get_text_classifier()
    if bundle is None or not texts:
        return None

    tokenizer, model, device = bundle
    import torch

    id2label = getattr(model.config, "id2label", {0: "Human", 1: "AI"})
    scores: List[float] = []
    batch_size = 8

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch = [truncate_for_model(t, 1800) for t in texts[i : i + batch_size]]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            ).to(torch.device(device))
            outputs = model(**encoded)
            for row in outputs.logits:
                scores.append(_extract_ai_prob_from_logits(row, id2label))
    return scores


def _compute_perplexity(text: str) -> Tuple[Optional[float], Optional[float]]:
    """Compute sliding-window GPT-2/DistilGPT-2 perplexity and AI likelihood score."""
    bundle = model_registry.get_perplexity_model()
    if bundle is None:
        return None, None

    tokenizer, model, device = bundle
    import torch

    enc = tokenizer(text, return_tensors="pt", truncation=False)
    input_ids = enc.input_ids
    seq_len = input_ids.size(1)
    if seq_len < 6:
        return None, None

    max_len = min(512, getattr(model.config, "n_positions", 512))
    stride = 256
    nlls = []
    prev_end = 0

    with torch.no_grad():
        for begin in range(0, min(seq_len, 2048), stride):
            end = min(begin + max_len, seq_len)
            trg_len = end - prev_end
            chunk_ids = input_ids[:, begin:end].to(torch.device(device))
            target_ids = chunk_ids.clone()
            target_ids[:, :-trg_len] = -100
            outputs = model(chunk_ids, labels=target_ids)
            if not torch.isnan(outputs.loss):
                nlls.append(outputs.loss * trg_len)
            prev_end = end
            if end == seq_len:
                break

    if not nlls or prev_end == 0:
        return None, None

    ppl = float(torch.exp(torch.stack(nlls).sum() / prev_end).item())
    ppl = min(ppl, 5000.0)
    # Lower perplexity => higher predictability => higher AI likelihood
    # Smooth mapping: ppl 20 -> ~84, ppl 45 -> ~60, ppl 80 -> ~38, ppl 150 -> ~18
    log_ppl = math.log(max(ppl, 2.0))
    ai_score = 100.0 / (1.0 + math.exp((log_ppl - 3.95) * 1.45))
    return round(ppl, 2), round(ai_score, 1)


def _tokenize_words(text: str) -> List[str]:
    return re.findall(r"[\w\u0900-\u097F']+", text.lower(), flags=re.UNICODE)


def _compute_burstiness(sentences: List[str]) -> Tuple[float, Dict[str, Any]]:
    """Measure sentence-length variation and consecutive rhythm deltas."""
    lengths = [max(1, len(_tokenize_words(s))) for s in sentences if s.strip()]
    if len(lengths) < 2:
        return 50.0, {"burstiness_cv": None, "avg_sentence_len": float(lengths[0]) if lengths else 0.0}

    arr = np.array(lengths, dtype=float)
    mean_len = float(np.mean(arr))
    std_len = float(np.std(arr))
    cv = std_len / max(mean_len, 1.0)
    deltas = np.abs(np.diff(arr))
    mean_delta = float(np.mean(deltas)) if len(deltas) else 0.0

    # Uniform medium-to-long sentences (low CV) => higher AI likelihood
    # Human prose typically has CV > 0.45 and diverse short/long rhythm
    uniformity_score = 100.0 / (1.0 + math.exp((cv - 0.38) * 6.5))
    if 13.0 <= mean_len <= 24.0 and cv < 0.32:
        uniformity_score = min(92.0, uniformity_score + 10.0)
    if mean_delta >= 7.0 and cv >= 0.50:
        uniformity_score = max(12.0, uniformity_score - 8.0)

    return round(uniformity_score, 1), {
        "burstiness_cv": round(cv, 3),
        "avg_sentence_len": round(mean_len, 1),
        "sentence_len_std": round(std_len, 1),
    }


def _compute_stylometry(text: str, words: List[str]) -> Tuple[float, Dict[str, Any]]:
    """Compute lexical diversity (MATTR/TTR), n-gram repetition, and LLM marker density."""
    total_words = len(words)
    if total_words < 5:
        return 50.0, {
            "lexical_diversity": 1.0,
            "hapax_ratio": 1.0,
            "ngram_repetition_pct": 0.0,
            "ai_marker_count": 0,
            "contraction_rate_pct": 0.0,
        }

    # Moving-average Type-Token Ratio (window=50) avoids length bias
    window = min(50, total_words)
    if total_words <= window:
        mattr = len(set(words)) / total_words
    else:
        ttrs = [len(set(words[i : i + window])) / window for i in range(0, total_words - window + 1, 5)]
        mattr = sum(ttrs) / max(1, len(ttrs))

    counts = Counter(words)
    hapax_ratio = sum(1 for _, c in counts.items() if c == 1) / total_words

    # 3-gram repetition rate
    if total_words >= 6:
        trigrams = [tuple(words[i : i + 3]) for i in range(total_words - 2)]
        repeated_trigrams = sum(c - 1 for c in Counter(trigrams).values() if c > 1)
        ngram_rep_pct = (repeated_trigrams / max(1, len(trigrams))) * 100.0
    else:
        ngram_rep_pct = 0.0

    low_text = text.lower()
    marker_hits = sum(low_text.count(phrase) for phrase in _AI_TRANSITION_PHRASES)
    marker_density = (marker_hits / max(total_words, 20)) * 100.0

    # Contractions & informal punctuation are more common in natural human writing
    contractions = len(re.findall(r"\b\w+'(?:t|re|ve|ll|d|m|s)\b", low_text))
    contraction_pct = (contractions / total_words) * 100.0
    expressive_punct = text.count("!") + text.count("—") + text.count("...") + text.count("?")

    score = 45.0
    if mattr < 0.52:
        score += (0.52 - mattr) * 95.0
    elif mattr > 0.68:
        score -= (mattr - 0.68) * 55.0

    if ngram_rep_pct > 3.5:
        score += min(24.0, (ngram_rep_pct - 3.5) * 2.5)

    score += min(28.0, marker_hits * 7.5 + marker_density * 2.0)

    if contraction_pct >= 1.5:
        score -= min(14.0, contraction_pct * 3.0)
    if expressive_punct >= 2:
        score -= min(10.0, expressive_punct * 2.0)

    score = max(8.0, min(94.0, score))
    return round(score, 1), {
        "lexical_diversity": round(mattr, 3),
        "hapax_ratio": round(hapax_ratio, 3),
        "ngram_repetition_pct": round(ngram_rep_pct, 2),
        "ai_marker_count": marker_hits,
        "contraction_rate_pct": round(contraction_pct, 2),
    }


def _score_single_sentence_local(sentence: str, doc_mean_len: float) -> float:
    """Heuristic per-sentence AI score when HF sentence scoring is unavailable or blended."""
    words = _tokenize_words(sentence)
    wc = len(words)
    if wc == 0:
        return 50.0

    low = sentence.lower()
    marker_hits = sum(1 for p in _AI_TRANSITION_PHRASES if p in low)
    ttr = len(set(words)) / wc
    has_contraction = bool(re.search(r"\b\w+'(?:t|re|ve|ll|d|m|s)\b", low))
    has_expressive = any(ch in sentence for ch in ("!", "?", "...", "—", ";"))

    score = 44.0
    if 14 <= wc <= 28 and abs(wc - doc_mean_len) <= 4:
        score += 10.0
    elif wc <= 6 or wc >= 36:
        score -= 9.0

    if marker_hits:
        score += min(32.0, marker_hits * 18.0)
    if ttr < 0.72 and wc >= 10:
        score += (0.72 - ttr) * 35.0
    if has_contraction:
        score -= 12.0
    if has_expressive:
        score -= 7.0

    return round(max(12.0, min(92.0, score)), 1)


def _sentence_highlight_color(score: float) -> str:
    if score >= 60.0:
        return "red"
    if score >= 40.0:
        return "yellow"
    return "green"


_TEXT_FORENSICS_SYSTEM = (
    "You are an AI-text detection analyst. Assess whether the given text was written by a human "
    "or generated by an AI language model (ChatGPT, Claude, Gemini, etc.).\n"
    "Calibration rules:\n"
    "- Natural human writing, personal stories, casual messages, Urdu/Roman Urdu/Hindi/Arabic, imperfect "
    "grammar, informal tone, or concrete personal details MUST score low: ai_probability 5-32.\n"
    "- Generic, overly polished LLM prose (symmetrical lists, stock transitions like 'Moreover/Furthermore', "
    "high-level filler without lived specifics): ai_probability 68-95.\n"
    "- Ambiguous or lightly edited text: ai_probability 40-60.\n"
    "Return ONLY JSON: {\"ai_probability\": int 0-100, \"reasons\": [2-3 concise strings], "
    "\"sentence_scores\": [list of ints 0-100 matching each numbered sentence]}."
)


async def _score_gemini_text(text: str, sentences: List[str]) -> Optional[Dict[str, Any]]:
    """Run Gemini authorship assessment when local HF models are disabled/unavailable."""
    if not gemini_configured():
        return None
    capped_sents = sentences[:25]
    numbered = "\n".join(f"[{i}] {s[:300]}" for i, s in enumerate(capped_sents))
    prompt = (
        f"FULL TEXT:\n{text[:3500]}\n\n"
        f"NUMBERED SENTENCES ({len(capped_sents)}):\n{numbered}"
    )
    try:
        raw = await gemini_generate(prompt, system=_TEXT_FORENSICS_SYSTEM, json_mode=True, temperature=0.1)
    except GeminiError as exc:
        logger.warning("Gemini text authorship signal unavailable: %s", exc)
        return None

    data = parse_json_loose(raw)
    if not isinstance(data, dict):
        return None
    try:
        prob = max(0.0, min(100.0, float(data.get("ai_probability", 50.0))))
    except (TypeError, ValueError):
        return None

    raw_s = data.get("sentence_scores") or []
    sent_scores: List[float] = []
    for i in range(len(capped_sents)):
        try:
            val = float(raw_s[i]) if i < len(raw_s) else prob
            sent_scores.append(max(5.0, min(95.0, val)))
        except (TypeError, ValueError):
            sent_scores.append(prob)

    reasons = [str(r).strip() for r in (data.get("reasons") or []) if str(r).strip()][:3]
    return {
        "ai_probability": round(prob, 1),
        "sentence_scores": sent_scores,
        "reasons": reasons,
    }


async def analyze_text(
    text: str,
    source_language: str = "auto",
    explain_language: str = "en",
) -> Dict[str, Any]:
    """Run full multi-signal AI detection and per-sentence analysis on input text."""
    cleaned = normalize_whitespace(text)
    if len(cleaned) < 10:
        raise ValueError("Please provide at least 10 characters of text for analysis.")

    lang_info = (
        detect_language(cleaned)
        if source_language in ("auto", "", None)
        else {
            "code": source_language.lower(),
            "name": source_language.upper(),
            "rtl": source_language.lower() in {"ur", "ar", "fa", "he"},
            "confidence": 1.0,
        }
    )

    orig_sentences = split_sentences(cleaned)
    orig_words = _tokenize_words(cleaned)
    word_count = len(orig_words)

    # Translate non-English text only when English HF models may actually run
    settings = get_settings()
    analysis_text = cleaned
    translated_for_models = False
    if lang_info["code"] != "en" and (settings.ALLOW_MODEL_DOWNLOAD or not gemini_configured()):
        translated = await translate_text(cleaned[:4000], target_lang="en", source_lang=lang_info["code"])
        if translated and translated.strip() and translated.strip() != cleaned[:4000].strip():
            analysis_text = normalize_whitespace(translated)
            translated_for_models = True

    analysis_sentences = split_sentences(analysis_text) if translated_for_models else orig_sentences

    # Run signals in worker thread so PyTorch inference doesn't block event loop
    def _run_ml_and_heuristics() -> Tuple[Optional[float], Optional[List[float]], Optional[float], Optional[float]]:
        chunks = [analysis_text[i : i + 1500] for i in range(0, min(len(analysis_text), 4500), 1500)]
        chunk_scores = _score_hf_classifier(chunks)
        doc_hf = float(np.mean(chunk_scores)) if chunk_scores else None

        sent_hf: Optional[List[float]] = None
        if chunk_scores is not None and analysis_sentences:
            capped = analysis_sentences[:36]
            sent_hf = _score_hf_classifier(capped)

        ppl_val, ppl_ai_score = _compute_perplexity(analysis_text[:3500])
        return doc_hf, sent_hf, ppl_val, ppl_ai_score

    doc_hf_score, sent_hf_scores, ppl_val, ppl_ai_score = await asyncio.to_thread(_run_ml_and_heuristics)

    # Native-script burstiness & stylometry always run on original text
    burst_score, burst_meta = _compute_burstiness(orig_sentences)
    style_score, style_meta = _compute_stylometry(cleaned, orig_words)

    gemini_text_res: Optional[Dict[str, Any]] = None
    if doc_hf_score is None and ppl_ai_score is None:
        gemini_text_res = await _score_gemini_text(cleaned, orig_sentences)

    if doc_hf_score is not None:
        primary_signal = SignalScore(
            name="Transformer AI Classifier (RoBERTa)",
            score=doc_hf_score,
            weight=0.45,
            detail="Sequence classification probability across text chunks",
            raw_value=round(doc_hf_score, 1),
        )
    elif gemini_text_res is not None:
        primary_signal = SignalScore(
            name="AI-Text Classifier (Gemini)",
            score=gemini_text_res["ai_probability"],
            weight=0.55,
            detail="LLM linguistic & stylistic authorship assessment",
            raw_value=gemini_text_res["ai_probability"],
        )
    else:
        primary_signal = SignalScore(
            name="Transformer AI Classifier (RoBERTa)",
            score=None,
            weight=0.45,
            detail="Model unavailable",
            raw_value=None,
        )

    signals = [
        primary_signal,
        SignalScore(
            name="Language Model Perplexity (GPT-2)",
            score=ppl_ai_score,
            weight=0.25,
            detail=f"Perplexity={ppl_val}" if ppl_val is not None else "Model unavailable",
            raw_value=ppl_val,
        ),
        SignalScore(
            name="Sentence Burstiness",
            score=burst_score if len(orig_sentences) >= 2 else None,
            weight=0.15,
            detail=f"Length CV={burst_meta.get('burstiness_cv')}",
            raw_value=burst_meta.get("burstiness_cv"),
        ),
        SignalScore(
            name="Lexical Diversity & Stylometry",
            score=style_score,
            weight=0.15,
            detail=f"MATTR={style_meta['lexical_diversity']}, Rep={style_meta['ngram_repetition_pct']}%",
            raw_value=style_meta,
        ),
    ]

    # Sample quality penalizes tiny samples (<30 words) honestly
    if gemini_text_res is not None:
        sample_quality = min(1.0, max(0.55, word_count / 50.0))
    else:
        sample_quality = min(1.0, max(0.35, word_count / 80.0))
    fused = fuse_signals(
        signals,
        sample_quality=sample_quality,
        verdict_labels={
            "ai": "Likely AI-Generated",
            "uncertain": "Uncertain / Mixed Signals",
            "real": "Likely Human-Written",
        },
    )

    # Per-sentence scores with red/yellow/green highlight classification
    doc_mean_len = burst_meta.get("avg_sentence_len") or 16.0
    gemini_sents = gemini_text_res["sentence_scores"] if gemini_text_res else []
    sentence_results: List[Dict[str, Any]] = []
    for idx, orig_sent in enumerate(orig_sentences[:80]):
        ref_sent = (
            analysis_sentences[idx]
            if translated_for_models and idx < len(analysis_sentences)
            else orig_sent
        )
        local_s = _score_single_sentence_local(ref_sent, doc_mean_len)
        hf_s = sent_hf_scores[idx] if sent_hf_scores and idx < len(sent_hf_scores) else None
        gem_s = gemini_sents[idx] if idx < len(gemini_sents) else None
        if hf_s is not None:
            blended = 0.65 * hf_s + 0.35 * local_s
        elif gem_s is not None:
            blended = 0.75 * gem_s + 0.25 * local_s
        else:
            blended = 0.65 * local_s + 0.35 * fused["ai_probability"]
        sent_prob = clamp_prob(blended)
        sentence_results.append(
            {
                "index": idx,
                "text": orig_sent,
                "ai_probability": sent_prob,
                "real_probability": round(100.0 - sent_prob, 1),
                "highlight": _sentence_highlight_color(sent_prob),
            }
        )

    metrics_summary = {
        "word_count": word_count,
        "sentence_count": len(orig_sentences),
        "char_count": len(cleaned),
        "hf_classifier_score": doc_hf_score,
        "gemini_classifier_score": gemini_text_res["ai_probability"] if gemini_text_res else None,
        "perplexity": ppl_val,
        **burst_meta,
        **style_meta,
    }
    reasons = build_text_reasons(metrics_summary, fused["ai_probability"])
    if gemini_text_res and gemini_text_res["reasons"]:
        reasons = (gemini_text_res["reasons"] + reasons)[:5]
    disclaimer = PROBABILITY_DISCLAIMER

    target_explain = (explain_language or "en").lower().split("-")[0]
    if target_explain != "en":
        reasons = await translate_list(reasons, target_explain)
        disclaimer = await translate_text(disclaimer, target_lang=target_explain, source_lang="en")

    return {
        "modality": "text",
        "ai_probability": fused["ai_probability"],
        "real_probability": fused["real_probability"],
        "uncertain_band": fused["uncertain_band"],
        "confidence": fused["confidence"],
        "verdict": fused["verdict"],
        "language": lang_info,
        "translated_for_analysis": translated_for_models,
        "signal_breakdown": fused["signal_breakdown"],
        "metrics": metrics_summary,
        "reasons": reasons,
        "sentences": sentence_results,
        "disclaimer": disclaimer,
    }
