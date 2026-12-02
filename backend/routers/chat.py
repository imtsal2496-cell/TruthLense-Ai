"""AI Assistant chat endpoint (Gemini) with graceful local fallback when unavailable."""

import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter
from pydantic import BaseModel, Field

from services.gemini_client import GeminiError, gemini_configured, gemini_generate
from services.translator import translate_text
from utils.language import detect_language
from utils.logger import get_logger

router = APIRouter(prefix="/api", tags=["Assistant"])
logger = get_logger("truthlens.router.chat")

_SYSTEM = (
    "You are the TruthLens assistant. Explain analysis results (AI-content detection, privacy scans, "
    "fact-checks) in plain language. Reply in the same language the user writes in; if they write Roman "
    "Urdu/Hindi and ask for Urdu, answer in Urdu script. Use ONLY the provided RESULT JSON for facts about "
    "the result; if something is not in it, say so. Always remind users detection is probabilistic and not "
    "legal proof when discussing scores. Never claim 100% certainty. Be concise."
)

# Drop heavy fields before sending context to the model
_DROP = {"heatmap_png", "preview_jpeg", "scanned_text", "redacted_text", "sentences", "findings", "images"}


class ChatMessage(BaseModel):
    role: str
    content: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    context: Optional[Dict[str, Any]] = None
    history: List[ChatMessage] = Field(default_factory=list, max_length=12)
    language: str = "auto"


def _slim(ctx: Optional[Dict[str, Any]]) -> str:
    if not ctx:
        return "null"
    slim = {k: v for k, v in ctx.items() if k not in _DROP}
    return json.dumps(slim, ensure_ascii=False, default=str)[:6000]


def _local_summary(ctx: Optional[Dict[str, Any]]) -> str:
    if not ctx:
        return (
            "No analysis result is attached yet. Run a scan in AI Detector, Privacy Guard, or Fact Checker, "
            "then click 'Ask AI Assistant' to inspect the findings."
        )
    mod = ctx.get("modality", "content")
    parts = [f"Summary of the {mod} result:"]
    if "ai_probability" in ctx:
        parts.append(
            f"AI-generated likelihood {ctx['ai_probability']}% vs real {ctx.get('real_probability')}% "
            f"(confidence {ctx.get('confidence')}%). Verdict: {ctx.get('verdict')}."
        )
        parts.append("Scores between 40% and 60% fall in the uncertain band.")
    if "risk_level" in ctx:
        parts.append(f"Privacy risk is {ctx['risk_level']} with {ctx.get('total_findings')} finding(s).")
    if "misinformation_risk_pct" in ctx:
        parts.append(
            f"Overall verdict {ctx.get('overall_verdict')}, misinformation risk {ctx['misinformation_risk_pct']}%."
        )
    for r in (ctx.get("reasons") or [])[:3]:
        parts.append(f"- {r}")
    parts.append("Detection is probabilistic and not legal proof.")
    return "\n".join(parts)


async def _fallback_reply(req: ChatRequest, target: str, note: str, engine: str) -> Dict[str, Any]:
    reply = _local_summary(req.context)
    # Translate only to real script codes (never 'ur-Latn' which deep-translator cannot translate)
    translate_target = target
    if target == "ur-Latn":
        translate_target = "ur" if "urdu" in req.message.lower() else "en"
    if translate_target not in ("en", "ur-Latn"):
        reply = await translate_text(reply, target_lang=translate_target, source_lang="en")
    reply = f"{reply}\n\n({note})"
    return {"reply": reply, "language": translate_target, "engine": engine}


@router.post("/chat")
async def chat_endpoint(req: ChatRequest):
    """Answer questions about a result in the user's language, falling back gracefully on Gemini errors."""
    target = req.language if req.language != "auto" else detect_language(req.message)["code"]
    if not gemini_configured():
        return await _fallback_reply(
            req,
            target,
            "Gemini is not configured, so this is an automatic summary.",
            "local",
        )

    transcript = "\n".join(f"{m.role.upper()}: {m.content}" for m in req.history[-8:])
    prompt = f"RESULT JSON:\n{_slim(req.context)}\n\nCONVERSATION SO FAR:\n{transcript}\n\nUSER: {req.message}"
    try:
        reply = await gemini_generate(prompt, system=_SYSTEM, temperature=0.4)
    except GeminiError as exc:
        logger.warning("Chat fell back to local summary: %s", exc)
        return await _fallback_reply(
            req,
            target,
            f"Live AI unavailable ({exc}); showing automatic summary.",
            "local_fallback",
        )
    return {"reply": reply, "language": target, "engine": "gemini"}
