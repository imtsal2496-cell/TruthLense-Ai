"""Live fact-checking pipeline: claims -> evidence -> Gemini/fallback verdict -> overall risk."""

import asyncio
import hashlib
import ipaddress
import re
import socket
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import httpx
import tldextract

from services.claim_extractor import extract_claims
from services.gemini_client import GeminiError, gemini_configured, gemini_generate, parse_json_loose
from services.search_client import cache_get, cache_set, gather_evidence, hostname, trust_info
from services.text_detector import analyze_text
from utils.explain import PROBABILITY_DISCLAIMER
from utils.language import detect_language
from utils.logger import get_logger

logger = get_logger("truthlens.factcheck")

VERDICTS = ("TRUE", "MOSTLY TRUE", "MISLEADING", "FALSE", "UNVERIFIED")
VERDICT_RISK = {"TRUE": 0.0, "MOSTLY TRUE": 20.0, "MISLEADING": 70.0, "FALSE": 100.0}
MAX_FETCH_BYTES = 2_000_000

_CLICKBAIT = re.compile(
    r"(?i)\b(you won'?t believe|shocking|mind-?blowing|this one trick|what happens next|gone wrong|"
    r"doctors hate|secret they|exposed|breaking!+|must see|share before|they don'?t want you)\b"
)
_EMOTIONAL = re.compile(
    r"(?i)\b(outrage|horrific|terrifying|disgusting|evil|traitor|catastrophic|devastating|"
    r"unbelievable|scandal|destroyed|slammed|furious|panic|hoax|lies|corrupt)\b"
)
_DOMAIN_ONLY = re.compile(r"^[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?:[/:?#].*)?$")


# ---------- safe URL fetching (SSRF protection) ----------
def _is_public_host(host: str) -> bool:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror:
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
            return False
    return bool(infos)


async def fetch_url(url: str) -> str:
    """Fetch a public http(s) page, validating every redirect hop against private ranges."""
    current = (url or "").strip()
    if current and "://" not in current and _DOMAIN_ONLY.match(current):
        current = "https://" + current

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
    }
    try:
        async with httpx.AsyncClient(timeout=12.0, follow_redirects=False, headers=headers) as client:
            for _ in range(4):
                parsed = urlparse(current)
                if parsed.scheme not in ("http", "https") or not parsed.hostname:
                    raise ValueError("Only http(s) URLs are supported.")
                ok = await asyncio.to_thread(_is_public_host, parsed.hostname)
                if not ok:
                    raise ValueError("URL points to a private or unresolvable address and was blocked.")
                resp = await client.get(current)
                if resp.is_redirect and resp.headers.get("location"):
                    current = urljoin(current, resp.headers["location"])
                    continue
                if resp.status_code >= 400:
                    raise ValueError(f"The page returned HTTP {resp.status_code} (blocked or unavailable).")
                return resp.text[:MAX_FETCH_BYTES]
    except ValueError:
        raise
    except httpx.HTTPError as exc:
        raise ValueError(f"Could not fetch URL ({type(exc).__name__}).") from exc
    raise ValueError("Too many redirects.")


def extract_article(html: str, url: str) -> Dict[str, Any]:
    """Extract title, author, date and body text with trafilatura."""
    import trafilatura

    meta = trafilatura.extract_metadata(html, default_url=url)
    body = trafilatura.extract(html, url=url, include_comments=False, favor_precision=True) or ""
    return {
        "title": getattr(meta, "title", None) or "",
        "author": getattr(meta, "author", None) or "",
        "date": getattr(meta, "date", None) or "",
        "text": body,
    }


async def domain_age_days(host: str) -> Optional[int]:
    """Domain age via public RDAP using registrable apex domain; None if unavailable."""
    ext = tldextract.extract(host)
    apex = ext.top_domain_under_public_suffix or host
    key = f"rdap:{apex}"
    if (hit := cache_get(key)) is not None:
        return hit if hit >= 0 else None
    try:
        async with httpx.AsyncClient(timeout=8.0, follow_redirects=True) as client:
            resp = await client.get(f"https://rdap.org/domain/{apex}")
        if resp.status_code == 200:
            for ev in resp.json().get("events", []):
                if ev.get("eventAction") == "registration":
                    created = datetime.fromisoformat(ev["eventDate"].replace("Z", "+00:00"))
                    days = (datetime.now(timezone.utc) - created).days
                    cache_set(key, days)
                    return days
    except Exception:
        pass
    cache_set(key, -1)
    return None


def language_indicators(text: str) -> Dict[str, Any]:
    words = max(1, len(text.split()))
    clickbait = len(_CLICKBAIT.findall(text))
    emotional = len(_EMOTIONAL.findall(text))
    caps = len(re.findall(r"\b[A-Z]{4,}\b", text))
    excl = text.count("!")
    score = min(100.0, clickbait * 22 + emotional * 600 / words + caps * 400 / words + excl * 300 / words)
    return {
        "clickbait_hits": clickbait,
        "emotional_hits": emotional,
        "all_caps_words": caps,
        "exclamations": excl,
        "sensational_score": round(score, 1),
    }


# ---------- per-claim verdict ----------
_VERDICT_SYSTEM = (
    "You are a rigorous fact-checker. Compare the CLAIM only against the numbered EVIDENCE provided. "
    "Never use outside knowledge to decide. If the evidence does not clearly support or refute the claim, "
    "answer UNVERIFIED. Return ONLY JSON: {\"verdict\": one of TRUE|MOSTLY TRUE|MISLEADING|FALSE|UNVERIFIED, "
    "\"confidence\": integer 0-100, \"explanation\": string (max 3 sentences), \"evidence_used\": [ints]}. "
    "Write the explanation in the requested language."
)


def _unverified(claim: str, reason: str, evidence: List[Dict[str, Any]], degraded: bool = False) -> Dict[str, Any]:
    return {
        "claim": claim,
        "verdict": "UNVERIFIED",
        "confidence": 0,
        "explanation": reason,
        "evidence": evidence[:5],
        "degraded": degraded,
    }


def _fallback_from_factcheck_rating(claim: str, evidence: List[Dict[str, Any]], note: str) -> Optional[Dict[str, Any]]:
    """Use an explicit published rating from Google Fact Check Tools if Gemini is unavailable."""
    for item in evidence:
        rating = (item.get("rating") or "").strip().lower()
        if not rating:
            continue
        if any(tok in rating for tok in ("pants on fire", "false", "fake", "fabricated", "incorrect")):
            verdict, conf = "FALSE", 80
        elif any(tok in rating for tok in ("misleading", "partly false", "altered", "out of context", "mostly false")):
            verdict, conf = "MISLEADING", 72
        elif any(tok in rating for tok in ("mostly true",)):
            verdict, conf = "MOSTLY TRUE", 72
        elif any(tok in rating for tok in ("true", "correct", "accurate")):
            verdict, conf = "TRUE", 80
        else:
            continue
        return {
            "claim": claim,
            "verdict": verdict,
            "confidence": conf,
            "explanation": f"Published fact-check rating '{item['rating']}'.{note}",
            "evidence": [item],
            "degraded": True,
        }
    return None


async def _english_search_query(claim: str) -> str:
    """Normalize misspelled or non-English/Roman-Urdu claims into a short English search query."""
    try:
        q = await gemini_generate(
            f"Convert this claim/question into a concise English web search query (max 10 words, "
            f"fix spelling of names, return ONLY the search query):\n{claim[:400]}",
            temperature=0.0,
            timeout=10.0,
        )
        return q.strip().strip('"').strip("'")[:120]
    except GeminiError:
        return ""


def _parse_used_indices(raw_used: Any, total: int) -> List[int]:
    """Parse 1-based evidence indices safely from ints or digit strings (excluding bools)."""
    out: List[int] = []
    if not isinstance(raw_used, list):
        return out
    for item in raw_used:
        if isinstance(item, bool):
            continue
        idx: Optional[int] = None
        if isinstance(item, int):
            idx = item
        elif isinstance(item, str) and item.strip().isdigit():
            idx = int(item.strip())
        if idx is not None and 1 <= idx <= total and (idx - 1) not in out:
            out.append(idx - 1)
    return out


async def check_claim(claim: str, lang_code: str, explain_language: str) -> Dict[str, Any]:
    """Return a verdict for a single claim. Never guesses without reliable evidence."""
    search_lang = lang_code if len(lang_code) == 2 else "en"
    found = await gather_evidence(claim, search_lang)
    evidence = found["evidence"]
    note = ""
    had_search_error = bool(found["errors"])
    if had_search_error:
        note = " Some search providers were rate limited or failed."

    need_english_boost = (
        lang_code != "en"
        or not evidence
        or not any(e.get("trusted") for e in evidence)
    )
    if (found["search_configured"] or found["factcheck_configured"] or evidence) and need_english_boost and gemini_configured():
        en_query = await _english_search_query(claim)
        if en_query and en_query.lower() != claim.strip().lower():
            sup = await gather_evidence(en_query, "en")
            seen = {e.get("url") for e in evidence}
            merged = list(evidence)
            for item in sup.get("evidence", []):
                if item.get("url") not in seen:
                    seen.add(item.get("url"))
                    merged.append(item)
            evidence = sorted(merged, key=lambda r: (r["tier"] if r.get("trusted") else 9))[:8]
            if sup.get("errors"):
                had_search_error = True
                note = " Some search providers were rate limited or failed."

    if not found["search_configured"] and not found["factcheck_configured"] and not evidence:
        return _unverified(
            claim,
            "No search provider is configured (set SEARCH_API_KEY / FACTCHECK_API_KEY), "
            "so no live evidence could be retrieved.",
            [],
            degraded=had_search_error,
        )
    if not evidence:
        return _unverified(claim, "No reliable evidence was found for this claim." + note, [], degraded=had_search_error)

    if not gemini_configured():
        fc_fb = _fallback_from_factcheck_rating(claim, evidence, " (GEMINI_API_KEY not configured.)")
        if fc_fb:
            return fc_fb
        return _unverified(
            claim,
            "Evidence was retrieved but GEMINI_API_KEY is not configured, so it was not "
            "compared automatically. Review the sources below." + note,
            evidence,
            degraded=had_search_error,
        )

    numbered = "\n".join(
        f"[{i + 1}] ({'TRUSTED tier ' + str(e['tier']) if e['trusted'] else 'untrusted'}, {e['domain']}) "
        f"{e['title']} — {e['snippet']}" for i, e in enumerate(evidence)
    )
    prompt = f"CLAIM: {claim}\n\nEVIDENCE:\n{numbered}\n\nExplanation language: {explain_language}"
    try:
        raw = await gemini_generate(prompt, system=_VERDICT_SYSTEM, json_mode=True, temperature=0.0)
    except GeminiError as exc:
        fc_fb = _fallback_from_factcheck_rating(claim, evidence, f" (Gemini fallback: {exc})")
        if fc_fb:
            return fc_fb
        return _unverified(claim, f"Verdict step unavailable: {exc}", evidence, degraded=True)

    data = parse_json_loose(raw)
    if not isinstance(data, dict):
        return _unverified(claim, "The verdict model returned an unreadable response.", evidence, degraded=True)
    verdict = str(data.get("verdict", "")).upper().strip()
    if verdict not in VERDICTS:
        verdict = "UNVERIFIED"
    used = _parse_used_indices(data.get("evidence_used"), len(evidence))
    try:
        confidence = max(0, min(100, int(data.get("confidence", 0))))
    except (TypeError, ValueError):
        confidence = 0

    if verdict != "UNVERIFIED" and not used:
        verdict, confidence = "UNVERIFIED", 0
        data["explanation"] = "The model did not cite any evidence, so the claim is left unverified."
    elif verdict != "UNVERIFIED":
        if not any(evidence[i]["trusted"] for i in used):
            confidence = min(confidence, 55)
        confidence = min(confidence, 95)
    cited = [evidence[i] for i in used] or evidence[:5]
    return {
        "claim": claim,
        "verdict": verdict,
        "confidence": confidence,
        "explanation": str(data.get("explanation", ""))[:600],
        "evidence": cited[:6],
        "degraded": had_search_error,
    }


# ---------- overall ----------
def overall_assessment(claims: List[Dict[str, Any]], credibility: Dict[str, Any]) -> Dict[str, Any]:
    decided = [c for c in claims if c["verdict"] in VERDICT_RISK]
    if decided:
        wsum = sum(max(c["confidence"], 10) for c in decided)
        claim_risk = sum(VERDICT_RISK[c["verdict"]] * max(c["confidence"], 10) for c in decided) / wsum
    else:
        claim_risk = 50.0
    if credibility.get("applies"):
        cred_risk = 0.0
        cred_risk += 0 if credibility.get("trusted_source") else 12
        cred_risk += 10 if credibility.get("author_present") is False else 0
        age = credibility.get("domain_age_days")
        cred_risk += 12 if (age is not None and age < 180) else 0
        cred_risk += credibility.get("sensational_score", 0) * 0.25
    else:
        cred_risk = credibility.get("sensational_score", 0) * 0.2
    unverified_share = 1 - len(decided) / max(1, len(claims))
    if decided:
        risk = 0.8 * claim_risk + 0.2 * min(100, cred_risk * 2)
        risk = risk * (1 - 0.3 * unverified_share) + 50 * 0.3 * unverified_share
    else:
        risk = 50.0 + min(25.0, cred_risk * 0.4)
    risk = round(max(2.0, min(98.0, risk)), 1)

    if not decided:
        verdict = "UNVERIFIED"
    elif claim_risk >= 80:
        verdict = "FALSE"
    elif claim_risk >= 50:
        verdict = "MISLEADING"
    elif claim_risk >= 15:
        verdict = "MOSTLY TRUE"
    else:
        verdict = "TRUE"
    if decided and unverified_share >= 0.5 and verdict in ("TRUE", "MOSTLY TRUE"):
        verdict = "UNVERIFIED"
    return {"overall_verdict": verdict, "misinformation_risk_pct": risk}


def how_to_verify(claims: List[Dict[str, Any]], url: Optional[str]) -> List[str]:
    steps = [
        "Search the exact claim plus the words 'fact check' and read results from several independent outlets.",
        "Look for the original source (official statement, dataset, court record or video) instead of re-shares.",
        "Check the publication date and whether an old story is being presented as new.",
        "Run a reverse image search (Google Lens / TinEye) on any photos used with the story.",
        "Confirm with at least two trusted sources (e.g. Reuters, AP, BBC, Dawn, WHO, official government pages).",
    ]
    if url:
        steps.insert(1, "Check who owns the website, its 'About' page, and whether the author is a real, named person.")
    if any(c["verdict"] == "UNVERIFIED" for c in claims):
        steps.append("For UNVERIFIED claims, treat them as unconfirmed until a reliable source reports them.")
    return steps


async def run_factcheck(text: Optional[str], url: Optional[str], explain_language: str = "en") -> Dict[str, Any]:
    """Full pipeline for a claim, article text or URL."""
    if not (text and text.strip()) and not url:
        raise ValueError("Provide a claim, article text, or URL.")
    cache_key = "fcrun:" + hashlib.sha256(f"{url}|{text}|{explain_language}".encode()).hexdigest()
    if (hit := cache_get(cache_key)) is not None:
        return {**hit, "cached": True}

    article: Dict[str, Any] = {"title": "", "author": "", "date": "", "text": (text or "").strip()}
    if url:
        html = await fetch_url(url.strip())
        article = await asyncio.to_thread(extract_article, html, url.strip())
        if len(article["text"].split()) < 30:
            raise ValueError("Could not extract readable article text from that URL.")
    body = article["text"]
    lang = detect_language(body)
    extracted = await extract_claims(body)
    claims_in = extracted["claims"]

    sem = asyncio.Semaphore(2)

    async def _bounded_check(c: str) -> Dict[str, Any]:
        async with sem:
            return await check_claim(c, lang["code"], explain_language)

    raw_results = await asyncio.gather(*[_bounded_check(c) for c in claims_in])
    any_degraded = any(r.get("degraded") for r in raw_results)
    results = [{k: v for k, v in r.items() if k != "degraded"} for r in raw_results]

    credibility: Dict[str, Any] = {"applies": bool(url)}
    lang_ind = language_indicators(f"{article['title']} {body}")
    credibility.update(lang_ind)
    if url:
        host = hostname(url)
        ti = trust_info(url)
        credibility.update({
            "domain": host,
            "trusted_source": ti["trusted"],
            "trusted_category": ti["category"],
            "author_present": bool(article["author"]),
            "author": article["author"] or None,
            "published": article["date"] or None,
            "domain_age_days": await domain_age_days(host),
        })

    ai_text = None
    if len(body.split()) >= 60:
        try:
            ai = await analyze_text(body[:6000], explain_language="en")
            ai_text = {"ai_probability": ai["ai_probability"], "verdict": ai["verdict"], "confidence": ai["confidence"]}
        except Exception as exc:
            logger.warning("AI text check skipped: %s", type(exc).__name__)

    overall = overall_assessment(results, credibility)
    sources: Dict[str, Dict[str, Any]] = {}
    for r in results:
        for e in r["evidence"]:
            sources[e["url"]] = {k: e.get(k) for k in ("title", "url", "domain", "trusted", "tier", "category", "source")}
    notes: List[str] = []
    if all(r["verdict"] == "UNVERIFIED" for r in results):
        notes.append("No claim could be verified with reliable evidence; the risk score reflects uncertainty, not a finding of falsehood.")
    if extracted["method"] != "gemini":
        notes.append("Claims were selected with a simple heuristic (Gemini claim extraction unavailable or not needed).")

    out = {
        "modality": "factcheck",
        **overall,
        "verdict": overall["overall_verdict"],
        "language": lang,
        "title": article["title"] or None,
        "claims": results,
        "credibility": credibility,
        "ai_written": ai_text,
        "sources_used": sorted(sources.values(), key=lambda s: (s["tier"] if s["trusted"] else 9)),
        "how_to_verify": how_to_verify(results, url),
        "notes": notes,
        "disclaimer": PROBABILITY_DISCLAIMER + " Fact-check verdicts depend on the evidence retrieved and may be incomplete.",
        "cached": False,
    }
    if not any_degraded:
        cache_set(cache_key, out)
    return out
