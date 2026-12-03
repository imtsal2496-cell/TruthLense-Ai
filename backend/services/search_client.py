"""Live web search (Tavily / Serper / Google CSE) + Google Fact Check Tools + Wikipedia fallback."""

import asyncio
import json
import time
from typing import Any, Dict, List, Optional
from urllib.parse import quote, urlparse

import httpx

from config import get_settings
from utils.logger import get_logger

logger = get_logger("truthlens.search")

_cache: Dict[str, tuple] = {}
_trusted: Optional[Dict[str, Any]] = None


class SearchError(Exception):
    """Raised when a search provider fails or is rate limited."""


def cache_get(key: str) -> Any:
    item = _cache.get(key)
    if item and time.time() - item[0] < get_settings().CACHE_TTL_SECONDS:
        return item[1]
    _cache.pop(key, None)
    return None


def cache_set(key: str, value: Any) -> None:
    if len(_cache) > 500:
        _cache.pop(next(iter(_cache)))
    _cache[key] = (time.time(), value)


def load_trusted_sources(force: bool = False) -> Dict[str, Any]:
    """Load the editable trusted-sources file (re-read when forced)."""
    global _trusted
    if _trusted is None or force:
        try:
            _trusted = json.loads(get_settings().TRUSTED_SOURCES_PATH.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read trusted_sources.json: %s", type(exc).__name__)
            _trusted = {"categories": {}}
    return _trusted


def hostname(url: str) -> str:
    host = (urlparse(url).hostname or "").lower()
    return host[4:] if host.startswith("www.") else host


def trust_info(url: str) -> Dict[str, Any]:
    """Return {'trusted': bool, 'tier': int|None, 'category': str|None} for a URL."""
    host, path = hostname(url), (urlparse(url).path or "").lower()
    best: Dict[str, Any] = {"trusted": False, "tier": None, "category": None}
    for cat, spec in load_trusted_sources().get("categories", {}).items():
        for entry in spec.get("domains", []):
            dom, _, sub = entry.partition("/")
            if host == dom or host.endswith("." + dom):
                if sub and not path.startswith("/" + sub):
                    continue
                tier = int(spec.get("tier", 2))
                if best["tier"] is None or tier < best["tier"]:
                    best = {"trusted": True, "tier": tier, "category": cat}
    return best


def _enrich(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen, out = set(), []
    for r in results:
        url = r.get("url", "")
        if not url.startswith(("http://", "https://")) or url in seen:
            continue
        seen.add(url)
        item = dict(r)
        item["domain"] = hostname(url)
        ti = trust_info(url)
        # Preserve explicit factcheck trust even if publisher domain isn't listed in trusted_sources.json
        if item.get("source") == "factcheck":
            item["trusted"] = True
            item["tier"] = 1
            item["category"] = ti.get("category") or "fact_check_orgs"
        else:
            item.update(ti)
        out.append(item)
    return sorted(out, key=lambda r: (r["tier"] if r["trusted"] else 9))


async def _tavily(client: httpx.AsyncClient, query: str, key: str) -> List[Dict[str, Any]]:
    resp = await client.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {key}"},
        json={"query": query[:380], "max_results": 10, "search_depth": "basic"},
    )
    if resp.status_code == 429:
        raise SearchError("Search rate limit reached.")
    resp.raise_for_status()
    return [
        {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": (r.get("content") or "")[:500], "source": "web"}
        for r in resp.json().get("results", [])
    ]


async def _serper(client: httpx.AsyncClient, query: str, key: str) -> List[Dict[str, Any]]:
    resp = await client.post(
        "https://google.serper.dev/search",
        headers={"X-API-KEY": key},
        json={"q": query[:380], "num": 10},
    )
    if resp.status_code == 429:
        raise SearchError("Search rate limit reached.")
    resp.raise_for_status()
    return [
        {"title": r.get("title", ""), "url": r.get("link", ""), "snippet": r.get("snippet", ""), "source": "web"}
        for r in resp.json().get("organic", [])
    ]


async def _google_cse(client: httpx.AsyncClient, query: str, key: str, cx: str) -> List[Dict[str, Any]]:
    if not cx.strip():
        return []
    resp = await client.get(
        "https://www.googleapis.com/customsearch/v1",
        params={"key": key, "cx": cx, "q": query[:300], "num": 10},
    )
    if resp.status_code == 429:
        raise SearchError("Search rate limit reached.")
    resp.raise_for_status()
    return [
        {"title": r.get("title", ""), "url": r.get("link", ""), "snippet": r.get("snippet", ""), "source": "web"}
        for r in resp.json().get("items", [])
    ]


async def wikipedia_search(query: str) -> List[Dict[str, Any]]:
    """Free Wikipedia search fallback for factual background and verification."""
    cleaned = (query or "").strip()[:240]
    if not cleaned:
        return []
    cache_key = f"wiki:{cleaned.lower()}"
    if (hit := cache_get(cache_key)) is not None:
        return hit
    try:
        async with httpx.AsyncClient(
            timeout=10.0,
            headers={"User-Agent": "TruthLens/1.0 (+https://github.com/truthlens)"},
        ) as client:
            resp = await client.get(
                "https://en.wikipedia.org/w/api.php",
                params={
                    "action": "query",
                    "list": "search",
                    "srsearch": cleaned,
                    "format": "json",
                    "srlimit": 4,
                    "utf8": 1,
                },
            )
        if resp.status_code != 200:
            return []
        hits = resp.json().get("query", {}).get("search", [])
        raw = []
        for h in hits:
            title = str(h.get("title", "")).strip()
            snippet = str(h.get("snippet", "")).replace('<span class="searchmatch">', "").replace("</span>", "")
            if title:
                raw.append({
                    "title": f"{title} - Wikipedia",
                    "url": f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
                    "snippet": snippet[:450],
                    "source": "wikipedia",
                })
        results = _enrich(raw)
        cache_set(cache_key, results)
        return results
    except Exception:
        return []


async def web_search(query: str) -> List[Dict[str, Any]]:
    """Search the live web with the configured provider. Returns [] if not configured."""
    s = get_settings()
    if not s.SEARCH_API_KEY.strip():
        return []
    provider = s.SEARCH_PROVIDER.strip().lower()
    cache_key = f"search:{provider}:{query[:240]}"
    if (hit := cache_get(cache_key)) is not None:
        return hit
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            if provider == "serper":
                raw = await _serper(client, query, s.SEARCH_API_KEY)
            elif provider == "google_cse":
                raw = await _google_cse(client, query, s.SEARCH_API_KEY, s.GOOGLE_CSE_ID)
            else:
                raw = await _tavily(client, query, s.SEARCH_API_KEY)
    except SearchError:
        raise
    except httpx.HTTPError as exc:
        raise SearchError(f"Search provider error: {type(exc).__name__}") from exc
    results = _enrich(raw)
    cache_set(cache_key, results)
    return results


async def factcheck_search(query: str, language: str = "en") -> List[Dict[str, Any]]:
    """Query Google Fact Check Tools API for published fact-checks."""
    s = get_settings()
    if not s.FACTCHECK_API_KEY.strip():
        return []
    cache_key = f"fc:{language}:{query[:240]}"
    if (hit := cache_get(cache_key)) is not None:
        return hit
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.get(
                "https://factchecktools.googleapis.com/v1alpha1/claims:search",
                params={"query": query[:300], "languageCode": language, "pageSize": 5, "key": s.FACTCHECK_API_KEY},
            )
        if resp.status_code == 429:
            raise SearchError("Fact Check API rate limit reached.")
        if resp.status_code != 200:
            return []
        out = []
        for claim in resp.json().get("claims", []):
            for rev in claim.get("claimReview", []):
                out.append({
                    "title": rev.get("title") or claim.get("text", "")[:120],
                    "url": rev.get("url", ""),
                    "snippet": f"{rev.get('publisher', {}).get('name', 'Publisher')} rated: "
                               f"{rev.get('textualRating', 'n/a')} — claim: {claim.get('text', '')[:200]}",
                    "source": "factcheck",
                    "rating": rev.get("textualRating"),
                })
        results = _enrich(out)
        cache_set(cache_key, results)
        return results
    except SearchError:
        raise
    except httpx.HTTPError:
        return []


async def gather_evidence(claim: str, language: str = "en") -> Dict[str, Any]:
    """Run web + fact-check searches in parallel, with optional Wikipedia fallback."""
    errors: List[str] = []
    settings = get_settings()

    async def safe(coro):
        try:
            return await coro
        except SearchError as exc:
            errors.append(str(exc))
            return []

    web, fc = await asyncio.gather(safe(web_search(claim)), safe(factcheck_search(claim, language)))
    merged = _enrich(fc + web)

    trusted_count = sum(1 for item in merged if item.get("trusted"))
    if trusted_count < 2 and settings.ENABLE_FREE_WIKI_FALLBACK:
        wiki = await safe(wikipedia_search(claim))
        if wiki:
            merged = _enrich(merged + wiki)

    return {
        "evidence": merged[:8],
        "errors": errors,
        "search_configured": bool(settings.SEARCH_API_KEY.strip()),
        "factcheck_configured": bool(settings.FACTCHECK_API_KEY.strip()),
    }
