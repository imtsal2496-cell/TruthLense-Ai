"""TruthLens FastAPI application entrypoint with CORS, rate limiting, and routers."""

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Deque, Dict

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from config import check_startup_secrets, get_settings
from models.loader import model_registry
from routers import chat as chat_router
from routers import factcheck as factcheck_router
from routers import image as image_router
from routers import pdf as pdf_router
from routers import privacy as privacy_router
from routers import report as report_router
from routers import video as video_router
from routers import text as text_router
from utils.logger import get_logger

logger = get_logger("truthlens.main")
settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Run startup diagnostics (reports missing key names only)."""
    check_startup_secrets(get_settings())
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Multi-Modal AI Content Detector, Privacy Guard & Live Fact-Checker API",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Simple in-memory sliding-window rate limiter per client IP
_rate_buckets: Dict[str, Deque[float]] = defaultdict(deque)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next):
    """Apply per-IP rate limiting on /api/* endpoints except health and job polling."""
    path = request.url.path
    if path.startswith("/api/") and path not in ("/api/health",) and not path.startswith("/api/job/"):
        limit = max(5, settings.RATE_LIMIT_PER_MINUTE)
        forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
        client_ip = forwarded or (request.client.host if request.client else "unknown")
        now = time.monotonic()
        bucket = _rate_buckets[client_ip]
        while bucket and now - bucket[0] > 60.0:
            bucket.popleft()
        if len(bucket) >= limit:
            return JSONResponse(
                status_code=429,
                content={"detail": "Rate limit exceeded. Please retry in a few seconds."},
                headers={"Retry-After": "15"},
            )
        bucket.append(now)

    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


@app.get("/api/health")
async def health_check():
    """Return service health, safe config flags, and ML model readiness."""
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "config": settings.safe_status(),
        "models": model_registry.status_report(),
    }


app.include_router(text_router.router)
app.include_router(image_router.router)
app.include_router(pdf_router.router)
app.include_router(privacy_router.router)
app.include_router(factcheck_router.router)
app.include_router(chat_router.router)
app.include_router(video_router.router)
app.include_router(report_router.router)

# Serve local frontend automatically when running backend locally
_FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
if _FRONTEND_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_DIR), html=True), name="frontend")



