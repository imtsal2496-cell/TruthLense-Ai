"""Central configuration loaded strictly from environment variables via python-dotenv + Pydantic."""

from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from utils.logger import get_logger

BASE_DIR = Path(__file__).resolve().parent

# Populate os.environ from local backend/.env if present without overriding host env vars
load_dotenv(BASE_DIR / ".env", override=False)

_logger = get_logger("truthlens.config")


class Settings(BaseSettings):
    """Application settings loaded from environment variables without hard-coded secrets."""

    APP_NAME: str = "TruthLens – Multi-Modal AI Content Detector & Fact-Checker"
    APP_VERSION: str = "1.0.0"
    ENVIRONMENT: str = "production"
    HOST: str = "0.0.0.0"
    PORT: int = 8000

    # Hardware & ML Model Configuration
    USE_GPU: bool = False
    ALLOW_MODEL_DOWNLOAD: bool = False
    MODEL_CACHE_DIR: str = ""
    TEXT_CLASSIFIER_MODEL: str = "Hello-SimpleAI/chatgpt-detector-roberta"
    MULTILINGUAL_TEXT_MODEL: str = ""
    PERPLEXITY_MODEL: str = "distilgpt2"
    IMAGE_CLASSIFIER_MODEL: str = "umm-maybe/AI-image-detector"
    OCR_LANGUAGES: str = "en,ur"

    # External APIs (configured via environment variables / host secrets, never hard-coded)
    GEMINI_API_KEY: str = ""
    GEMINI_MODEL: str = "gemini-flash-lite-latest"
    SEARCH_PROVIDER: str = "tavily"  # tavily | serper | google_cse
    SEARCH_API_KEY: str = ""
    GOOGLE_CSE_ID: str = ""
    FACTCHECK_API_KEY: str = ""
    ENABLE_FREE_WIKI_FALLBACK: bool = True

    # Security, Limits & Networking
    ALLOWED_ORIGINS: str = "*"
    MAX_IMAGE_MB: int = 15
    MAX_PDF_MB: int = 25
    MAX_VIDEO_MB: int = 100
    MAX_TEXT_CHARS: int = 50000
    RATE_LIMIT_PER_MINUTE: int = 60
    CACHE_TTL_SECONDS: int = 1800

    # Video processing settings
    VIDEO_SAMPLE_INTERVAL_SEC: float = 2.0
    VIDEO_MAX_FRAMES: int = 16

    # Paths
    TRUSTED_SOURCES_PATH: Path = BASE_DIR / "config" / "trusted_sources.json"

    model_config = SettingsConfigDict(
        env_file=None,
        extra="ignore",
    )

    @field_validator("USE_GPU", "ALLOW_MODEL_DOWNLOAD", mode="before")
    @classmethod
    def _empty_bool_default(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return False
        return v

    @field_validator("ENVIRONMENT", mode="before")
    @classmethod
    def _empty_env_default(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return "production"
        return v

    @field_validator("ALLOWED_ORIGINS", mode="before")
    @classmethod
    def _empty_origins_default(cls, v: Any) -> Any:
        if isinstance(v, str) and not v.strip():
            return "*"
        return v

    @field_validator(
        "GEMINI_API_KEY",
        "SEARCH_API_KEY",
        "FACTCHECK_API_KEY",
        "GOOGLE_CSE_ID",
        mode="before",
    )
    @classmethod
    def _clean_secret_value(cls, v: Any) -> Any:
        if isinstance(v, str):
            return v.strip().strip('"').strip("'")
        return v

    @field_validator("SEARCH_PROVIDER", mode="before")
    @classmethod
    def _empty_provider_default(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = v.strip().strip('"').strip("'").lower()
            return cleaned or "tavily"
        return v

    @field_validator("GEMINI_MODEL", mode="before")
    @classmethod
    def _empty_gemini_model_default(cls, v: Any) -> Any:
        if isinstance(v, str):
            cleaned = v.strip().strip('"').strip("'")
            if cleaned.startswith("models/"):
                cleaned = cleaned[len("models/") :]
            return cleaned or "gemini-flash-lite-latest"
        return v

    @property
    def cors_origins(self) -> List[str]:
        """Parse comma-separated CORS origins."""
        raw = self.ALLOWED_ORIGINS.strip()
        if not raw or raw == "*":
            return ["*"]
        return [item.strip() for item in raw.split(",") if item.strip()]

    @property
    def ocr_language_list(self) -> List[str]:
        """Return configured OCR language codes."""
        return [lang.strip() for lang in self.OCR_LANGUAGES.split(",") if lang.strip()]

    def safe_status(self) -> dict:
        """Return non-sensitive configuration status flags."""
        return {
            "environment": self.ENVIRONMENT,
            "use_gpu": self.USE_GPU,
            "allow_model_download": self.ALLOW_MODEL_DOWNLOAD,
            "gemini_configured": bool(self.GEMINI_API_KEY.strip()),
            "search_configured": bool(self.SEARCH_API_KEY.strip()),
            "search_provider": self.SEARCH_PROVIDER,
            "factcheck_configured": bool(self.FACTCHECK_API_KEY.strip()),
        }


def check_startup_secrets(settings: Optional[Settings] = None) -> Dict[str, List[str]]:
    """Log and print which API key names are missing at startup (names only, never values)."""
    cfg = settings or get_settings()
    key_names = ["GEMINI_API_KEY", "SEARCH_API_KEY", "FACTCHECK_API_KEY"]
    if cfg.SEARCH_PROVIDER.strip().lower() == "google_cse":
        key_names.append("GOOGLE_CSE_ID")

    configured = [name for name in key_names if str(getattr(cfg, name, "")).strip()]
    missing = [name for name in key_names if not str(getattr(cfg, name, "")).strip()]

    summary_line = (
        f"TruthLens startup config: ENVIRONMENT={cfg.ENVIRONMENT} "
        f"USE_GPU={cfg.USE_GPU} ALLOW_MODEL_DOWNLOAD={cfg.ALLOW_MODEL_DOWNLOAD} "
        f"SEARCH_PROVIDER={cfg.SEARCH_PROVIDER}"
    )
    print(summary_line)
    _logger.info(summary_line)

    if missing:
        missing_line = (
            "Missing API keys (dependent features will fall back cleanly): "
            + ", ".join(missing)
        )
        print(missing_line)
        _logger.warning(missing_line)
    else:
        ok_line = "All API keys configured."
        print(ok_line)
        _logger.info(ok_line)

    return {"configured": configured, "missing": missing}


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()
