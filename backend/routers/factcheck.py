"""Fact-check endpoint."""

from typing import Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from services.fact_checker import run_factcheck
from utils.logger import get_logger

router = APIRouter(prefix="/api", tags=["Fact Check"])
logger = get_logger("truthlens.router.factcheck")


class FactCheckRequest(BaseModel):
    """Claim, article text, or URL to verify."""

    text: Optional[str] = Field(default=None, max_length=50000)
    url: Optional[str] = Field(default=None, max_length=2000)
    explain_language: str = "en"


@router.post("/factcheck")
async def factcheck_endpoint(req: FactCheckRequest):
    """Run the live fact-checking pipeline."""
    try:
        return await run_factcheck(req.text, req.url, req.explain_language)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Fact-check error: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Fact-check failed unexpectedly.") from exc
