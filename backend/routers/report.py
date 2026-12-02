"""PDF report endpoint."""

import asyncio
from typing import Any, Dict

from fastapi import APIRouter, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

from services.report_generator import build_report
from utils.logger import get_logger

router = APIRouter(prefix="/api", tags=["Report"])
logger = get_logger("truthlens.router.report")

_DROP = {"heatmap_png", "preview_jpeg", "scanned_text", "redacted_text", "findings", "sentences"}


class ReportRequest(BaseModel):
    """Wraps any result object returned by the analysis endpoints."""

    result: Dict[str, Any]


@router.post("/report")
async def report_endpoint(req: ReportRequest):
    """Return a PDF built from a result. Nothing is stored."""
    if not isinstance(req.result, dict) or not req.result.get("modality"):
        raise HTTPException(status_code=400, detail="A valid analysis result is required.")
    slim = {k: v for k, v in req.result.items() if k not in _DROP}
    try:
        pdf = await asyncio.to_thread(build_report, slim)
    except Exception as exc:
        logger.error("Report generation error: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Could not generate the report.") from exc
    return Response(content=pdf, media_type="application/pdf",
                    headers={"Content-Disposition": 'attachment; filename="truthlens-report.pdf"'})
