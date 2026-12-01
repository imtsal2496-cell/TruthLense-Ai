"""Text AI-content detection endpoint."""

from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field

from config import get_settings
from services.text_detector import analyze_text
from utils.file_validation import cleanup_temp_file, save_upload_temp
from utils.logger import get_logger

router = APIRouter(prefix="/api", tags=["Text Detection"])
logger = get_logger("truthlens.router.text")


class TextAnalyzeRequest(BaseModel):
    """JSON body payload for text analysis."""

    text: str = Field(..., min_length=10, max_length=50000)
    language: str = Field(default="auto")
    explain_language: str = Field(default="en")


@router.post("/text")
async def detect_text_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    language: str = Form(default="auto"),
    explain_language: str = Form(default="en"),
):
    """Analyze pasted JSON text, form text, or an uploaded .txt/.md file."""
    settings = get_settings()
    content_type = (request.headers.get("content-type") or "").lower()
    temp_path = None

    try:
        if "application/json" in content_type:
            body = await request.json()
            payload = TextAnalyzeRequest(**body)
            input_text = payload.text
            language = payload.language
            explain_language = payload.explain_language
        elif file is not None:
            temp_path = await save_upload_temp(file, modality="text", max_mb=2)
            raw_bytes = temp_path.read_bytes()
            input_text = raw_bytes.decode("utf-8", errors="replace")
        elif text is not None:
            input_text = text
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide JSON {'text': ...}, form field 'text', or upload a .txt/.md file.",
            )

        if len(input_text.strip()) < 10:
            raise HTTPException(status_code=400, detail="Input text must be at least 10 characters.")
        if len(input_text) > settings.MAX_TEXT_CHARS:
            raise HTTPException(
                status_code=413,
                detail=f"Text exceeds maximum allowed {settings.MAX_TEXT_CHARS} characters.",
            )

        logger.info("Running text detection (chars=%d)", len(input_text))
        return await analyze_text(
            input_text,
            source_language=language,
            explain_language=explain_language,
        )
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Text detection error: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Text analysis failed unexpectedly.") from exc
    finally:
        cleanup_temp_file(temp_path)
