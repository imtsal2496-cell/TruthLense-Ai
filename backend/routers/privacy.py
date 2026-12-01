"""Privacy scan endpoint: text, PDF or image (OCR) input."""

import asyncio
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from config import get_settings
from services.privacy_scanner import ocr_image_bytes, scan_text
from utils.file_validation import cleanup_temp_file, save_upload_temp
from utils.logger import get_logger

router = APIRouter(prefix="/api", tags=["Privacy"])
logger = get_logger("truthlens.router.privacy")


def _pdf_text(data: bytes) -> str:
    import pymupdf as fitz

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return "\n".join((doc[i].get_text("text") or "") for i in range(min(doc.page_count, 30)))
    finally:
        doc.close()


@router.post("/privacy")
async def privacy_endpoint(
    request: Request,
    file: Optional[UploadFile] = File(default=None),
    text: Optional[str] = Form(default=None),
    style: str = Form(default="label"),
):
    """Scan text / PDF / image for personal data. Returns findings and a redacted copy."""
    settings = get_settings()
    temp_path = None
    source = "text"
    try:
        if "application/json" in (request.headers.get("content-type") or "").lower():
            body = await request.json()
            text, style = body.get("text"), body.get("style", "label")
        if style not in ("label", "mask"):
            style = "label"

        if file is not None:
            name = (file.filename or "").lower()
            if name.endswith(".pdf"):
                temp_path = await save_upload_temp(file, "pdf", settings.MAX_PDF_MB)
                text = await asyncio.to_thread(_pdf_text, temp_path.read_bytes())
                source = "pdf"
            elif name.endswith((".png", ".jpg", ".jpeg", ".webp", ".bmp")):
                temp_path = await save_upload_temp(file, "image", settings.MAX_IMAGE_MB)
                text = await asyncio.to_thread(ocr_image_bytes, temp_path.read_bytes())
                source = "image"
                if not text.strip():
                    raise HTTPException(status_code=422, detail="No text could be read from the image (OCR unavailable or image has no text).")
            else:
                temp_path = await save_upload_temp(file, "text", 2)
                text = temp_path.read_bytes().decode("utf-8", errors="replace")
        if not text or not text.strip():
            raise HTTPException(status_code=400, detail="Provide text, a PDF, or an image to scan.")
        if len(text) > settings.MAX_TEXT_CHARS * 4:
            raise HTTPException(status_code=413, detail="Input too large.")

        result = await asyncio.to_thread(scan_text, text, style)
        result["source"] = source
        result["scanned_text"] = text  # needed by the UI to highlight; never stored server-side
        return result
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Privacy scan error: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Privacy scan failed unexpectedly.") from exc
    finally:
        cleanup_temp_file(temp_path)

