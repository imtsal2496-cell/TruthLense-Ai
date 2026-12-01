"""PDF AI-detection endpoint."""

from fastapi import APIRouter, File, HTTPException, UploadFile

from config import get_settings
from services.pdf_analyzer import analyze_pdf
from utils.file_validation import cleanup_temp_file, save_upload_temp
from utils.logger import get_logger

router = APIRouter(prefix="/api", tags=["PDF"])
logger = get_logger("truthlens.router.pdf")


@router.post("/pdf")
async def detect_pdf_endpoint(file: UploadFile = File(...)):
    """Analyze an uploaded PDF page by page; the upload is deleted after reading."""
    settings = get_settings()
    temp_path = None
    try:
        temp_path = await save_upload_temp(file, modality="pdf", max_mb=settings.MAX_PDF_MB)
        data = temp_path.read_bytes()
        cleanup_temp_file(temp_path)
        temp_path = None
        return await analyze_pdf(data)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("PDF analysis error: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="PDF analysis failed unexpectedly.") from exc
    finally:
        cleanup_temp_file(temp_path)
