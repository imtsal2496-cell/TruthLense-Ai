"""Image AI-detection endpoint."""

import asyncio

from fastapi import APIRouter, File, HTTPException, UploadFile

from config import get_settings
from services.image_detector import analyze_image_bytes
from utils.file_validation import cleanup_temp_file, save_upload_temp
from utils.logger import get_logger

router = APIRouter(prefix="/api", tags=["Image Detection"])
logger = get_logger("truthlens.router.image")


@router.post("/image")
async def detect_image_endpoint(file: UploadFile = File(...)):
    """Analyze an uploaded image; file is deleted right after processing."""
    settings = get_settings()
    temp_path = None
    try:
        temp_path = await save_upload_temp(file, modality="image", max_mb=settings.MAX_IMAGE_MB)
        data = temp_path.read_bytes()
        cleanup_temp_file(temp_path)
        temp_path = None
        return await asyncio.to_thread(analyze_image_bytes, data)
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.error("Image detection error: %s", type(exc).__name__)
        raise HTTPException(status_code=500, detail="Image analysis failed unexpectedly.") from exc
    finally:
        cleanup_temp_file(temp_path)
