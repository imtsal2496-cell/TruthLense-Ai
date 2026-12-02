"""Upload validation, magic-byte inspection, sanitization, and temp cleanup."""

import re
import tempfile
import uuid
from pathlib import Path
from typing import Dict, Set

from fastapi import HTTPException, UploadFile

ALLOWED_EXTENSIONS: Dict[str, Set[str]] = {
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
    "pdf": {".pdf"},
    "video": {".mp4", ".mov", ".avi", ".mkv", ".webm"},
    "text": {".txt", ".md", ".csv"},
}

ALLOWED_MIME_PREFIXES: Dict[str, tuple] = {
    "image": ("image/",),
    "pdf": ("application/pdf", "application/octet-stream"),
    "video": ("video/", "application/octet-stream"),
    "text": ("text/", "application/octet-stream"),
}


def sanitize_filename(filename: str | None) -> str:
    """Return a safe UUID-prefixed filename stripped of traversal or shell chars."""
    raw_name = Path(filename or "upload.bin").name
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", Path(raw_name).stem)[:48] or "file"
    suffix = re.sub(r"[^A-Za-z0-9.]", "", Path(raw_name).suffix.lower())[:10]
    return f"{uuid.uuid4().hex[:12]}_{stem}{suffix}"


def _matches_magic_bytes(head: bytes, modality: str) -> bool:
    """Verify file header magic bytes match the expected media modality."""
    if not head:
        return False
    if modality == "pdf":
        return head.startswith(b"%PDF-")
    if modality == "image":
        return (
            head.startswith(b"\x89PNG\r\n\x1a\n")
            or head.startswith(b"\xff\xd8\xff")
            or (head.startswith(b"RIFF") and b"WEBP" in head[:16])
            or head.startswith(b"BM")
        )
    if modality == "video":
        return (
            b"ftyp" in head[:24]
            or b"moov" in head[:24]
            or b"mdat" in head[:24]
            or b"wide" in head[:24]
            or head.startswith(b"\x1a\x45\xdf\xa3")
            or (head.startswith(b"RIFF") and b"AVI" in head[:16])
        )
    if modality == "text":
        return b"\x00" not in head[:256]
    return True


async def save_upload_temp(upload: UploadFile, modality: str, max_mb: int) -> Path:
    """Validate extension, MIME, magic bytes, and size while streaming to temp disk."""
    if modality not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported upload modality: {modality}")

    ext = Path(upload.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS[modality]:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS[modality])}",
        )

    content_type = (upload.content_type or "application/octet-stream").lower()
    if not content_type.startswith(ALLOWED_MIME_PREFIXES[modality]):
        raise HTTPException(status_code=400, detail=f"Invalid MIME type: {content_type}")

    max_bytes = max_mb * 1024 * 1024
    safe_name = sanitize_filename(upload.filename)
    suffix = Path(safe_name).suffix
    temp_file = tempfile.NamedTemporaryFile(delete=False, prefix="tl_", suffix=suffix)
    temp_path = Path(temp_file.name)

    total_read = 0
    header_bytes = b""
    try:
        while True:
            chunk = await upload.read(512 * 1024)
            if not chunk:
                break
            if not header_bytes:
                header_bytes = chunk[:64]
                if not _matches_magic_bytes(header_bytes, modality):
                    raise HTTPException(
                        status_code=400,
                        detail=f"File content signature does not match expected {modality} format.",
                    )
            total_read += len(chunk)
            if total_read > max_bytes:
                raise HTTPException(
                    status_code=413,
                    detail=f"File exceeds maximum allowed size of {max_mb} MB.",
                )
            temp_file.write(chunk)
        temp_file.close()
        if total_read == 0:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        return temp_path
    except Exception:
        temp_file.close()
        cleanup_temp_file(temp_path)
        raise


def cleanup_temp_file(path: Path | None) -> None:
    """Delete temporary uploaded file if it exists."""
    if path is None:
        return
    try:
        if path.exists():
            path.unlink()
    except OSError:
        pass
