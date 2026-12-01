"""Video endpoints: submit a background job and poll it."""

import asyncio

from fastapi import APIRouter, File, HTTPException, UploadFile

from config import get_settings
from services.video_detector import create_job, get_job, run_video_job
from utils.file_validation import save_upload_temp

router = APIRouter(prefix="/api", tags=["Video"])
_tasks: set = set()  # keep references so tasks are not garbage collected


@router.post("/video", status_code=202)
async def submit_video(file: UploadFile = File(...)):
    """Validate and store the upload temporarily, then analyse it in the background."""
    path = await save_upload_temp(file, modality="video", max_mb=get_settings().MAX_VIDEO_MB)
    job_id = create_job()
    task = asyncio.create_task(run_video_job(job_id, path))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return {"job_id": job_id, "status": "queued", "poll": f"/api/job/{job_id}"}


@router.get("/job/{job_id}")
async def job_status(job_id: str):
    """Return job progress and, once done, the result."""
    if len(job_id) != 32 or not job_id.isalnum():
        raise HTTPException(status_code=404, detail="Job not found.")
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found or expired.")
    return {k: job[k] for k in ("id", "status", "progress", "stage", "result", "error")}
