from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from app.config import STATIC_DIR, UPLOAD_DIR, ensure_directories, ensure_local_bin_on_path, settings
from app.schemas import StatusResponse, TranscriptionTask, TranscriptRecord
from app.services.pipeline import TranscriptionPipeline, load_record
from app.services.tasks import TranscriptionTaskQueue


ensure_directories()
ensure_local_bin_on_path()

app = FastAPI(title="Local ASR Recorder", version="0.1.0")
pipeline = TranscriptionPipeline(settings)
task_queue = TranscriptionTaskQueue(pipeline, settings)


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status", response_model=StatusResponse)
def status() -> StatusResponse:
    return StatusResponse(
        asr_configured=settings.asr_configured,
        asr_engine=settings.asr_engine,
        asr_model_path=settings.asr_model_path or None,
        asr_device=settings.asr_device,
        asr_chunk_seconds=settings.asr_chunk_seconds,
        diarization_max_speakers=settings.diarization_max_speakers,
        summary_model_path=settings.summary_model_path or None,
    )


@app.post("/api/transcribe", response_model=TranscriptionTask)
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form(default=""),
    max_speakers: int = Form(default=0),
) -> TranscriptionTask:
    if not file.filename:
        raise HTTPException(status_code=400, detail="缺少文件名。")

    max_bytes = settings.max_upload_mb * 1024 * 1024
    safe_name = Path(file.filename).name
    target = UPLOAD_DIR / f"{uuid.uuid4().hex}_{safe_name}"

    size = 0
    with target.open("wb") as handle:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > max_bytes:
                target.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"文件超过 {settings.max_upload_mb}MB。")
            handle.write(chunk)

    await file.close()
    return task_queue.submit(
        target,
        filename=safe_name,
        language=language or None,
        max_speakers=max_speakers if max_speakers > 0 else None,
    )


@app.get("/api/tasks/{task_id}", response_model=TranscriptionTask)
def get_task(task_id: str) -> TranscriptionTask:
    task = task_queue.get(task_id)
    if task is None:
        raise HTTPException(status_code=404, detail="任务不存在。")
    return task


@app.get("/api/records/{record_id}", response_model=TranscriptRecord)
def get_record(record_id: str) -> TranscriptRecord:
    try:
        return load_record(record_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="记录不存在。") from exc


@app.get("/api/records/{record_id}/markdown", response_class=PlainTextResponse)
def export_markdown(record_id: str) -> str:
    record = get_record(record_id)
    return _record_to_markdown(record)


def _record_to_markdown(record: TranscriptRecord) -> str:
    minutes = record.minutes
    action_items = "\n".join(
        f"- {item.text}" + (f"（负责人：{item.owner}）" if item.owner else "") + (f"（时间：{item.due}）" if item.due else "")
        for item in minutes.action_items
    ) or "- 无"
    return f"""# {minutes.title}

## 摘要

{minutes.summary}

## 要点

{_bullets(minutes.key_points)}

## 决策

{_bullets(minutes.decisions)}

## 待办

{action_items}

## 问题

{_bullets(minutes.open_questions)}

## 原文

{record.transcript}
"""


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item}" for item in items) if items else "- 无"


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
