from __future__ import annotations

import threading
import uuid
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from app.config import Settings, TASK_DIR
from app.schemas import TranscriptionTask
from app.services.pipeline import TranscriptionPipeline


class TranscriptionTaskQueue:
    def __init__(self, pipeline: TranscriptionPipeline, settings: Settings) -> None:
        self.pipeline = pipeline
        self.settings = settings
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="asr-task")
        self._lock = threading.Lock()
        self._tasks: dict[str, TranscriptionTask] = {}

    def submit(
        self,
        audio_path: str | Path,
        filename: str,
        language: str | None,
        max_speakers: int | None,
    ) -> TranscriptionTask:
        task = TranscriptionTask(
            id=uuid.uuid4().hex,
            filename=filename,
            status="queued",
            created_at=datetime.now(),
        )
        with self._lock:
            self._tasks[task.id] = task
        _save_task(task)
        self._executor.submit(self._run_task, task.id, Path(audio_path), filename, language, max_speakers)
        return task

    def get(self, task_id: str) -> TranscriptionTask | None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task:
                return task.model_copy(deep=True)
        return _load_task(task_id)

    def _run_task(
        self,
        task_id: str,
        audio_path: Path,
        filename: str,
        language: str | None,
        max_speakers: int | None,
    ) -> None:
        started_at = datetime.now()
        self._update(task_id, status="running", started_at=started_at)
        try:
            record = self.pipeline.run(audio_path, filename, language=language, max_speakers=max_speakers)
        except Exception as exc:
            finished_at = datetime.now()
            self._update(
                task_id,
                status="failed",
                finished_at=finished_at,
                elapsed_seconds=_elapsed(started_at, finished_at),
                error=f"转写失败：{exc}",
            )
            return

        finished_at = datetime.now()
        self._update(
            task_id,
            status="done",
            finished_at=finished_at,
            elapsed_seconds=_elapsed(started_at, finished_at),
            record_id=record.id,
            result=record,
        )

    def _update(self, task_id: str, **changes) -> None:
        with self._lock:
            task = self._tasks[task_id]
            self._tasks[task_id] = task.model_copy(update=changes)
            updated = self._tasks[task_id]
        _save_task(updated)


def _elapsed(started_at: datetime, finished_at: datetime) -> float:
    return round((finished_at - started_at).total_seconds(), 3)


def _save_task(task: TranscriptionTask) -> None:
    TASK_DIR.mkdir(parents=True, exist_ok=True)
    path = TASK_DIR / f"{task.id}.json"
    path.write_text(task.model_dump_json(indent=2), encoding="utf-8")


def _load_task(task_id: str) -> TranscriptionTask | None:
    path = TASK_DIR / f"{task_id}.json"
    if not path.exists():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return TranscriptionTask.model_validate(data)
