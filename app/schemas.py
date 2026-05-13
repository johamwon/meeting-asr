from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class Segment(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    speaker: str
    text: str
    confidence: float | None = None


class SpeakerStat(BaseModel):
    speaker: str
    seconds: float
    segments: int
    chars: int


class ActionItem(BaseModel):
    text: str
    owner: str | None = None
    due: str | None = None


class MeetingMinutes(BaseModel):
    title: str
    summary: str
    key_points: list[str]
    decisions: list[str]
    action_items: list[ActionItem]
    open_questions: list[str]
    speaker_stats: list[SpeakerStat]


class TranscriptRecord(BaseModel):
    id: str
    filename: str
    created_at: datetime
    duration_seconds: float | None = None
    language: str
    engine: str
    status: Literal["done"]
    segments: list[Segment]
    transcript: str
    minutes: MeetingMinutes


class TranscriptionTask(BaseModel):
    id: str
    filename: str
    status: Literal["queued", "running", "done", "failed"]
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    elapsed_seconds: float | None = None
    error: str | None = None
    record_id: str | None = None
    result: TranscriptRecord | None = None


class StatusResponse(BaseModel):
    asr_configured: bool
    asr_engine: str
    asr_model_path: str | None
    asr_device: str
    asr_chunk_seconds: int
    diarization_max_speakers: int
    summary_model_path: str | None
