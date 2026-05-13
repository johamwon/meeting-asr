from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path

from app.config import RECORD_DIR, Settings
from app.schemas import TranscriptRecord
from app.services.asr import create_asr_engine
from app.services.audio import duration_seconds
from app.services.diarization import assign_speakers, speaker_stats
from app.services.summarizer import LocalMinutesGenerator


class TranscriptionPipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._asr = None
        self._minutes = LocalMinutesGenerator(settings.summary_model_path)

    def run(
        self,
        audio_path: str | Path,
        filename: str,
        language: str | None = None,
        max_speakers: int | None = None,
    ) -> TranscriptRecord:
        engine = self._get_asr()
        lang = language or self.settings.asr_language
        raw_segments = engine.transcribe(audio_path, lang)
        if max_speakers == 1:
            segments = [segment.model_copy(update={"speaker": "发言人 1"}) for segment in raw_segments]
        else:
            speaker_limit = max_speakers or self.settings.diarization_max_speakers
            segments = assign_speakers(audio_path, raw_segments, max_speakers=speaker_limit)
        stats = speaker_stats(segments)
        minutes = self._minutes.generate(segments, stats, filename)
        transcript = "\n".join(
            f"[{_fmt_time(segment.start)} - {_fmt_time(segment.end)}] {segment.speaker}: {segment.text}"
            for segment in segments
        )
        record = TranscriptRecord(
            id=uuid.uuid4().hex,
            filename=filename,
            created_at=datetime.now(),
            duration_seconds=duration_seconds(audio_path),
            language=lang,
            engine=self.settings.asr_engine,
            status="done",
            segments=segments,
            transcript=transcript,
            minutes=minutes,
        )
        _save_record(record)
        return record

    def _get_asr(self):
        if self._asr is None:
            self._asr = create_asr_engine(self.settings)
        return self._asr


def _save_record(record: TranscriptRecord) -> None:
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    path = RECORD_DIR / f"{record.id}.json"
    path.write_text(record.model_dump_json(indent=2), encoding="utf-8")


def load_record(record_id: str) -> TranscriptRecord:
    path = RECORD_DIR / f"{record_id}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    return TranscriptRecord.model_validate(data)


def _fmt_time(seconds: float) -> str:
    seconds = max(float(seconds), 0)
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"
