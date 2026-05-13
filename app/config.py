from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import torch


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
RECORD_DIR = DATA_DIR / "records"
TASK_DIR = DATA_DIR / "tasks"
STATIC_DIR = BASE_DIR / "static"
MODEL_DIR = BASE_DIR / "models"
LOCAL_BIN_DIR = BASE_DIR / "bin"
FUNASR_NANO_MODEL_DIR = MODEL_DIR / "Fun-ASR-Nano-2512"
FUNASR_NANO_REMOTE_CODE = BASE_DIR / "vendor" / "Fun-ASR" / "model.py"


def _default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def _snapshot_dir(cache_name: str) -> str | None:
    root = Path.home() / ".cache" / "huggingface" / "hub" / cache_name / "snapshots"
    if not root.exists():
        return None
    snapshots = [p for p in root.iterdir() if p.is_dir()]
    if not snapshots:
        return None
    snapshots.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return str(snapshots[0])


def _default_summary_model() -> str | None:
    return (
        _snapshot_dir("models--BAAI--bge-small-zh-v1.5")
        or _snapshot_dir("models--sentence-transformers--paraphrase-multilingual-MiniLM-L12-v2")
    )


def _default_asr_engine() -> str:
    return "funasr-nano" if FUNASR_NANO_MODEL_DIR.exists() else "transformers"


def _default_asr_model_path() -> str:
    return str(FUNASR_NANO_MODEL_DIR) if FUNASR_NANO_MODEL_DIR.exists() else ""


@dataclass(frozen=True)
class Settings:
    asr_engine: str = os.getenv("ASR_ENGINE", _default_asr_engine()).strip().lower()
    asr_model_path: str = os.getenv("ASR_MODEL_PATH", _default_asr_model_path()).strip()
    asr_remote_code: str = os.getenv("ASR_REMOTE_CODE", str(FUNASR_NANO_REMOTE_CODE)).strip()
    asr_device: str = os.getenv("ASR_DEVICE", _default_device()).strip()
    asr_language: str = os.getenv("ASR_LANGUAGE", "zh").strip()
    asr_chunk_seconds: int = int(os.getenv("ASR_CHUNK_SECONDS", "20"))
    diarization_max_speakers: int = int(os.getenv("DIARIZATION_MAX_SPEAKERS", "8"))
    summary_model_path: str = os.getenv("SUMMARY_MODEL_PATH", _default_summary_model() or "").strip()
    max_upload_mb: int = int(os.getenv("MAX_UPLOAD_MB", "500"))

    @property
    def asr_configured(self) -> bool:
        return bool(self.asr_model_path)


settings = Settings()


def ensure_directories() -> None:
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    TASK_DIR.mkdir(parents=True, exist_ok=True)


def ensure_local_bin_on_path() -> None:
    if LOCAL_BIN_DIR.exists():
        current = os.environ.get("PATH", "")
        bin_path = str(LOCAL_BIN_DIR)
        if bin_path.lower() not in current.lower().split(os.pathsep):
            os.environ["PATH"] = bin_path + os.pathsep + current
