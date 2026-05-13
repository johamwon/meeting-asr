from __future__ import annotations

from pathlib import Path
import re
import subprocess

import numpy as np
import torch
import torchaudio


TARGET_SAMPLE_RATE = 16_000


class AudioLoadError(RuntimeError):
    pass


def load_mono_audio(path: str | Path, sample_rate: int = TARGET_SAMPLE_RATE) -> tuple[torch.Tensor, int]:
    audio_path = str(path)
    try:
        waveform, source_rate = torchaudio.load(audio_path)
    except Exception as exc:  # torchaudio surfaces backend-specific exceptions.
        return _load_mono_audio_with_ffmpeg(audio_path, sample_rate, exc)

    if waveform.numel() == 0:
        raise AudioLoadError("音频文件为空。")

    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if source_rate != sample_rate:
        waveform = torchaudio.functional.resample(waveform, source_rate, sample_rate)

    return waveform.squeeze(0).contiguous(), sample_rate


def duration_seconds(path: str | Path) -> float | None:
    try:
        metadata = torchaudio.info(str(path))
    except Exception:
        return _duration_seconds_with_ffmpeg(path)
    if not metadata.sample_rate:
        return None
    return round(metadata.num_frames / metadata.sample_rate, 3)


def _load_mono_audio_with_ffmpeg(audio_path: str, sample_rate: int, original_error: Exception) -> tuple[torch.Tensor, int]:
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        audio_path,
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-",
    ]
    try:
        completed = subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError as exc:
        raise AudioLoadError(f"无法读取音频文件，且未找到 ffmpeg：{original_error}") from exc
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode("utf-8", errors="ignore").strip()
        raise AudioLoadError(f"无法读取音频文件：{message or original_error}") from exc

    audio = np.frombuffer(completed.stdout, dtype=np.float32).copy()
    if audio.size == 0:
        raise AudioLoadError("音频文件为空。")
    return torch.from_numpy(audio).contiguous(), sample_rate


def _duration_seconds_with_ffmpeg(path: str | Path) -> float | None:
    command = ["ffmpeg", "-hide_banner", "-i", str(path), "-f", "null", "-"]
    try:
        completed = subprocess.run(command, capture_output=True)
    except FileNotFoundError:
        return None
    output = completed.stderr.decode("utf-8", errors="ignore")
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", output)
    if not match:
        return None
    hours, minutes, seconds = match.groups()
    return round(int(hours) * 3600 + int(minutes) * 60 + float(seconds), 3)
