from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any
import re
import subprocess
import tempfile

import numpy as np
import torch

from app.config import Settings
from app.schemas import Segment
from app.services.audio import TARGET_SAMPLE_RATE, duration_seconds, load_mono_audio


class ASRConfigurationError(RuntimeError):
    pass


class ASREngine(ABC):
    @abstractmethod
    def transcribe(self, audio_path: str | Path, language: str) -> list[Segment]:
        raise NotImplementedError


def create_asr_engine(settings: Settings) -> ASREngine:
    if not settings.asr_model_path:
        raise ASRConfigurationError("未配置本地 ASR 模型。请设置 ASR_MODEL_PATH 指向本地小模型目录。")

    if settings.asr_engine == "faster-whisper":
        return FasterWhisperEngine(settings)
    if settings.asr_engine == "funasr-nano":
        return FunASRNanoEngine(settings)
    if settings.asr_engine == "transformers":
        return TransformersASREngine(settings)

    raise ASRConfigurationError(f"不支持的 ASR_ENGINE：{settings.asr_engine}")


class TransformersASREngine(ASREngine):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._pipe: Any | None = None

    def _pipeline(self) -> Any:
        if self._pipe is not None:
            return self._pipe

        model_path = Path(self.settings.asr_model_path)
        if not model_path.exists():
            raise ASRConfigurationError(f"ASR_MODEL_PATH 不存在：{model_path}")

        from transformers import pipeline

        device = 0 if self.settings.asr_device.startswith("cuda") and torch.cuda.is_available() else -1
        torch_dtype = torch.float16 if device >= 0 else torch.float32
        self._pipe = pipeline(
            "automatic-speech-recognition",
            model=str(model_path),
            tokenizer=str(model_path),
            feature_extractor=str(model_path),
            device=device,
            torch_dtype=torch_dtype,
        )
        return self._pipe

    def transcribe(self, audio_path: str | Path, language: str) -> list[Segment]:
        waveform, sample_rate = load_mono_audio(audio_path, TARGET_SAMPLE_RATE)
        audio = {"array": waveform.cpu().numpy().astype(np.float32), "sampling_rate": sample_rate}

        pipe = self._pipeline()
        kwargs: dict[str, Any] = {"return_timestamps": True}
        generate_kwargs: dict[str, Any] = {}
        if language:
            generate_kwargs["language"] = language
        if generate_kwargs:
            kwargs["generate_kwargs"] = generate_kwargs

        try:
            result = pipe(audio, chunk_length_s=30, stride_length_s=5, **kwargs)
        except TypeError:
            result = pipe(audio, chunk_length_s=30, stride_length_s=5)

        return _segments_from_transformers_result(result)


class FasterWhisperEngine(ASREngine):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        model_path = Path(self.settings.asr_model_path)
        if not model_path.exists():
            raise ASRConfigurationError(f"ASR_MODEL_PATH 不存在：{model_path}")

        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise ASRConfigurationError("当前环境未安装 faster-whisper，请安装后再使用该引擎。") from exc

        device = "cuda" if self.settings.asr_device.startswith("cuda") and torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        self._model = WhisperModel(str(model_path), device=device, compute_type=compute_type)
        return self._model

    def transcribe(self, audio_path: str | Path, language: str) -> list[Segment]:
        model = self._load_model()
        segments, _info = model.transcribe(
            str(audio_path),
            language=language or None,
            vad_filter=True,
            beam_size=5,
            word_timestamps=False,
        )
        output: list[Segment] = []
        for item in segments:
            text = (item.text or "").strip()
            if not text:
                continue
            output.append(
                Segment(
                    start=max(float(item.start or 0), 0),
                    end=max(float(item.end or item.start or 0), 0),
                    speaker="发言人 1",
                    text=text,
                    confidence=None,
                )
            )
        if not output:
            raise RuntimeError("ASR 没有返回可用文本。")
        return output


class FunASRNanoEngine(ASREngine):
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: Any | None = None

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model

        model_path = Path(self.settings.asr_model_path)
        if not model_path.exists():
            raise ASRConfigurationError(f"ASR_MODEL_PATH 不存在：{model_path}")

        remote_code = Path(self.settings.asr_remote_code)
        if not remote_code.exists():
            raise ASRConfigurationError(
                "Fun-ASR-Nano 需要官方 remote_code。请确认 vendor/Fun-ASR/model.py 存在，"
                "或通过 ASR_REMOTE_CODE 指向该文件。"
            )

        try:
            from funasr import AutoModel
        except ImportError as exc:
            raise ASRConfigurationError("当前环境未安装 funasr，请使用项目 .venv 后再启动服务。") from exc

        device = self._device()
        self._model = AutoModel(
            model=model_path.resolve().as_posix(),
            trust_remote_code=True,
            remote_code=remote_code.resolve().as_posix(),
            device=device,
            disable_update=True,
        )
        return self._model

    def transcribe(self, audio_path: str | Path, language: str) -> list[Segment]:
        model = self._load_model()
        source = Path(audio_path).resolve()
        chunk_seconds = max(int(self.settings.asr_chunk_seconds), 10)
        source_duration = duration_seconds(source)

        if source_duration is not None and source_duration <= chunk_seconds:
            result = self._generate(model, source, language)
            return _segments_from_funasr_result(result, offset=0.0, fallback_duration=source_duration)

        with tempfile.TemporaryDirectory(prefix="funasr_chunks_") as temp_dir:
            chunks = _split_audio_for_funasr(source, Path(temp_dir), chunk_seconds)
            segments: list[Segment] = []
            for index, chunk_path in enumerate(chunks):
                chunk_offset = index * chunk_seconds
                chunk_duration = duration_seconds(chunk_path) or float(chunk_seconds)
                result = self._generate(model, chunk_path, language)
                segments.extend(
                    _segments_from_funasr_result(
                        result,
                        offset=float(chunk_offset),
                        fallback_duration=chunk_duration,
                    )
                )
            if not segments:
                raise RuntimeError("Fun-ASR-Nano 没有返回可用文本。")
            return _merge_adjacent_segments(segments)

    def _generate(self, model: Any, audio_path: Path, language: str) -> Any:
        return model.generate(
            input=[str(audio_path.resolve())],
            cache={},
            batch_size=1,
            language=_funasr_language(language),
            itn=True,
        )

    def _device(self) -> str:
        if self.settings.asr_device.startswith("cuda") and torch.cuda.is_available():
            return self.settings.asr_device if ":" in self.settings.asr_device else "cuda:0"
        return "cpu"


def _segments_from_transformers_result(result: Any) -> list[Segment]:
    chunks = result.get("chunks") if isinstance(result, dict) else None
    if not chunks:
        text = (result.get("text", "") if isinstance(result, dict) else str(result)).strip()
        if not text:
            raise RuntimeError("ASR 没有返回可用文本。")
        return [Segment(start=0, end=0, speaker="发言人 1", text=text)]

    segments: list[Segment] = []
    cursor = 0.0
    for chunk in chunks:
        text = (chunk.get("text") or "").strip()
        if not text:
            continue
        timestamp = chunk.get("timestamp") or chunk.get("timestamps") or (None, None)
        start, end = _parse_timestamp(timestamp, cursor)
        cursor = max(cursor, end)
        segments.append(Segment(start=start, end=end, speaker="发言人 1", text=text))

    if not segments:
        raise RuntimeError("ASR 没有返回可用文本。")
    return segments


def _parse_timestamp(value: Any, fallback: float) -> tuple[float, float]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        start = float(value[0] or fallback)
        end = float(value[1] or start)
        return max(start, 0), max(end, start)
    return fallback, fallback


def _segments_from_funasr_result(result: Any, offset: float = 0.0, fallback_duration: float = 0.0) -> list[Segment]:
    if not result:
        return []

    item = result[0] if isinstance(result, list) else result
    text = (item.get("text_tn") or item.get("text") or "").strip()
    if not text:
        return []

    timestamps = item.get("timestamps") or []
    duration = _timestamp_duration(timestamps) or fallback_duration
    sentences = _split_sentences(text)
    if len(sentences) <= 1:
        return [Segment(start=round(offset, 3), end=round(offset + duration, 3), speaker="发言人 1", text=text)]

    total_chars = max(sum(len(sentence) for sentence in sentences), 1)
    cursor = 0.0
    segments: list[Segment] = []
    for index, sentence in enumerate(sentences):
        share = len(sentence) / total_chars
        end = duration if index == len(sentences) - 1 else min(duration, cursor + duration * share)
        segments.append(
            Segment(
                start=round(offset + cursor, 3),
                end=round(offset + max(end, cursor), 3),
                speaker="发言人 1",
                text=sentence,
            )
        )
        cursor = end
    return segments


def _split_sentences(text: str) -> list[str]:
    values = [part.strip() for part in re.findall(r"[^。！？!?；;\n]+[。！？!?；;]?", text) if part.strip()]
    return values or [text]


def _timestamp_duration(timestamps: Any) -> float:
    if not isinstance(timestamps, list) or not timestamps:
        return 0.0
    end_values = []
    for item in timestamps:
        if isinstance(item, dict) and item.get("end_time") is not None:
            end_values.append(float(item["end_time"]))
    return round(max(end_values), 3) if end_values else 0.0


def _funasr_language(language: str) -> str:
    mapping = {
        "": "中文",
        "auto": "中文",
        "zh": "中文",
        "cn": "中文",
        "chinese": "中文",
        "en": "英文",
        "english": "英文",
        "ja": "日文",
        "jp": "日文",
        "japanese": "日文",
    }
    return mapping.get((language or "").strip().lower(), language or "中文")


def _split_audio_for_funasr(source: Path, output_dir: Path, chunk_seconds: int) -> list[Path]:
    output_pattern = output_dir / "chunk_%05d.wav"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_seconds),
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-ac",
        "1",
        "-c:a",
        "pcm_s16le",
        str(output_pattern),
    ]
    try:
        subprocess.run(command, check=True, capture_output=True)
    except FileNotFoundError as exc:
        raise RuntimeError("未找到 ffmpeg，无法对长录音分块。请确认 H:\\asr\\bin\\ffmpeg.exe 存在。") from exc
    except subprocess.CalledProcessError as exc:
        message = exc.stderr.decode("utf-8", errors="ignore").strip()
        raise RuntimeError(f"音频分块失败：{message}") from exc

    chunks = sorted(output_dir.glob("chunk_*.wav"))
    if not chunks:
        raise RuntimeError("音频分块失败：没有生成可转写片段。")
    return chunks


def _merge_adjacent_segments(segments: list[Segment]) -> list[Segment]:
    merged: list[Segment] = []
    for segment in segments:
        if not merged:
            merged.append(segment)
            continue
        previous = merged[-1]
        if previous.speaker == segment.speaker and previous.text and len(previous.text) < 80:
            merged[-1] = previous.model_copy(
                update={
                    "end": segment.end,
                    "text": f"{previous.text}{segment.text}",
                }
            )
        else:
            merged.append(segment)
    return merged
