from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torchaudio
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from app.schemas import Segment, SpeakerStat
from app.services.audio import TARGET_SAMPLE_RATE, load_mono_audio


MAX_FEATURE_SECONDS = 12.0
DEFAULT_MAX_SPEAKERS = 8


def assign_speakers(
    audio_path: str | Path,
    segments: list[Segment],
    max_speakers: int | None = None,
) -> list[Segment]:
    if len(segments) <= 1 or max_speakers == 1:
        return [_copy_with_speaker(segment, "发言人 1") for segment in segments]

    waveform, sample_rate = load_mono_audio(audio_path, TARGET_SAMPLE_RATE)
    features = np.vstack([_segment_feature(waveform, sample_rate, s.start, s.end) for s in segments])

    max_k = min(max_speakers or DEFAULT_MAX_SPEAKERS, len(segments))
    if max_k <= 1 or np.allclose(features, features[0]):
        labels = np.zeros(len(segments), dtype=int)
    else:
        labels = _cluster(features, max_k)

    ordered: OrderedDict[int, str] = OrderedDict()
    next_id = 1
    assigned: list[Segment] = []
    for segment, label in zip(segments, labels, strict=True):
        label_int = int(label)
        if label_int not in ordered:
            ordered[label_int] = f"发言人 {next_id}"
            next_id += 1
        assigned.append(_copy_with_speaker(segment, ordered[label_int]))
    return assigned


def speaker_stats(segments: list[Segment]) -> list[SpeakerStat]:
    stats: OrderedDict[str, dict[str, float | int]] = OrderedDict()
    for segment in segments:
        entry = stats.setdefault(segment.speaker, {"seconds": 0.0, "segments": 0, "chars": 0})
        entry["seconds"] = float(entry["seconds"]) + max(segment.end - segment.start, 0)
        entry["segments"] = int(entry["segments"]) + 1
        entry["chars"] = int(entry["chars"]) + len(segment.text)

    return [
        SpeakerStat(
            speaker=speaker,
            seconds=round(float(values["seconds"]), 2),
            segments=int(values["segments"]),
            chars=int(values["chars"]),
        )
        for speaker, values in stats.items()
    ]


def _cluster(features: np.ndarray, max_k: int) -> np.ndarray:
    best_labels: np.ndarray | None = None
    best_score = -1.0
    for k in range(2, max_k + 1):
        model = KMeans(n_clusters=k, random_state=7, n_init="auto")
        labels = model.fit_predict(features)
        if len(set(labels)) < 2:
            continue
        try:
            score = silhouette_score(features, labels)
        except ValueError:
            score = -1.0
        if score > best_score:
            best_score = score
            best_labels = labels
    if best_labels is None:
        return np.zeros(len(features), dtype=int)
    return best_labels


def _segment_feature(waveform: torch.Tensor, sample_rate: int, start: float, end: float) -> np.ndarray:
    total = waveform.shape[0]
    start_idx = max(int(start * sample_rate), 0)
    end_idx = min(int(end * sample_rate), total)
    if end_idx <= start_idx:
        window = int(1.5 * sample_rate)
        start_idx = min(max(start_idx, 0), max(total - window, 0))
        end_idx = min(start_idx + window, total)
    else:
        max_window = int(MAX_FEATURE_SECONDS * sample_rate)
        if end_idx - start_idx > max_window:
            midpoint = (start_idx + end_idx) // 2
            start_idx = max(midpoint - max_window // 2, 0)
            end_idx = min(start_idx + max_window, total)

    chunk = waveform[start_idx:end_idx]
    if chunk.numel() < sample_rate // 4:
        chunk = torch.nn.functional.pad(chunk, (0, sample_rate // 4 - chunk.numel()))

    chunk = chunk.unsqueeze(0)
    mfcc = torchaudio.transforms.MFCC(
        sample_rate=sample_rate,
        n_mfcc=20,
        melkwargs={"n_fft": 400, "hop_length": 160, "n_mels": 40},
    )(chunk)
    mfcc = mfcc.squeeze(0)
    mean = mfcc.mean(dim=1)
    std = mfcc.std(dim=1)
    energy = torch.sqrt(torch.mean(chunk.square(), dim=1))
    vector = torch.cat([mean, std, energy]).detach().cpu().numpy()
    norm = np.linalg.norm(vector)
    return vector / norm if norm > 0 else vector


def _copy_with_speaker(segment: Segment, speaker: str) -> Segment:
    return segment.model_copy(update={"speaker": speaker})
