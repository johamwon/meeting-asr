from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import numpy as np

from app.schemas import ActionItem, MeetingMinutes, Segment, SpeakerStat


SENTENCE_RE = re.compile(r"[^。！？!?；;\n]+[。！？!?；;]?")
ACTION_RE = re.compile(r"(需要|请|负责|安排|推进|跟进|完成|提交|确认|整理|下周|明天|今天|会后)")
DECISION_RE = re.compile(r"(决定|确定|确认|通过|结论|定为|统一|采用|批准)")
QUESTION_RE = re.compile(r"([？?]|是否|怎么|如何|为什么|能不能|可不可以)")
OWNER_RE = re.compile(r"(?:由|请|让)([\u4e00-\u9fa5A-Za-z0-9_]{1,12})(?:来|负责|跟进|处理|完成)?")


class LocalMinutesGenerator:
    def __init__(self, model_path: str | None = None) -> None:
        self.model_path = model_path or ""
        self._model = None
        self._model_failed = False

    def generate(self, segments: list[Segment], stats: list[SpeakerStat], filename: str) -> MeetingMinutes:
        sentences = _sentences(segments)
        key_points = self._key_points(sentences, limit=6)
        decisions = _pick_by_pattern(sentences, DECISION_RE, limit=6)
        questions = _pick_by_pattern(sentences, QUESTION_RE, limit=6)
        actions = [_action_item(sentence) for sentence in _pick_by_pattern(sentences, ACTION_RE, limit=8)]
        summary = _build_summary(key_points, sentences)
        return MeetingMinutes(
            title=_title_from_filename(filename),
            summary=summary,
            key_points=key_points,
            decisions=decisions,
            action_items=actions,
            open_questions=questions,
            speaker_stats=stats,
        )

    def _key_points(self, sentences: list[str], limit: int) -> list[str]:
        if not sentences:
            return []
        if len(sentences) <= limit:
            return sentences

        embeddings = self._embed(sentences)
        if embeddings is not None:
            centroid = embeddings.mean(axis=0, keepdims=True)
            scores = (embeddings @ centroid.T).reshape(-1)
            return _top_in_original_order(sentences, scores, limit)

        scores = _keyword_scores(sentences)
        return _top_in_original_order(sentences, scores, limit)

    def _embed(self, sentences: list[str]) -> np.ndarray | None:
        model = self._load_model()
        if model is None:
            return None
        try:
            vectors = model.encode(sentences, normalize_embeddings=True, show_progress_bar=False)
        except Exception:
            return None
        return np.asarray(vectors, dtype=np.float32)

    def _load_model(self):
        if self._model is not None:
            return self._model
        if self._model_failed or not self.model_path:
            return None
        path = Path(self.model_path)
        if not path.exists():
            self._model_failed = True
            return None
        try:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(str(path), device="cpu")
            return self._model
        except Exception:
            self._model_failed = True
            return None


def _sentences(segments: list[Segment]) -> list[str]:
    values: list[str] = []
    for segment in segments:
        text = _clean(segment.text)
        for match in SENTENCE_RE.findall(text):
            sentence = _clean(match)
            if len(sentence) >= 4:
                values.append(sentence)
    return values


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _title_from_filename(filename: str) -> str:
    stem = Path(filename).stem.strip()
    return stem or "录音纪要"


def _build_summary(key_points: list[str], sentences: list[str]) -> str:
    source = key_points[:3] or sentences[:3]
    if not source:
        return "暂无可总结内容。"
    return " ".join(source)


def _pick_by_pattern(sentences: list[str], pattern: re.Pattern[str], limit: int) -> list[str]:
    picked: list[str] = []
    seen: set[str] = set()
    for sentence in sentences:
        if pattern.search(sentence) and sentence not in seen:
            picked.append(sentence)
            seen.add(sentence)
        if len(picked) >= limit:
            break
    return picked


def _action_item(sentence: str) -> ActionItem:
    owner_match = OWNER_RE.search(sentence)
    owner = owner_match.group(1) if owner_match else None
    due = _extract_due(sentence)
    return ActionItem(text=sentence, owner=owner, due=due)


def _extract_due(sentence: str) -> str | None:
    for keyword in ("今天", "明天", "本周", "下周", "月底", "会后"):
        if keyword in sentence:
            return keyword
    return None


def _keyword_scores(sentences: list[str]) -> np.ndarray:
    tokens = []
    for sentence in sentences:
        tokens.extend(re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]{2,}", sentence))
    frequencies = Counter(tokens)
    scores = []
    for idx, sentence in enumerate(sentences):
        score = sum(frequencies[token] for token in re.findall(r"[\u4e00-\u9fa5A-Za-z0-9]{2,}", sentence))
        score += 3 if ACTION_RE.search(sentence) else 0
        score += 3 if DECISION_RE.search(sentence) else 0
        score -= idx * 0.01
        scores.append(score)
    return np.asarray(scores, dtype=np.float32)


def _top_in_original_order(sentences: list[str], scores: np.ndarray, limit: int) -> list[str]:
    order = np.argsort(scores)[::-1][:limit]
    keep = sorted(int(i) for i in order)
    return [sentences[i] for i in keep]
