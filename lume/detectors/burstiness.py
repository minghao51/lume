# lume/detectors/burstiness.py
import re
import numpy as np
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult


class BurstinessDetector(BaseDetector):
    def __init__(
        self,
        weight: float = 0.20,
        window_size: int = 100,
        stride: int = 50,
        cv_threshold: float = 0.2,
    ):
        self._weight = weight
        self._window_size = window_size
        self._stride = stride
        self._cv_threshold = cv_threshold

    @property
    def name(self) -> str:
        return "burstiness"

    @property
    def required_scorers(self) -> list[str]:
        return []

    @property
    def weight(self) -> float:
        return self._weight

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        sentences = self._split_into_sentences(text)

        if len(sentences) < 2:
            return DetectorResult(
                detector_name=self.name,
                score=0.5,
                confidence=0.0,
                raw_values={"sentence_count": len(sentences)},
            )

        sentence_lengths = [len(s.split()) for s in sentences]
        lengths_array = np.array(sentence_lengths)

        mean_length = np.mean(lengths_array)
        std_length = np.std(lengths_array)

        cv = std_length / mean_length if mean_length > 0 else 0

        mattr = self._compute_mattr(text)

        burstiness_score = self._calculate_burstiness_score(cv, mattr)

        return DetectorResult(
            detector_name=self.name,
            score=float(burstiness_score),
            confidence=0.6,
            raw_values={
                "sentence_count": len(sentences),
                "mean_sentence_length": float(mean_length),
                "std_sentence_length": float(std_length),
                "cv": float(cv),
                "mattr": float(mattr),
            },
        )

    def _split_into_sentences(self, text: str) -> list[str]:
        sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
        return sentences

    def _compute_mattr(self, text: str) -> float:
        words = text.lower().split()
        if len(words) < 2:
            return 0.0

        window_size = max(50, len(words) // 10)

        ttr_values = []
        for i in range(0, len(words) - window_size + 1, self._stride):
            window = words[i : i + window_size]
            if len(window) > 0:
                unique = len(set(window))
                ttr = unique / len(window)
                ttr_values.append(ttr)

        if not ttr_values:
            unique = len(set(words))
            return unique / len(words) if words else 0.0

        return float(np.mean(ttr_values))

    def _calculate_burstiness_score(self, cv: float, mattr: float) -> float:
        cv_score = min(cv / 0.5, 1.0) if cv < 0.5 else 1.0

        mattr_score = mattr * 2 if mattr < 0.5 else 1.0

        human_score = cv_score * 0.7 + mattr_score * 0.3

        ai_score = 1.0 - human_score

        return ai_score
