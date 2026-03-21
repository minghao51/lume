# lume/detectors/structural.py
import re
import numpy as np
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult

class StructuralDetector(BaseDetector):
    def __init__(self, weight: float = 0.25):
        self._weight = weight

    @property
    def name(self) -> str:
        return "structural"

    @property
    def required_scorers(self) -> list[str]:
        return []  # No model required

    @property
    def weight(self) -> float:
        return self._weight

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        # Split into sentences
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        sentence_count = len(sentences)

        if sentence_count == 0:
            return DetectorResult(
                detector_name=self.name,
                score=0.5,
                confidence=0.0,
                raw_values={},
            )

        # Calculate sentence lengths
        sentence_lengths = [len(s.split()) for s in sentences]
        avg_length = np.mean(sentence_lengths)
        length_variance = np.var(sentence_lengths) if len(sentence_lengths) > 1 else 0

        # Calculate vocabulary richness (Type-Token Ratio)
        words = text.lower().split()
        unique_words = set(words)
        ttr = len(unique_words) / len(words) if words else 0

        # AI text: uniform lengths, low variance
        # Human text: variable lengths, higher variance
        # Normalize variance (0-10 range expected)
        variance_score = min(length_variance / 10.0, 1.0)

        # TTR: higher = more human-like
        ttr_score = ttr  # Already 0-1

        # Combine (higher = more human-like)
        human_score = (variance_score * 0.6 + ttr_score * 0.4)

        # Invert for AI score
        ai_score = 1.0 - human_score

        return DetectorResult(
            detector_name=self.name,
            score=float(ai_score),
            confidence=0.6,
            raw_values={
                "sentence_count": sentence_count,
                "avg_sentence_length": float(avg_length),
                "length_variance": float(length_variance),
                "ttr": float(ttr),
            },
        )
