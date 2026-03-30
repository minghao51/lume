# lume/detectors/entropy.py
import numpy as np
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult


class EntropyDetector(BaseDetector):
    def __init__(self, scorer: BaseScorer, weight: float = 0.35):
        self._scorer = scorer
        self._weight = weight

    @property
    def name(self) -> str:
        return "entropy"

    @property
    def required_scorers(self) -> list[str]:
        return ["primary"]

    @property
    def weight(self) -> float:
        return self._weight

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        scorer = scorers["primary"]
        token_probs = scorer.compute_log_probs(text)

        if not token_probs:
            return DetectorResult(
                detector_name=self.name,
                score=0.5,
                confidence=0.0,
                raw_values={},
            )

        # Lower log prob magnitude = more predictable (AI-like)
        # Higher log prob magnitude = more surprising (human-like)
        avg_log_prob = np.mean([abs(p.log_prob) for p in token_probs])

        # Normalize: low avg_log_prob → high AI score
        # Typical range: 0.5 to 5.0
        normalized = 1.0 - min(float(avg_log_prob) / 5.0, 1.0)

        return DetectorResult(
            detector_name=self.name,
            score=float(normalized),
            confidence=0.7,
            raw_values={
                "avg_entropy": float(avg_log_prob),
                "token_count": len(token_probs),
            },
            token_heatmap=token_probs,
        )
