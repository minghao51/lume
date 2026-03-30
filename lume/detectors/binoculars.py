# lume/detectors/binoculars.py
import numpy as np
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult

# Pre-calibrated thresholds per original Binoculars paper
BINOCULAR_THRESHOLDS = {
    "strict": 0.85,
    "balanced": 0.87,
    "lenient": 0.90,
}

DEFAULT_THRESHOLD = 0.85
DEFAULT_MODE = "strict"


class BinocularsDetector(BaseDetector):
    def __init__(
        self,
        primary_scorer: BaseScorer,
        observer_scorer: BaseScorer,
        weight: float = 0.35,
        threshold: float = DEFAULT_THRESHOLD,
        mode: str = DEFAULT_MODE,
    ):
        self._primary = primary_scorer
        self._observer = observer_scorer
        self._weight = weight
        self._threshold = threshold
        self._mode = mode

    @property
    def name(self) -> str:
        return "binoculars"

    @property
    def required_scorers(self) -> list[str]:
        return ["primary", "observer"]

    @property
    def weight(self) -> float:
        return self._weight

    @property
    def threshold(self) -> float:
        return self._threshold

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        primary = scorers["primary"]
        observer = scorers["observer"]

        primary_ppl = primary.compute_perplexity(text)
        observer_ppl = observer.compute_perplexity(text)

        ratio = observer_ppl / primary_ppl if primary_ppl > 0 else 1.0

        distance_from_unity = abs(ratio - 1.0)
        distance_score = np.exp(-10.0 * distance_from_unity)

        below_threshold = ratio > (1.0 - self._threshold)
        confidence = min(abs(ratio - 1.0) * 2, 1.0)

        ai_score = distance_score if below_threshold else 1.0 - distance_score

        return DetectorResult(
            detector_name=self.name,
            score=float(ai_score),
            confidence=float(confidence),
            raw_values={
                "primary_perplexity": primary_ppl,
                "observer_perplexity": observer_ppl,
                "ratio": ratio,
                "threshold": self._threshold,
                "mode": self._mode,
            },
        )

    def detect_with_threshold(
        self, text: str, scorers: dict[str, BaseScorer], threshold: float
    ) -> DetectorResult:
        primary = scorers["primary"]
        observer = scorers["observer"]

        primary_ppl = primary.compute_perplexity(text)
        observer_ppl = observer.compute_perplexity(text)

        ratio = observer_ppl / primary_ppl if primary_ppl > 0 else 1.0

        distance_from_unity = abs(ratio - 1.0)
        distance_score = np.exp(-10.0 * distance_from_unity)

        below_threshold = ratio > (1.0 - threshold)
        confidence = min(abs(ratio - 1.0) * 2, 1.0)

        ai_score = distance_score if below_threshold else 1.0 - distance_score

        return DetectorResult(
            detector_name=self.name,
            score=float(ai_score),
            confidence=float(confidence),
            raw_values={
                "primary_perplexity": primary_ppl,
                "observer_perplexity": observer_ppl,
                "ratio": ratio,
                "threshold": threshold,
                "mode": "runtime_override",
            },
        )
