# lume/detectors/binoculars.py
import numpy as np
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult

# Constants for Binoculars algorithm
# Steepness controls how sharply the sigmoid transitions around ratio=1.0
# Higher values = more binary classification, lower = more gradual
SIGMOID_STEEPNESS = 10.0

# Fixed confidence for Binoculars detector
# In future, this could be dynamic based on how extreme the ratio is
DEFAULT_CONFIDENCE = 0.8


class BinocularsDetector(BaseDetector):
    def __init__(
        self,
        primary_scorer: BaseScorer,
        observer_scorer: BaseScorer,
        weight: float = 0.4,
    ):
        self._primary = primary_scorer
        self._observer = observer_scorer
        self._weight = weight

    @property
    def name(self) -> str:
        return "binoculars"

    @property
    def required_scorers(self) -> list[str]:
        return ["primary", "observer"]

    @property
    def weight(self) -> float:
        return self._weight

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        primary = scorers["primary"]
        observer = scorers["observer"]

        primary_ppl = primary.compute_perplexity(text)
        observer_ppl = observer.compute_perplexity(text)

        # Binoculars algorithm: compares perplexity across two different models
        # AI text → similar perplexity (ratio ≈ 1.0) → high score
        # Human text → divergent perplexity (ratio far from 1.0) → low score
        ratio = observer_ppl / primary_ppl if primary_ppl > 0 else 1.0

        # Convert ratio to 0-1 score using sigmoid
        # When ratio = 1.0 (similar perplexities = AI): score approaches 1.0
        # When ratio deviates from 1.0 (divergent = human): score approaches 0.0
        # Formula: score = exp(-steepness * |ratio - 1.0|)
        # This gives high score for ratios near 1.0, low score otherwise
        distance_from_unity = abs(ratio - 1.0)
        score = np.exp(-SIGMOID_STEEPNESS * distance_from_unity)

        return DetectorResult(
            detector_name=self.name,
            score=float(score),
            confidence=DEFAULT_CONFIDENCE,
            raw_values={
                "primary_perplexity": primary_ppl,
                "observer_perplexity": observer_ppl,
                "ratio": ratio,
            },
        )
