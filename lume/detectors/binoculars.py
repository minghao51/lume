# lume/detectors/binoculars.py
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult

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

        # Binoculars formula: lower ratio = more AI-like
        # Similar perplexity → AI, divergent → human
        ratio = observer_ppl / primary_ppl if primary_ppl > 0 else 1.0

        # Convert to 0-1 score (1 = AI, 0 = human)
        # Use sigmoid for smooth mapping
        import numpy as np
        # Invert: low ratio (AI) → high score
        score = 1.0 / (1.0 + np.exp(10.0 * (ratio - 1.0)))

        return DetectorResult(
            detector_name=self.name,
            score=float(score),
            confidence=0.8,  # Fixed for now
            raw_values={
                "primary_perplexity": primary_ppl,
                "observer_perplexity": observer_ppl,
                "ratio": ratio,
            },
        )
