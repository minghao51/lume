# lume/detectors/perplexity.py
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult


class PerplexityDetector(BaseDetector):
    def __init__(
        self,
        scorer: BaseScorer,
        weight: float = 0.25,
        threshold: float = 0.0,
        auto_calibrate: bool = False,
    ):
        self._scorer = scorer
        self._weight = weight
        self._threshold = threshold
        self._auto_calibrate = auto_calibrate

    @property
    def name(self) -> str:
        return "perplexity"

    @property
    def required_scorers(self) -> list[str]:
        return ["primary"]

    @property
    def weight(self) -> float:
        return self._weight

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        scorer = scorers["primary"]
        ppl = scorer.compute_perplexity(text)

        if ppl <= 0:
            return DetectorResult(
                detector_name=self.name,
                score=0.5,
                confidence=0.0,
                raw_values={"perplexity": ppl},
            )

        normalized = 1.0 - min(float(ppl) / 100.0, 1.0)

        confidence = 0.7 if ppl < 100 else 0.5

        return DetectorResult(
            detector_name=self.name,
            score=float(normalized),
            confidence=confidence,
            raw_values={
                "perplexity": float(ppl),
            },
        )

    def detect_with_threshold(
        self, text: str, scorers: dict[str, BaseScorer], threshold: float
    ) -> DetectorResult:
        scorer = scorers["primary"]
        ppl = scorer.compute_perplexity(text)

        if ppl <= 0:
            return DetectorResult(
                detector_name=self.name,
                score=0.5,
                confidence=0.0,
                raw_values={"perplexity": ppl, "threshold": threshold},
            )

        below_threshold = ppl < threshold
        distance = abs(threshold - ppl) / threshold if threshold > 0 else 0.5

        score = 1.0 if below_threshold else 0.0
        confidence = min(distance, 1.0)

        return DetectorResult(
            detector_name=self.name,
            score=float(score),
            confidence=float(confidence),
            raw_values={
                "perplexity": float(ppl),
                "threshold": threshold,
                "below_threshold": below_threshold,
            },
        )
