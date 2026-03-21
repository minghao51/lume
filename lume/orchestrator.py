# lume/orchestrator.py
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from lume.base import BaseDetector, BaseScorer
from lume.schemas import LumeResult, Classification, ConfidenceInterval, DetectorResult

class LumeOrchestrator:
    def __init__(
        self,
        detectors: list[BaseDetector],
        scorers: dict[str, BaseScorer],
        parallel: bool = True,
    ):
        self.detectors = detectors
        self.scorers = scorers
        self.parallel = parallel

    def analyze(self, text: str) -> LumeResult:
        start_time = time.time()

        # Validate text
        if not text or len(text.strip()) < 10:
            return LumeResult(
                score=0.5,
                classification=Classification.UNCERTAIN,
                confidence_interval=ConfidenceInterval(low=0.0, high=1.0),
                detector_results=[],
                processing_time_ms=0.0,
            )

        # Run detectors
        detector_results = self._run_detectors(text)

        # Combine scores
        combined_score = self._combine_scores(detector_results)

        # Determine classification
        classification = self._classify(combined_score)

        # Compute confidence interval
        ci = self._compute_confidence_interval(detector_results)

        # Merge token heatmaps
        token_heatmap = self._merge_heatmaps(detector_results)

        processing_time = (time.time() - start_time) * 1000

        return LumeResult(
            score=combined_score,
            classification=classification,
            confidence_interval=ci,
            detector_results=detector_results,
            token_heatmap=token_heatmap,
            processing_time_ms=processing_time,
        )

    def _run_detectors(self, text: str) -> list[DetectorResult]:
        if self.parallel and len(self.detectors) > 1:
            with ThreadPoolExecutor(max_workers=len(self.detectors)) as executor:
                futures = [
                    executor.submit(d.detect, text, self.scorers)
                    for d in self.detectors
                ]
                return [f.result() for f in futures]
        else:
            return [d.detect(text, self.scorers) for d in self.detectors]

    def _combine_scores(self, results: list[DetectorResult]) -> float:
        if not results:
            return 0.5

        total_weight = sum(d.weight for d in self.detectors)
        if total_weight == 0:
            return 0.5

        weighted_sum = sum(r.score * d.weight for r, d in zip(results, self.detectors))
        return weighted_sum / total_weight

    def _classify(self, score: float) -> Classification:
        if score < 0.3:
            return Classification.HUMAN
        elif score > 0.7:
            return Classification.AI
        else:
            return Classification.UNCERTAIN

    def _compute_confidence_interval(self, results: list[DetectorResult]) -> ConfidenceInterval:
        if not results:
            return ConfidenceInterval(low=0.0, high=1.0)

        scores = [r.score for r in results]
        if len(scores) == 1:
            margin = 0.1
            return ConfidenceInterval(
                low=max(0, scores[0] - margin),
                high=min(1, scores[0] + margin),
            )

        std = np.std(scores)
        mean = np.mean(scores)
        margin = std * 1.96  # 95% CI

        return ConfidenceInterval(
            low=max(0, mean - margin),
            high=min(1, mean + margin),
        )

    def _merge_heatmaps(self, results: list[DetectorResult]) -> list | None:
        # Return first available heatmap
        for result in results:
            if result.token_heatmap:
                return result.token_heatmap
        return None
