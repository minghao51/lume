# lume/orchestrator.py
import time
from collections.abc import Mapping, Sequence
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from lume.base import BaseDetector, BaseScorer
from lume.schemas import (
    LumeResult,
    Classification,
    ConfidenceInterval,
    DetectorResult,
    TokenLogProbs,
)
from lume.config import load_config, create_scorers_from_config, create_detectors_from_config


class LumeOrchestrator:
    HUMAN_THRESHOLD = 0.3
    AI_THRESHOLD = 0.7
    CONFIDENCE_INTERVAL_MARGIN = 1.96
    SINGLE_DETECTOR_MARGIN = 0.1

    def __init__(
        self,
        detectors: Sequence[BaseDetector],
        scorers: Mapping[str, BaseScorer],
        parallel: bool = True,
    ):
        self.detectors = list(detectors)
        self.scorers = dict(scorers)
        self.parallel = parallel

    @classmethod
    def from_config(
        cls, config_path: str | None = None, parallel: bool = True
    ) -> "LumeOrchestrator":
        config = load_config(config_path)
        scorers = create_scorers_from_config(config)
        detectors = create_detectors_from_config(config, scorers)
        return cls(detectors=detectors, scorers=scorers, parallel=parallel)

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
                futures = [executor.submit(d.detect, text, self.scorers) for d in self.detectors]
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
        if score < self.HUMAN_THRESHOLD:
            return Classification.HUMAN
        elif score > self.AI_THRESHOLD:
            return Classification.AI
        else:
            return Classification.UNCERTAIN

    def _compute_confidence_interval(self, results: list[DetectorResult]) -> ConfidenceInterval:
        if not results:
            return ConfidenceInterval(low=0.0, high=1.0)

        scores = [r.score for r in results]
        if len(scores) == 1:
            margin = self.SINGLE_DETECTOR_MARGIN
            return ConfidenceInterval(
                low=max(0, scores[0] - margin),
                high=min(1, scores[0] + margin),
            )

        std = np.std(scores)
        mean = float(np.mean(scores))
        margin = float(std * self.CONFIDENCE_INTERVAL_MARGIN)  # 95% CI

        return ConfidenceInterval(
            low=float(max(0.0, mean - margin)),
            high=float(min(1.0, mean + margin)),
        )

    def _merge_heatmaps(self, results: list[DetectorResult]) -> list[TokenLogProbs] | None:
        # Return first available heatmap
        for result in results:
            if result.token_heatmap:
                return result.token_heatmap
        return None
