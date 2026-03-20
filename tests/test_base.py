# tests/test_base.py
import pytest
from lume.base import BaseScorer, BaseDetector
from lume.schemas import TokenLogProbs, DetectorResult

class MockScorer(BaseScorer):
    @property
    def model_name(self) -> str:
        return "test-model"

    def compute_log_probs(self, text: str) -> list[TokenLogProbs]:
        return [TokenLogProbs(token="test", log_prob=-0.5, position=0)]

    def compute_perplexity(self, text: str) -> float:
        return 10.0

class MockDetector(BaseDetector):
    @property
    def name(self) -> str:
        return "mock_detector"

    @property
    def required_scorers(self) -> list[str]:
        return ["primary"]

    @property
    def weight(self) -> float:
        return 0.5

    def detect(self, text: str, scorers: dict) -> DetectorResult:
        return DetectorResult(
            detector_name=self.name,
            score=0.5,
            confidence=0.8,
            raw_values={}
        )

def test_base_scorer_interface():
    scorer = MockScorer()
    assert scorer.model_name == "test-model"
    probs = scorer.compute_log_probs("test")
    assert len(probs) == 1
    assert scorer.compute_perplexity("test") == 10.0

def test_base_detector_interface():
    detector = MockDetector()
    assert detector.name == "mock_detector"
    assert detector.required_scorers == ["primary"]
    assert detector.weight == 0.5

    scorers = {"primary": MockScorer()}
    result = detector.detect("test", scorers)
    assert result.detector_name == "mock_detector"
    assert result.score == 0.5

def test_cannot_instantiate_abstract_classes():
    with pytest.raises(TypeError):
        BaseScorer()
    with pytest.raises(TypeError):
        BaseDetector()
