# tests/test_schemas.py
from lume.schemas import (
    TokenLogProbs,
    DetectorResult,
    Classification,
    ConfidenceInterval,
    LumeResult,
)


def test_token_log_probs():
    token = TokenLogProbs(token="hello", log_prob=-0.5, position=0)
    assert token.token == "hello"
    assert token.log_prob == -0.5
    assert token.position == 0


def test_detector_result():
    result = DetectorResult(
        detector_name="test", score=0.8, confidence=0.9, raw_values={"perplexity": 15.0}
    )
    assert result.detector_name == "test"
    assert result.score == 0.8
    assert result.raw_values == {"perplexity": 15.0}


def test_classification_enum():
    assert Classification.HUMAN.value == "human"
    assert Classification.AI.value == "ai"
    assert Classification.UNCERTAIN.value == "uncertain"


def test_confidence_interval():
    ci = ConfidenceInterval(low=0.7, high=0.9)
    assert ci.low == 0.7
    assert ci.high == 0.9


def test_lume_result():
    result = LumeResult(
        score=0.75,
        classification=Classification.AI,
        confidence_interval=ConfidenceInterval(low=0.7, high=0.8),
        detector_results=[],
        processing_time_ms=100.0,
    )
    assert result.score == 0.75
    assert result.classification == Classification.AI
