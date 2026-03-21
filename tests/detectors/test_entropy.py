# tests/detectors/test_entropy.py
from lume.scorers.transformer import LocalTransformerScorer
from lume.detectors.entropy import EntropyDetector


def test_entropy_detector_properties():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detector = EntropyDetector(scorer, weight=0.35)

    assert detector.name == "entropy"
    assert detector.required_scorers == ["primary"]
    assert detector.weight == 0.35


def test_entropy_detector_detect():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detector = EntropyDetector(scorer, weight=0.35)

    scorers = {"primary": scorer}
    result = detector.detect("This is a test text.", scorers)

    assert result.detector_name == "entropy"
    assert 0 <= result.score <= 1
    assert "avg_entropy" in result.raw_values
    assert result.token_heatmap is not None
    assert len(result.token_heatmap) > 0


def test_entropy_detector_returns_token_heatmap():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detector = EntropyDetector(scorer, weight=0.35)

    scorers = {"primary": scorer}
    result = detector.detect("Hello world test", scorers)

    # Each token should have entropy info
    assert all(hasattr(t, "token") for t in result.token_heatmap)
    assert all(hasattr(t, "log_prob") for t in result.token_heatmap)
