# tests/detectors/test_binoculars.py
from lume.scorers.transformer import LocalTransformerScorer
from lume.detectors.binoculars import BinocularsDetector


def test_binoculars_detector_properties():
    primary = LocalTransformerScorer("gpt2", device="cpu")
    observer = LocalTransformerScorer("gpt2", device="cpu")  # Same model for test
    detector = BinocularsDetector(primary, observer, weight=0.4)

    assert detector.name == "binoculars"
    assert detector.required_scorers == ["primary", "observer"]
    assert detector.weight == 0.4


def test_binoculars_detector_detect():
    primary = LocalTransformerScorer("gpt2", device="cpu")
    observer = LocalTransformerScorer("gpt2", device="cpu")
    detector = BinocularsDetector(primary, observer, weight=0.4)

    scorers = {"primary": primary, "observer": observer}
    result = detector.detect("This is a test text.", scorers)

    assert result.detector_name == "binoculars"
    assert 0 <= result.score <= 1
    assert "primary_perplexity" in result.raw_values
    assert "observer_perplexity" in result.raw_values
