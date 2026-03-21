# tests/detectors/test_structural.py
from lume.detectors.structural import StructuralDetector


def test_structural_detector_properties():
    detector = StructuralDetector(weight=0.25)

    assert detector.name == "structural"
    assert detector.required_scorers == []
    assert detector.weight == 0.25


def test_structural_detector_detect():
    detector = StructuralDetector(weight=0.25)

    result = detector.detect("This is a test. It has multiple sentences!", {})

    assert result.detector_name == "structural"
    assert 0 <= result.score <= 1
    assert "sentence_count" in result.raw_values
    assert "avg_sentence_length" in result.raw_values


def test_structural_detector_no_scorer_needed():
    detector = StructuralDetector()

    # Should work without any scorers
    result = detector.detect("Simple text.", {})
    assert result.score >= 0
