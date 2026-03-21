# tests/test_integration.py
from lume import LumeOrchestrator, Classification

def test_full_pipeline_with_config():
    """Test complete pipeline using config."""
    # Note: This test uses gpt2 for speed, not production models
    # In production, users would use larger models
    orchestrator = LumeOrchestrator.from_config()  # Uses default.toml

    # For testing, override with gpt2 to avoid long downloads
    from lume.scorers.transformer import LocalTransformerScorer
    from lume.detectors.entropy import EntropyDetector
    from lume.detectors.structural import StructuralDetector

    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detectors = [
        EntropyDetector(scorer, weight=0.6),
        StructuralDetector(weight=0.4),
    ]
    orch = LumeOrchestrator(detectors, {"primary": scorer}, parallel=False)

    # Test with sample text
    text = """
    The emergence of large language models has fundamentally transformed how we
    interact with technology. These sophisticated neural networks can generate
    coherent and contextually appropriate responses across diverse domains.
    """

    result = orch.analyze(text)

    # Validate result structure
    assert 0 <= result.score <= 1
    assert result.classification in [Classification.HUMAN, Classification.AI, Classification.UNCERTAIN]
    assert result.confidence_interval.low <= result.score <= result.confidence_interval.high
    assert len(result.detector_results) == 2
    assert result.processing_time_ms > 0

    # Check detector results
    for dr in result.detector_results:
        assert 0 <= dr.score <= 1
        assert dr.detector_name in ["entropy", "structural"]
        assert dr.confidence > 0

def test_manual_instantiation():
    """Test manual component instantiation."""
    from lume import LumeOrchestrator
    from lume.scorers import LocalTransformerScorer
    from lume.detectors import BinocularsDetector, EntropyDetector, StructuralDetector

    # Create scorers
    primary = LocalTransformerScorer("gpt2", device="cpu")
    observer = LocalTransformerScorer("gpt2", device="cpu")

    # Create detectors
    detectors = [
        BinocularsDetector(primary, observer, weight=0.4),
        EntropyDetector(primary, weight=0.35),
        StructuralDetector(weight=0.25),
    ]

    # Create orchestrator
    orch = LumeOrchestrator(
        detectors=detectors,
        scorers={"primary": primary, "observer": observer},
        parallel=False
    )

    result = orch.analyze("This is a test of the manual instantiation path.")

    assert 0 <= result.score <= 1
    assert len(result.detector_results) == 3
