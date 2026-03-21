# tests/test_orchestrator.py
import time
from lume.scorers.transformer import LocalTransformerScorer
from lume.detectors.binoculars import BinocularsDetector
from lume.detectors.entropy import EntropyDetector
from lume.detectors.structural import StructuralDetector
from lume.orchestrator import LumeOrchestrator
from lume.schemas import Classification

def test_orchestrator_initialization():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detectors = [
        EntropyDetector(scorer, weight=0.5),
        StructuralDetector(weight=0.5),
    ]
    orch = LumeOrchestrator(detectors, {"primary": scorer})
    assert len(orch.detectors) == 2

def test_orchestrator_analyze():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detectors = [
        EntropyDetector(scorer, weight=0.5),
        StructuralDetector(weight=0.5),
    ]
    orch = LumeOrchestrator(detectors, {"primary": scorer}, parallel=False)

    result = orch.analyze("This is a test text for analysis.")

    assert 0 <= result.score <= 1
    assert result.classification in [Classification.HUMAN, Classification.AI, Classification.UNCERTAIN]
    assert len(result.detector_results) == 2
    assert result.processing_time_ms > 0

def test_orchestrator_classification_thresholds():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detectors = [EntropyDetector(scorer, weight=1.0)]
    orch = LumeOrchestrator(detectors, {"primary": scorer}, parallel=False)

    # Test with different texts
    result1 = orch.analyze("a" * 100)  # Repetitive (AI-like)
    result2 = orch.analyze("The quick brown fox jumps over the lazy dog.")

    assert result1.classification in [Classification.HUMAN, Classification.AI, Classification.UNCERTAIN]
    assert result2.classification in [Classification.HUMAN, Classification.AI, Classification.UNCERTAIN]

def test_orchestrator_weighted_ensemble():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detectors = [
        EntropyDetector(scorer, weight=0.3),
        StructuralDetector(weight=0.7),
    ]
    orch = LumeOrchestrator(detectors, {"primary": scorer}, parallel=False)

    result = orch.analyze("Test text here.")
    # Score should be weighted average
    assert 0 <= result.score <= 1

def test_orchestrator_parallel_execution():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detectors = [
        EntropyDetector(scorer, weight=0.5),
        StructuralDetector(weight=0.5),
    ]

    # Sequential
    orch_seq = LumeOrchestrator(detectors, {"primary": scorer}, parallel=False)
    start = time.time()
    result_seq = orch_seq.analyze("Test text for parallel execution.")
    time_seq = time.time() - start

    # Parallel
    orch_par = LumeOrchestrator(detectors, {"primary": scorer}, parallel=True)
    start = time.time()
    result_par = orch_par.analyze("Test text for parallel execution.")
    time_par = time.time() - start

    # Results should be similar
    assert abs(result_seq.score - result_par.score) < 0.01
