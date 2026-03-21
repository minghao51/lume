# tests/test_minimal_config.py
"""Tests for minimal configuration (fast testing, CI/CD)"""

from lume import LumeOrchestrator


def test_minimal_config_loads():
    """Test that minimal.toml can be loaded without errors."""
    orch = LumeOrchestrator.from_config("minimal.toml")
    assert orch is not None
    assert len(orch.detectors) == 3  # binoculars, entropy, structural
    assert len(orch.scorers) == 2  # primary, observer


def test_minimal_config_analyze():
    """Test that minimal.toml can analyze text."""
    orch = LumeOrchestrator.from_config("minimal.toml")
    text = "The quick brown fox jumps over the lazy dog."
    result = orch.analyze(text)
    assert result is not None
    assert 0.0 <= result.score <= 1.0
    assert result.classification is not None


def test_minimal_config_fast():
    """Test that minimal config is fast enough for CI/CD."""
    import time

    orch = LumeOrchestrator.from_config("minimal.toml")
    text = "This is a simple test sentence."
    start = time.time()
    result = orch.analyze(text)
    elapsed = time.time() - start
    assert result is not None
    # Should complete in under 10 seconds on CPU
    assert elapsed < 10.0, f"Analysis took {elapsed:.2f}s, expected < 10s"
