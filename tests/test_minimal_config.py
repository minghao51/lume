# tests/test_minimal_config.py
"""Tests for minimal configuration (fast testing, CI/CD)"""

from lume import LumeOrchestrator
from lume.config import load_config


def test_minimal_config_loads():
    """Test that minimal.toml can be loaded without errors."""
    orch = LumeOrchestrator.from_config("minimal.toml")
    assert orch is not None

    # Use config-based assertions instead of hard-coded counts
    config = load_config("minimal.toml")
    enabled_detectors = [
        name for name, det_config in config["detectors"].items() if det_config.get("enabled", False)
    ]
    assert len(orch.detectors) == len(enabled_detectors)

    # Verify detector names match
    detector_names = {d.name for d in orch.detectors}
    assert detector_names == set(enabled_detectors)

    # Verify required scorers are present
    assert "primary" in orch.scorers
    assert "observer" in orch.scorers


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
