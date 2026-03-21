# tests/test_config.py
from lume.config import load_config, create_scorers_from_config, create_detectors_from_config
from lume.scorers.transformer import LocalTransformerScorer
from lume.detectors.binoculars import BinocularsDetector
from lume.detectors.entropy import EntropyDetector
from lume.detectors.structural import StructuralDetector


def test_load_default_config():
    config = load_config()
    assert "orchestrator" in config
    assert "scorers" in config
    assert "detectors" in config
    assert config["detectors"]["binoculars"]["enabled"] is True


def test_create_scorers_from_config():
    config = {
        "scorers": {
            "primary": {
                "model_path": "gpt2",
                "device": "cpu",
                "precision": "fp32",
            },
            "observer": {
                "model_path": "gpt2",
                "device": "cpu",
                "precision": "fp32",
            },
        },
        "detectors": {
            "binoculars": {
                "enabled": True,
                "weight": 0.4,
                "primary_scorer": "primary",
                "observer_scorer": "observer",
            },
            "entropy": {
                "enabled": True,
                "weight": 0.3,
            },
        },
    }
    scorers = create_scorers_from_config(config)

    assert "primary" in scorers
    assert "observer" in scorers
    assert isinstance(scorers["primary"], LocalTransformerScorer)


def test_create_detectors_from_config():
    config = {
        "detectors": {
            "binoculars": {
                "enabled": True,
                "weight": 0.4,
            },
            "entropy": {
                "enabled": True,
                "weight": 0.35,
            },
            "structural": {
                "enabled": True,
                "weight": 0.25,
            },
        }
    }
    # Create mock scorers for testing
    from unittest.mock import Mock

    scorers = {
        "primary": Mock(spec=LocalTransformerScorer),
        "observer": Mock(spec=LocalTransformerScorer),
    }

    detectors = create_detectors_from_config(config, scorers)

    assert len(detectors) == 3
    assert isinstance(detectors[0], BinocularsDetector)
    assert isinstance(detectors[1], EntropyDetector)
    assert isinstance(detectors[2], StructuralDetector)
