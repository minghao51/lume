# lume/config.py
import sys

if sys.version_info < (3, 11):
    import tomli as tomllib
else:
    import tomllib

from pathlib import Path
from lume.scorers.transformer import LocalTransformerScorer
from lume.detectors.binoculars import BinocularsDetector
from lume.detectors.entropy import EntropyDetector
from lume.detectors.structural import StructuralDetector
from typing import Any


def load_config(config_path: str | None = None) -> dict[str, Any]:
    """Load config from file, merge with defaults."""
    # Load default.toml
    default_path = Path(__file__).parent.parent / "default.toml"
    with open(default_path, "rb") as f:
        default_config = tomllib.load(f)

    # Override with user config if provided
    if config_path:
        with open(config_path, "rb") as f:
            user_config = tomllib.load(f)
        default_config = _deep_merge(default_config, user_config)

    return default_config


def _deep_merge(base: dict, override: dict) -> dict:
    """Deep merge two dicts."""
    result = base.copy()
    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def create_scorers_from_config(config: dict[str, Any]) -> dict[str, LocalTransformerScorer]:
    """Instantiate scorers from config."""
    scorers = {}
    for name, scorer_config in config["scorers"].items():
        scorers[name] = LocalTransformerScorer(
            model_path=scorer_config["model_path"],
            device=scorer_config.get("device", "auto"),
            precision=scorer_config.get("precision", "fp16"),
        )
    return scorers


def create_detectors_from_config(
    config: dict[str, Any],
    scorers: dict[str, LocalTransformerScorer],
) -> list:
    """Instantiate detectors from config."""
    detectors = []

    if config["detectors"]["binoculars"]["enabled"]:
        detectors.append(
            BinocularsDetector(
                primary_scorer=scorers["primary"],
                observer_scorer=scorers["observer"],
                weight=config["detectors"]["binoculars"]["weight"],
            )
        )

    if config["detectors"]["entropy"]["enabled"]:
        detectors.append(
            EntropyDetector(
                scorer=scorers["primary"],
                weight=config["detectors"]["entropy"]["weight"],
            )
        )

    if config["detectors"]["structural"]["enabled"]:
        detectors.append(
            StructuralDetector(
                weight=config["detectors"]["structural"]["weight"],
            )
        )

    return detectors
