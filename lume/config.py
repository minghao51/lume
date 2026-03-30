# lume/config.py
import sys

if sys.version_info < (3, 11):
    import tomli as tomllib
else:
    import tomllib

from pathlib import Path
from collections.abc import Mapping
from lume.base import BaseScorer
from lume.scorers.transformer import LocalTransformerScorer
from lume.detectors.binoculars import BinocularsDetector
from lume.detectors.entropy import EntropyDetector
from lume.detectors.structural import StructuralDetector
from lume.detectors.perplexity import PerplexityDetector
from lume.detectors.burstiness import BurstinessDetector
from typing import Any

# Map of detector names to their required scorer names
DETECTOR_SCORER_REQUIREMENTS = {
    "binoculars": ["primary", "observer"],
    "entropy": ["primary"],
    "perplexity": ["primary"],
    "structural": [],  # No scorers needed
    "burstiness": [],  # No scorers needed
}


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

    # Validate the merged config
    errors = validate_config(default_config)
    if errors:
        error_msg = "Configuration errors:\n" + "\n".join(f"  - {e}" for e in errors)
        raise ValueError(error_msg)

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


def validate_config(config: dict[str, Any]) -> list[str]:
    """Validate configuration and return list of error messages.

    Returns empty list if config is valid, otherwise returns list of error messages.
    """
    errors = []

    # Check required top-level sections
    required_sections = ["detectors", "scorers"]
    for section in required_sections:
        if section not in config:
            errors.append(f"Missing required section: [{section}]")

    if "detectors" not in config:
        return errors  # Can't continue without detectors section

    # Validate enabled detectors
    detectors_config = config["detectors"]
    for detector_name, detector_config in detectors_config.items():
        if not detector_config.get("enabled", False):
            continue  # Skip disabled detectors

        # Check weight is positive
        weight = detector_config.get("weight", 0)
        if weight <= 0:
            errors.append(f"Detector '{detector_name}' has invalid weight: {weight} (must be > 0)")

        # Check referenced scorers exist
        required_scorers = DETECTOR_SCORER_REQUIREMENTS.get(detector_name, []).copy()

        # Handle binoculars custom scorer references
        if detector_name == "binoculars":
            primary_scorer = detector_config.get("primary_scorer", "primary")
            observer_scorer = detector_config.get("observer_scorer", "observer")
            required_scorers = [primary_scorer, observer_scorer]

        for scorer_name in required_scorers:
            if scorer_name not in config.get("scorers", {}):
                errors.append(
                    f"Detector '{detector_name}' requires scorer '{scorer_name}' which is not defined"
                )

    return errors


def create_scorers_from_config(config: dict[str, Any]) -> dict[str, LocalTransformerScorer]:
    """Instantiate scorers from config.

    Only creates scorers that are:
    1. Referenced by enabled detectors
    2. Have valid HuggingFace model IDs (not local paths or GGUF files)
    """
    # First, collect which scorers are needed based on enabled detectors
    needed_scorers = set()
    detectors_config = config.get("detectors", {})

    for detector_name, required_scorers in DETECTOR_SCORER_REQUIREMENTS.items():
        if detector_name in detectors_config and detectors_config[detector_name].get(
            "enabled", False
        ):
            needed_scorers.update(required_scorers)

            # Handle binoculars custom scorer names
            if detector_name == "binoculars":
                primary_scorer = detectors_config[detector_name].get("primary_scorer", "primary")
                observer_scorer = detectors_config[detector_name].get("observer_scorer", "observer")
                needed_scorers.add(primary_scorer)
                needed_scorers.add(observer_scorer)

    # Now create only the needed scorers
    scorers = {}
    for name in needed_scorers:
        if name not in config["scorers"]:
            continue

        scorer_config = config["scorers"][name]
        model_path = scorer_config["model_path"]

        # Skip quantized/GGUF models (not supported by LocalTransformerScorer)
        if model_path.endswith(".gguf") or model_path.startswith("models/"):
            continue

        scorers[name] = LocalTransformerScorer(
            model_path=model_path,
            device=scorer_config.get("device", "auto"),
            precision=scorer_config.get("precision", "fp16"),
        )

    return scorers


def create_detectors_from_config(
    config: dict[str, Any],
    scorers: Mapping[str, BaseScorer],
) -> list[
    BinocularsDetector
    | EntropyDetector
    | StructuralDetector
    | PerplexityDetector
    | BurstinessDetector
]:
    """Instantiate detectors from config."""
    detectors: list[
        BinocularsDetector
        | EntropyDetector
        | StructuralDetector
        | PerplexityDetector
        | BurstinessDetector
    ] = []

    if "binoculars" in config["detectors"] and config["detectors"]["binoculars"].get(
        "enabled", False
    ):
        mode = config["detectors"]["binoculars"].get("mode", "strict")
        threshold = config["detectors"]["binoculars"].get(f"{mode}_threshold", 0.85)
        detectors.append(
            BinocularsDetector(
                primary_scorer=scorers["primary"],
                observer_scorer=scorers["observer"],
                weight=config["detectors"]["binoculars"]["weight"],
                threshold=threshold,
                mode=mode,
            )
        )

    if "entropy" in config["detectors"] and config["detectors"]["entropy"].get("enabled", False):
        detectors.append(
            EntropyDetector(
                scorer=scorers["primary"],
                weight=config["detectors"]["entropy"]["weight"],
            )
        )

    if "structural" in config["detectors"] and config["detectors"]["structural"].get(
        "enabled", False
    ):
        detectors.append(
            StructuralDetector(
                weight=config["detectors"]["structural"]["weight"],
            )
        )

    if "perplexity" in config["detectors"] and config["detectors"]["perplexity"]["enabled"]:
        detectors.append(
            PerplexityDetector(
                scorer=scorers["primary"],
                weight=config["detectors"]["perplexity"]["weight"],
                threshold=config["detectors"]["perplexity"].get("perplexity_threshold", 0.0),
                auto_calibrate=config["detectors"]["perplexity"].get("auto_calibrate", False),
            )
        )

    if "burstiness" in config["detectors"] and config["detectors"]["burstiness"]["enabled"]:
        detectors.append(
            BurstinessDetector(
                weight=config["detectors"]["burstiness"]["weight"],
                window_size=config["detectors"]["burstiness"].get("window_size", 100),
                stride=config["detectors"]["burstiness"].get("stride", 50),
                cv_threshold=config["detectors"]["burstiness"].get("cv_threshold", 0.2),
            )
        )

    return detectors
