# lume/detectors/__init__.py
from lume.detectors.binoculars import BinocularsDetector
from lume.detectors.entropy import EntropyDetector
from lume.detectors.structural import StructuralDetector
from lume.detectors.perplexity import PerplexityDetector
from lume.detectors.burstiness import BurstinessDetector

__all__ = [
    "BinocularsDetector",
    "EntropyDetector",
    "StructuralDetector",
    "PerplexityDetector",
    "BurstinessDetector",
]
