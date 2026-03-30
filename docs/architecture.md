# Lume Architecture

## Core Concepts

### Scorers
Scorers are model wrappers that compute log-probabilities for text. They represent the "model" layer of Lume.

**BaseScorer Interface:**
- `compute_log_probs(text)` - Returns token-level log probabilities
- `compute_perplexity(text)` - Returns a single perplexity score

**Implementations:**
- `LocalTransformerScorer` - Loads HuggingFace models locally

### Detectors
Detectors implement detection strategies using scorers. They represent the "logic" layer.

**BaseDetector Interface:**
- `detect(text, scorers)` - Returns a `DetectorResult`
- `required_scorers` - List of scorer keys needed
- `weight` - Weight in ensemble (0-1)

**Implementations:**
- `BinocularsDetector` - Cross-perplexity comparison (requires 2 scorers)
- `EntropyDetector` - Token-level entropy analysis
- `StructuralDetector` - NLP-based analysis (no model required)

### Orchestrator
The `LumeOrchestrator` coordinates multiple detectors:
1. Runs detectors in parallel or sequentially
2. Combines scores using weighted average
3. Determines classification (HUMAN/AI/UNCERTAIN)
4. Computes confidence intervals
5. Merges token heatmaps

## Data Flow

```
Text Input
    ↓
LumeOrchestrator.analyze()
    ↓
┌─────────────────────────────────┐
│  Run Detectors (parallel/seq)   │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  Detector 1          Detector 2 │
│  ├─ Binoculars       ├─ Entropy  │
│  └─ uses 2 scorers   └─ 1 scorer │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  Weighted Average Ensemble      │
└─────────────────────────────────┘
    ↓
┌─────────────────────────────────┐
│  Classification + Confidence    │
└─────────────────────────────────┘
    ↓
LumeResult
```

## Configuration

Configuration is loaded from `default.toml` with optional user overrides:

1. Scorer configuration (model paths, devices, precision)
2. Detector configuration (enabled, weights)
3. Orchestrator settings (parallel, timeouts)

## Extensibility

### Adding a New Scorer

```python
from lume.base import BaseScorer
from lume.schemas import TokenLogProbs

class MyScorer(BaseScorer):
    @property
    def model_name(self) -> str:
        return "my-scorer"

    def compute_log_probs(self, text: str) -> list[TokenLogProbs]:
        # Implementation
        pass

    def compute_perplexity(self, text: str) -> float:
        # Implementation
        pass
```

### Adding a New Detector

```python
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult

class MyDetector(BaseDetector):
    @property
    def name(self) -> str:
        return "my_detector"

    @property
    def required_scorers(self) -> list[str]:
        return ["primary"]  # or [] for no model

    @property
    def weight(self) -> float:
        return 0.5

    def detect(self, text: str, scorers: dict) -> DetectorResult:
        # Implementation
        return DetectorResult(
            detector_name=self.name,
            score=0.5,
            confidence=0.8,
            raw_values={},
        )
```
