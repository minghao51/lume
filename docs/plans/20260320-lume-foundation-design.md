# Lume Foundation Design

**Date:** 2025-03-20
**Author:** Claude + Ming Hao
**Status:** Approved

## Overview

Design document for Lume's initial foundation - a modular AI text detection library focused on learning and exploration. This foundation supports three interesting detectors: Binoculars, Entropy, and Structural.

## Goals

- Build extensible foundation for AI text detection
- Support 3 interesting detectors with different approaches
- Enable local-first detection (no data leaves user infrastructure)
- Simple, maintainable codebase (~800-1200 lines)

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    LumeOrchestrator                     │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────┐ │
│  │ Binoculars  │  │   Entropy   │  │   Structural    │ │
│  │  Detector   │  │  Detector   │  │    Detector     │ │
│  └──────┬──────┘  └──────┬──────┘  └────────┬────────┘ │
│         │                │                   │          │
│         └────────────────┼───────────────────┘          │
│                          ▼                              │
│  ┌──────────────────────────────────────────────────┐  │
│  │              Scorer Interface                     │  │
│  │  ┌─────────────────┐  ┌─────────────────┐       │  │
│  │  │     Primary     │  │    Observer     │       │  │
│  │  │  (Llama-3-8B)   │  │  (Mistral-7B)   │       │  │
│  │  └─────────────────┘  └─────────────────┘       │  │
│  └──────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────┘
```

## Project Structure

```
lume/
├── lume/
│   ├── __init__.py
│   ├── config.py              # TOML config loading
│   ├── schemas.py             # Pydantic models
│   ├── base.py                # BaseScorer, BaseDetector
│   ├── orchestrator.py        # LumeOrchestrator
│   ├── scorers/
│   │   ├── __init__.py
│   │   └── transformer.py     # LocalTransformerScorer
│   └── detectors/
│       ├── __init__.py
│       ├── binoculars.py
│       ├── entropy.py
│       └── structural.py
├── tests/
├── pyproject.toml
└── default.toml
```

## Core Components

### 1. Schemas (`schemas.py`)

Pydantic models for type safety and validation:

- `TokenLogProbs` - Token-level log probabilities
- `DetectorResult` - Single detector output with raw metrics
- `Classification` - Enum (HUMAN, AI, UNCERTAIN)
- `ConfidenceInterval` - Score bounds
- `LumeResult` - Final orchestrator output

### 2. Base Classes (`base.py`)

**BaseScorer:**
- `compute_log_probs(text)` → list[TokenLogProbs]
- `compute_perplexity(text)` → float

**BaseDetector:**
- `detect(text, scorers)` → DetectorResult
- Properties: `name`, `required_scorers`, `weight`

### 3. LocalTransformerScorer (`scorers/transformer.py`)

- Loads HuggingFace models
- Supports device auto-detection (CUDA/CPU/MPS)
- Precision modes: fp32, fp16, bf16
- Computes log probs and perplexity

### 4. Detectors

**BinocularsDetector:**
- Requires 2 scorers (different model families)
- Compares perplexity across models
- AI text → similar perplexity, Human text → divergent

**EntropyDetector:**
- Token-level entropy analysis
- Measures probability distribution uniformity
- Returns token heatmap for visualization

**StructuralDetector:**
- No ML model required
- Uses spaCy for NLP analysis
- Features: sentence variance, TTR, POS distribution

### 5. LumeOrchestrator (`orchestrator.py`)

- Runs detectors (parallel or sequential)
- Weighted average ensemble
- Classification: <0.3 (human), >0.7 (AI), else uncertain
- Confidence interval from score variance

### 6. Config System (`config.py`)

- Loads `default.toml` with optional user overrides
- `from_config()` classmethod for easy instantiation
- Factory functions for scorers and detectors

## Dependencies

```
pydantic>=2.0
torch>=2.0
transformers>=4.30
spacy>=3.0
tomli>=2.0; python_version<"3.11"
numpy>=1.24
typer>=0.9  # optional for CLI
```

## Usage Example

```python
from lume import LumeOrchestrator
from lume.scorers import LocalTransformerScorer
from lume.detectors import BinocularsDetector, EntropyDetector, StructuralDetector

# Create scorers
primary = LocalTransformerScorer("meta-llama/Meta-Llama-3-8B", device="cuda")
observer = LocalTransformerScorer("mistralai/Mistral-7B-v0.1", device="cuda")

# Create detectors
detectors = [
    BinocularsDetector(primary, observer, weight=0.4),
    EntropyDetector(primary, weight=0.35),
    StructuralDetector(weight=0.25),
]

# Analyze
orch = LumeOrchestrator(detectors, {"primary": primary, "observer": observer})
result = orch.analyze("Your text here...")
print(f"Score: {result.score:.2%}")
print(f"Classification: {result.classification.value}")
```

## Implementation Phases

1. **Project setup** - pyproject.toml, directory structure
2. **Schemas** - Pydantic models
3. **Base classes** - Abstract interfaces
4. **LocalTransformerScorer** - Model loading and inference
5. **Detectors** - Binoculars, Entropy, Structural
6. **Orchestrator** - Ensemble logic
7. **Config system** - TOML loading and factory functions
8. **Testing** - Basic unit tests

## Success Criteria

- [ ] Can instantiate scorers from HuggingFace
- [ ] All 3 detectors produce valid scores
- [ ] Orchestrator combines results correctly
- [ ] Config system loads and instantiates components
- [ ] Basic tests pass
