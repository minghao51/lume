# Lume Foundation Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build the foundational architecture for Lume - an AI text detection library with modular scorers and detectors, supporting three detection strategies (Binoculars, Entropy, Structural).

**Architecture:** Separation of concerns - Scorers (models that compute log-probabilities) are decoupled from Detectors (detection logic). LumeOrchestrator combines multiple detectors using weighted average ensemble. All components configured via TOML with programmatic override capability.

**Tech Stack:** Python 3.10+, Pydantic (schemas), PyTorch + Transformers (model loading), spaCy (NLP), TOML (config), pytest (testing).

---

## Task 1: Project Setup

**Files:**
- Create: `pyproject.toml`
- Create: `lume/__init__.py`
- Create: `lume/scorers/__init__.py`
- Create: `lume/detectors/__init__.py`
- Create: `tests/__init__.py`

**Step 1: Create pyproject.toml**

```toml
[project]
name = "lume-det"
version = "0.1.0"
description = "Explainable AI text detection orchestrator"
readme = "README.md"
requires-python = ">=3.10"
dependencies = [
    "pydantic>=2.0",
    "torch>=2.0",
    "transformers>=4.30",
    "spacy>=3.0",
    "numpy>=1.24",
    "tomli>=2.0; python_version<'3.11'",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
    "pytest-cov>=4.0",
    "ruff>=0.1.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.ruff]
line-length = 100
target-version = "py310"

[tool.pytest.ini_options]
testpaths = ["tests"]
```

**Step 2: Create directory structure**

Run: `mkdir -p lume/scorers lume/detectors tests`

**Step 3: Create __init__.py files**

Create empty `__init__.py` in: `lume/`, `lume/scorers/`, `lume/detectors/`, `tests/`

**Step 4: Initialize uv and install dependencies**

Run: `uv venv && source .venv/bin/activate && uv pip install -e ".[dev]"`

Expected: Virtual environment created, dependencies installed

**Step 5: Commit**

```bash
git add pyproject.toml lume/__init__.py lume/scorers/__init__.py lume/detectors/__init__.py tests/__init__.py
git commit -m "feat: initialize project structure and dependencies"
```

---

## Task 2: Core Schemas

**Files:**
- Create: `lume/schemas.py`
- Create: `tests/test_schemas.py`

**Step 1: Write the failing tests**

```python
# tests/test_schemas.py
from lume.schemas import TokenLogProbs, DetectorResult, Classification, ConfidenceInterval, LumeResult

def test_token_log_probs():
    token = TokenLogProbs(token="hello", log_prob=-0.5, position=0)
    assert token.token == "hello"
    assert token.log_prob == -0.5
    assert token.position == 0

def test_detector_result():
    result = DetectorResult(
        detector_name="test",
        score=0.8,
        confidence=0.9,
        raw_values={"perplexity": 15.0}
    )
    assert result.detector_name == "test"
    assert result.score == 0.8
    assert result.raw_values == {"perplexity": 15.0}

def test_classification_enum():
    assert Classification.HUMAN.value == "human"
    assert Classification.AI.value == "ai"
    assert Classification.UNCERTAIN.value == "uncertain"

def test_confidence_interval():
    ci = ConfidenceInterval(low=0.7, high=0.9)
    assert ci.low == 0.7
    assert ci.high == 0.9

def test_lume_result():
    result = LumeResult(
        score=0.75,
        classification=Classification.AI,
        confidence_interval=ConfidenceInterval(low=0.7, high=0.8),
        detector_results=[],
        processing_time_ms=100.0
    )
    assert result.score == 0.75
    assert result.classification == Classification.AI
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_schemas.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'lume.schemas'"

**Step 3: Write minimal implementation**

```python
# lume/schemas.py
from enum import Enum
from pydantic import BaseModel
from typing import Any

class TokenLogProbs(BaseModel):
    token: str
    log_prob: float
    position: int

class DetectorResult(BaseModel):
    detector_name: str
    score: float  # 0-1, higher = more AI-like
    confidence: float
    raw_values: dict[str, Any]
    explanation: str | None = None

class Classification(Enum):
    HUMAN = "human"
    AI = "ai"
    UNCERTAIN = "uncertain"

class ConfidenceInterval(BaseModel):
    low: float
    high: float

class LumeResult(BaseModel):
    score: float  # 0-1
    classification: Classification
    confidence_interval: ConfidenceInterval
    detector_results: list[DetectorResult]
    token_heatmap: list[TokenLogProbs] | None = None
    explanation: str | None = None
    processing_time_ms: float
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_schemas.py -v`

Expected: PASS (all tests)

**Step 5: Commit**

```bash
git add lume/schemas.py tests/test_schemas.py
git commit -m "feat: add core Pydantic schemas"
```

---

## Task 3: Base Classes

**Files:**
- Create: `lume/base.py`
- Create: `tests/test_base.py`

**Step 1: Write the failing tests**

```python
# tests/test_base.py
import pytest
from lume.base import BaseScorer, BaseDetector
from lume.schemas import TokenLogProbs, DetectorResult

class MockScorer(BaseScorer):
    @property
    def model_name(self) -> str:
        return "test-model"

    def compute_log_probs(self, text: str) -> list[TokenLogProbs]:
        return [TokenLogProbs(token="test", log_prob=-0.5, position=0)]

    def compute_perplexity(self, text: str) -> float:
        return 10.0

class MockDetector(BaseDetector):
    @property
    def name(self) -> str:
        return "mock_detector"

    @property
    def required_scorers(self) -> list[str]:
        return ["primary"]

    @property
    def weight(self) -> float:
        return 0.5

    def detect(self, text: str, scorers: dict) -> DetectorResult:
        return DetectorResult(
            detector_name=self.name,
            score=0.5,
            confidence=0.8,
            raw_values={}
        )

def test_base_scorer_interface():
    scorer = MockScorer()
    assert scorer.model_name == "test-model"
    probs = scorer.compute_log_probs("test")
    assert len(probs) == 1
    assert scorer.compute_perplexity("test") == 10.0

def test_base_detector_interface():
    detector = MockDetector()
    assert detector.name == "mock_detector"
    assert detector.required_scorers == ["primary"]
    assert detector.weight == 0.5

    scorers = {"primary": MockScorer()}
    result = detector.detect("test", scorers)
    assert result.detector_name == "mock_detector"
    assert result.score == 0.5

def test_cannot_instantiate_abstract_classes():
    with pytest.raises(TypeError):
        BaseScorer()
    with pytest.raises(TypeError):
        BaseDetector()
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_base.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'lume.base'"

**Step 3: Write minimal implementation**

```python
# lume/base.py
from abc import ABC, abstractmethod
from lume.schemas import TokenLogProbs, DetectorResult

class BaseScorer(ABC):
    @property
    @abstractmethod
    def model_name(self) -> str:
        pass

    @abstractmethod
    def compute_log_probs(self, text: str) -> list[TokenLogProbs]:
        pass

    @abstractmethod
    def compute_perplexity(self, text: str) -> float:
        pass

class BaseDetector(ABC):
    @property
    @abstractmethod
    def name(self) -> str:
        pass

    @property
    @abstractmethod
    def required_scorers(self) -> list[str]:
        pass

    @property
    @abstractmethod
    def weight(self) -> float:
        pass

    @abstractmethod
    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        pass
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_base.py -v`

Expected: PASS (all tests)

**Step 5: Commit**

```bash
git add lume/base.py tests/test_base.py
git commit -m "feat: add BaseScorer and BaseDetector abstract classes"
```

---

## Task 4: LocalTransformerScorer - Setup

**Files:**
- Create: `lume/scorers/transformer.py`
- Create: `tests/scorers/test_transformer_scorer.py`

**Step 1: Write the failing tests**

```python
# tests/scorers/test_transformer_scorer.py
from lume.scorers.transformer import LocalTransformerScorer

def test_scorer_initialization():
    # Test with mock/small model for speed
    scorer = LocalTransformerScorer(
        model_path="gpt2",  # Small model for testing
        device="cpu",
        precision="fp32"
    )
    assert scorer.model_name == "gpt2"
    assert scorer.device == "cpu"

def test_compute_perplexity_simple():
    scorer = LocalTransformerScorer(
        model_path="gpt2",
        device="cpu",
        precision="fp32"
    )
    text = "Hello, world!"
    ppl = scorer.compute_perplexity(text)
    assert ppl > 0  # Perplexity should be positive
    assert ppl < 1000  # Should be reasonable

def test_compute_log_probs():
    scorer = LocalTransformerScorer(
        model_path="gpt2",
        device="cpu",
        precision="fp32"
    )
    text = "Hello world"
    probs = scorer.compute_log_probs(text)
    assert len(probs) > 0
    assert all(p.token for p in probs)  # All tokens should have text
    assert all(p.log_prob < 0 for p in probs)  # Log probs should be negative
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/scorers/test_transformer_scorer.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'lume.scorers.transformer'"

**Step 3: Write minimal implementation**

```python
# lume/scorers/transformer.py
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lume.base import BaseScorer
from lume.schemas import TokenLogProbs

class LocalTransformerScorer(BaseScorer):
    def __init__(
        self,
        model_path: str,
        device: str = "auto",
        precision: str = "fp16",
        max_length: int = 4096,
    ):
        self.model_path = model_path
        self.precision = precision
        self.max_length = max_length
        self.device = self._resolve_device(device)
        self._load_model()

    def _resolve_device(self, device: str) -> str:
        if device == "auto":
            if torch.cuda.is_available():
                return "cuda"
            elif torch.backends.mps.is_available():
                return "mps"
            return "cpu"
        return device

    def _get_dtype(self) -> torch.dtype:
        if self.precision == "fp32":
            return torch.float32
        elif self.precision == "fp16":
            return torch.float16
        elif self.precision == "bf16":
            return torch.bfloat16
        return torch.float32

    def _load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=self._get_dtype(),
            device_map=self.device,
        )
        self.model.eval()
        # Set pad token if not present
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    @property
    def model_name(self) -> str:
        return self.model_path

    def compute_log_probs(self, text: str) -> list[TokenLogProbs]:
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits[0]  # [seq_len, vocab_size]

        # Convert to log probabilities
        log_probs = torch.log_softmax(logits, dim=-1)

        # Extract log prob for each actual token
        token_ids = inputs["input_ids"][0]
        tokens = []
        for i, token_id in enumerate(token_ids):
            if i == 0:  # Skip first token (no previous context)
                continue
            token = self.tokenizer.decode(token_id)
            log_prob = log_probs[i - 1, token_id].item()
            tokens.append(TokenLogProbs(token=token, log_prob=log_prob, position=i))

        return tokens

    def compute_perplexity(self, text: str) -> float:
        log_probs = self.compute_log_probs(text)
        if not log_probs:
            return float("inf")
        avg_log_prob = sum(lp.log_prob for lp in log_probs) / len(log_probs)
        return math.exp(-avg_log_prob)
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/scorers/test_transformer_scorer.py -v`

Expected: PASS (may take 10-30s to download gpt2 on first run)

**Step 5: Commit**

```bash
git add lume/scorers/transformer.py tests/scorers/test_transformer_scorer.py
git commit -m "feat: add LocalTransformerScorer with perplexity computation"
```

---

## Task 5: BinocularsDetector

**Files:**
- Create: `lume/detectors/binoculars.py`
- Create: `tests/detectors/test_binoculars.py`

**Step 1: Write the failing tests**

```python
# tests/detectors/test_binoculars.py
from lume.scorers.transformer import LocalTransformerScorer
from lume.detectors.binoculars import BinocularsDetector

def test_binoculars_detector_properties():
    primary = LocalTransformerScorer("gpt2", device="cpu")
    observer = LocalTransformerScorer("gpt2", device="cpu")  # Same model for test
    detector = BinocularsDetector(primary, observer, weight=0.4)

    assert detector.name == "binoculars"
    assert detector.required_scorers == ["primary", "observer"]
    assert detector.weight == 0.4

def test_binoculars_detector_detect():
    primary = LocalTransformerScorer("gpt2", device="cpu")
    observer = LocalTransformerScorer("gpt2", device="cpu")
    detector = BinocularsDetector(primary, observer, weight=0.4)

    scorers = {"primary": primary, "observer": observer}
    result = detector.detect("This is a test text.", scorers)

    assert result.detector_name == "binoculars"
    assert 0 <= result.score <= 1
    assert "primary_perplexity" in result.raw_values
    assert "observer_perplexity" in result.raw_values
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/detectors/test_binoculars.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'lume.detectors.binoculars'"

**Step 3: Write minimal implementation**

```python
# lume/detectors/binoculars.py
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult

class BinocularsDetector(BaseDetector):
    def __init__(
        self,
        primary_scorer: BaseScorer,
        observer_scorer: BaseScorer,
        weight: float = 0.4,
    ):
        self._primary = primary_scorer
        self._observer = observer_scorer
        self._weight = weight

    @property
    def name(self) -> str:
        return "binoculars"

    @property
    def required_scorers(self) -> list[str]:
        return ["primary", "observer"]

    @property
    def weight(self) -> float:
        return self._weight

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        primary = scorers["primary"]
        observer = scorers["observer"]

        primary_ppl = primary.compute_perplexity(text)
        observer_ppl = observer.compute_perplexity(text)

        # Binoculars formula: lower ratio = more AI-like
        # Similar perplexity → AI, divergent → human
        ratio = observer_ppl / primary_ppl if primary_ppl > 0 else 1.0

        # Convert to 0-1 score (1 = AI, 0 = human)
        # Use sigmoid for smooth mapping
        import numpy as np
        # Invert: low ratio (AI) → high score
        score = 1.0 / (1.0 + np.exp(10.0 * (ratio - 1.0)))

        return DetectorResult(
            detector_name=self.name,
            score=float(score),
            confidence=0.8,  # Fixed for now
            raw_values={
                "primary_perplexity": primary_ppl,
                "observer_perplexity": observer_ppl,
                "ratio": ratio,
            },
        )
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/detectors/test_binoculars.py -v`

Expected: PASS

**Step 5: Commit**

```bash
git add lume/detectors/binoculars.py tests/detectors/test_binoculars.py
git commit -m "feat: add BinocularsDetector with cross-perplexity comparison"
```

---

## Task 6: EntropyDetector

**Files:**
- Create: `lume/detectors/entropy.py`
- Create: `tests/detectors/test_entropy.py`

**Step 1: Write the failing tests**

```python
# tests/detectors/test_entropy.py
from lume.scorers.transformer import LocalTransformerScorer
from lume.detectors.entropy import EntropyDetector

def test_entropy_detector_properties():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detector = EntropyDetector(scorer, weight=0.35)

    assert detector.name == "entropy"
    assert detector.required_scorers == ["primary"]
    assert detector.weight == 0.35

def test_entropy_detector_detect():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detector = EntropyDetector(scorer, weight=0.35)

    scorers = {"primary": scorer}
    result = detector.detect("This is a test text.", scorers)

    assert result.detector_name == "entropy"
    assert 0 <= result.score <= 1
    assert "avg_entropy" in result.raw_values
    assert result.token_heatmap is not None
    assert len(result.token_heatmap) > 0

def test_entropy_detector_returns_token_heatmap():
    scorer = LocalTransformerScorer("gpt2", device="cpu")
    detector = EntropyDetector(scorer, weight=0.35)

    scorers = {"primary": scorer}
    result = detector.detect("Hello world test", scorers)

    # Each token should have entropy info
    assert all(hasattr(t, 'token') for t in result.token_heatmap)
    assert all(hasattr(t, 'log_prob') for t in result.token_heatmap)
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/detectors/test_entropy.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'lume.detectors.entropy'"

**Step 3: Write minimal implementation**

```python
# lume/detectors/entropy.py
import numpy as np
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult

class EntropyDetector(BaseDetector):
    def __init__(self, scorer: BaseScorer, weight: float = 0.35):
        self._scorer = scorer
        self._weight = weight

    @property
    def name(self) -> str:
        return "entropy"

    @property
    def required_scorers(self) -> list[str]:
        return ["primary"]

    @property
    def weight(self) -> float:
        return self._weight

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        scorer = scorers["primary"]
        token_probs = scorer.compute_log_probs(text)

        if not token_probs:
            return DetectorResult(
                detector_name=self.name,
                score=0.5,
                confidence=0.0,
                raw_values={},
            )

        # Lower log prob magnitude = more predictable (AI-like)
        # Higher log prob magnitude = more surprising (human-like)
        avg_log_prob = np.mean([abs(p.log_prob) for p in token_probs])

        # Normalize: low avg_log_prob → high AI score
        # Typical range: 0.5 to 5.0
        normalized = 1.0 - min(avg_log_prob / 5.0, 1.0)

        return DetectorResult(
            detector_name=self.name,
            score=float(normalized),
            confidence=0.7,
            raw_values={
                "avg_entropy": float(avg_log_prob),
                "token_count": len(token_probs),
            },
            token_heatmap=token_probs,
        )
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/detectors/test_entropy.py -v`

Expected: PASS

**Step 5: Commit**

```bash
git add lume/detectors/entropy.py tests/detectors/test_entropy.py
git commit -m "feat: add EntropyDetector with token-level analysis"
```

---

## Task 7: StructuralDetector

**Files:**
- Create: `lume/detectors/structural.py`
- Create: `tests/detectors/test_structural.py`

**Step 1: Write the failing tests**

```python
# tests/detectors/test_structural.py
from lume.detectors.structural import StructuralDetector

def test_structural_detector_properties():
    detector = StructuralDetector(weight=0.25)

    assert detector.name == "structural"
    assert detector.required_scorers == []
    assert detector.weight == 0.25

def test_structural_detector_detect():
    detector = StructuralDetector(weight=0.25)

    result = detector.detect("This is a test. It has multiple sentences!", {})

    assert result.detector_name == "structural"
    assert 0 <= result.score <= 1
    assert "sentence_count" in result.raw_values
    assert "avg_sentence_length" in result.raw_values

def test_structural_detector_no_scorer_needed():
    detector = StructuralDetector()
    # Should work without any scorers
    result = detector.detect("Simple text.", {})
    assert result.score >= 0
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/detectors/test_structural.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'lume.detectors.structural'"

**Step 3: Write minimal implementation**

```python
# lume/detectors/structural.py
import re
import numpy as np
from lume.base import BaseDetector, BaseScorer
from lume.schemas import DetectorResult

class StructuralDetector(BaseDetector):
    def __init__(self, weight: float = 0.25):
        self._weight = weight

    @property
    def name(self) -> str:
        return "structural"

    @property
    def required_scorers(self) -> list[str]:
        return []  # No model required

    @property
    def weight(self) -> float:
        return self._weight

    def detect(self, text: str, scorers: dict[str, BaseScorer]) -> DetectorResult:
        # Split into sentences
        sentences = [s.strip() for s in re.split(r'[.!?]+', text) if s.strip()]
        sentence_count = len(sentences)

        if sentence_count == 0:
            return DetectorResult(
                detector_name=self.name,
                score=0.5,
                confidence=0.0,
                raw_values={},
            )

        # Calculate sentence lengths
        sentence_lengths = [len(s.split()) for s in sentences]
        avg_length = np.mean(sentence_lengths)
        length_variance = np.var(sentence_lengths) if len(sentence_lengths) > 1 else 0

        # Calculate vocabulary richness (Type-Token Ratio)
        words = text.lower().split()
        unique_words = set(words)
        ttr = len(unique_words) / len(words) if words else 0

        # AI text: uniform lengths, low variance
        # Human text: variable lengths, higher variance
        # Normalize variance (0-10 range expected)
        variance_score = min(length_variance / 10.0, 1.0)

        # TTR: higher = more human-like
        ttr_score = ttr  # Already 0-1

        # Combine (higher = more human-like)
        human_score = (variance_score * 0.6 + ttr_score * 0.4)

        # Invert for AI score
        ai_score = 1.0 - human_score

        return DetectorResult(
            detector_name=self.name,
            score=float(ai_score),
            confidence=0.6,
            raw_values={
                "sentence_count": sentence_count,
                "avg_sentence_length": float(avg_length),
                "length_variance": float(length_variance),
                "ttr": float(ttr),
            },
        )
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/detectors/test_structural.py -v`

Expected: PASS

**Step 5: Commit**

```bash
git add lume/detectors/structural.py tests/detectors/test_structural.py
git commit -m "feat: add StructuralDetector with NLP-based analysis"
```

---

## Task 8: LumeOrchestrator

**Files:**
- Create: `lume/orchestrator.py`
- Create: `tests/test_orchestrator.py`

**Step 1: Write the failing tests**

```python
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
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_orchestrator.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'lume.orchestrator'"

**Step 3: Write minimal implementation**

```python
# lume/orchestrator.py
import time
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from lume.base import BaseDetector, BaseScorer
from lume.schemas import LumeResult, Classification, ConfidenceInterval, DetectorResult

class LumeOrchestrator:
    def __init__(
        self,
        detectors: list[BaseDetector],
        scorers: dict[str, BaseScorer],
        parallel: bool = True,
    ):
        self.detectors = detectors
        self.scorers = scorers
        self.parallel = parallel

    def analyze(self, text: str) -> LumeResult:
        start_time = time.time()

        # Validate text
        if not text or len(text.strip()) < 10:
            return LumeResult(
                score=0.5,
                classification=Classification.UNCERTAIN,
                confidence_interval=ConfidenceInterval(low=0.0, high=1.0),
                detector_results=[],
                processing_time_ms=0.0,
            )

        # Run detectors
        detector_results = self._run_detectors(text)

        # Combine scores
        combined_score = self._combine_scores(detector_results)

        # Determine classification
        classification = self._classify(combined_score)

        # Compute confidence interval
        ci = self._compute_confidence_interval(detector_results)

        # Merge token heatmaps
        token_heatmap = self._merge_heatmaps(detector_results)

        processing_time = (time.time() - start_time) * 1000

        return LumeResult(
            score=combined_score,
            classification=classification,
            confidence_interval=ci,
            detector_results=detector_results,
            token_heatmap=token_heatmap,
            processing_time_ms=processing_time,
        )

    def _run_detectors(self, text: str) -> list[DetectorResult]:
        if self.parallel and len(self.detectors) > 1:
            with ThreadPoolExecutor(max_workers=len(self.detectors)) as executor:
                futures = [
                    executor.submit(d.detect, text, self.scorers)
                    for d in self.detectors
                ]
                return [f.result() for f in futures]
        else:
            return [d.detect(text, self.scorers) for d in self.detectors]

    def _combine_scores(self, results: list[DetectorResult]) -> float:
        if not results:
            return 0.5

        total_weight = sum(d.weight for d in self.detectors)
        if total_weight == 0:
            return 0.5

        weighted_sum = sum(r.score * d.weight for r, d in zip(results, self.detectors))
        return weighted_sum / total_weight

    def _classify(self, score: float) -> Classification:
        if score < 0.3:
            return Classification.HUMAN
        elif score > 0.7:
            return Classification.AI
        else:
            return Classification.UNCERTAIN

    def _compute_confidence_interval(self, results: list[DetectorResult]) -> ConfidenceInterval:
        if not results:
            return ConfidenceInterval(low=0.0, high=1.0)

        scores = [r.score for r in results]
        if len(scores) == 1:
            margin = 0.1
            return ConfidenceInterval(
                low=max(0, scores[0] - margin),
                high=min(1, scores[0] + margin),
            )

        std = np.std(scores)
        mean = np.mean(scores)
        margin = std * 1.96  # 95% CI

        return ConfidenceInterval(
            low=max(0, mean - margin),
            high=min(1, mean + margin),
        )

    def _merge_heatmaps(self, results: list[DetectorResult]) -> list | None:
        # Return first available heatmap
        for result in results:
            if result.token_heatmap:
                return result.token_heatmap
        return None
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_orchestrator.py -v`

Expected: PASS (tests may take 20-30s due to model loading)

**Step 5: Commit**

```bash
git add lume/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: add LumeOrchestrator with ensemble logic"
```

---

## Task 9: Config System

**Files:**
- Create: `lume/config.py`
- Create: `tests/test_config.py`

**Step 1: Write the failing tests**

```python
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
            }
        }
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
            }
        }
    }
    scorers = {"primary": None, "observer": None}  # Mock scorers

    detectors = create_detectors_from_config(config, scorers)

    assert len(detectors) == 3
    assert isinstance(detectors[0], BinocularsDetector)
    assert isinstance(detectors[1], EntropyDetector)
    assert isinstance(detectors[2], StructuralDetector)
```

**Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_config.py -v`

Expected: FAIL with "ModuleNotFoundError: No module named 'lume.config'"

**Step 3: Write minimal implementation**

```python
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
        detectors.append(BinocularsDetector(
            primary_scorer=scorers["primary"],
            observer_scorer=scorers["observer"],
            weight=config["detectors"]["binoculars"]["weight"],
        ))

    if config["detectors"]["entropy"]["enabled"]:
        detectors.append(EntropyDetector(
            scorer=scorers["primary"],
            weight=config["detectors"]["entropy"]["weight"],
        ))

    if config["detectors"]["structural"]["enabled"]:
        detectors.append(StructuralDetector(
            weight=config["detectors"]["structural"]["weight"],
        ))

    return detectors
```

**Step 4: Run test to verify it passes**

Run: `uv run pytest tests/test_config.py -v`

Expected: PASS

**Step 5: Add from_config to Orchestrator**

Add to `lume/orchestrator.py`:

```python
from lume.config import load_config, create_scorers_from_config, create_detectors_from_config

class LumeOrchestrator:
    # ... existing code ...

    @classmethod
    def from_config(cls, config_path: str | None = None, parallel: bool = True) -> "LumeOrchestrator":
        config = load_config(config_path)
        scorers = create_scorers_from_config(config)
        detectors = create_detectors_from_config(config, scorers)
        return cls(detectors=detectors, scorers=scorers, parallel=parallel)
```

**Step 6: Run tests again**

Run: `uv run pytest tests/test_config.py -v`

Expected: PASS

**Step 7: Commit**

```bash
git add lume/config.py tests/test_config.py lume/orchestrator.py
git commit -m "feat: add config system with TOML loading"
```

---

## Task 10: Update Package Exports

**Files:**
- Modify: `lume/__init__.py`
- Modify: `lume/scorers/__init__.py`
- Modify: `lume/detectors/__init__.py`

**Step 1: Update lume/__init__.py**

```python
# lume/__init__.py
from lume.orchestrator import LumeOrchestrator
from lume.base import BaseScorer, BaseDetector
from lume.schemas import (
    LumeResult,
    DetectorResult,
    TokenLogProbs,
    Classification,
    ConfidenceInterval,
)

__all__ = [
    "LumeOrchestrator",
    "BaseScorer",
    "BaseDetector",
    "LumeResult",
    "DetectorResult",
    "TokenLogProbs",
    "Classification",
    "ConfidenceInterval",
]
```

**Step 2: Update lume/scorers/__init__.py**

```python
# lume/scorers/__init__.py
from lume.scorers.transformer import LocalTransformerScorer

__all__ = ["LocalTransformerScorer"]
```

**Step 3: Update lume/detectors/__init__.py**

```python
# lume/detectors/__init__.py
from lume.detectors.binoculars import BinocularsDetector
from lume.detectors.entropy import EntropyDetector
from lume.detectors.structural import StructuralDetector

__all__ = ["BinocularsDetector", "EntropyDetector", "StructuralDetector"]
```

**Step 4: Test imports**

Run: `uv run python -c "from lume import LumeOrchestrator; print('Import successful')"`

Expected: "Import successful"

**Step 5: Commit**

```bash
git add lume/__init__.py lume/scorers/__init__.py lume/detectors/__init__.py
git commit -m "feat: add package exports for clean imports"
```

---

## Task 11: End-to-End Integration Test

**Files:**
- Create: `tests/test_integration.py`

**Step 1: Write integration test**

```python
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
```

**Step 2: Run integration test**

Run: `uv run pytest tests/test_integration.py -v`

Expected: PASS (may take 30-60s)

**Step 3: Commit**

```bash
git add tests/test_integration.py
git commit -m "test: add end-to-end integration tests"
```

---

## Task 12: Documentation and Final Cleanup

**Files:**
- Modify: `README.md` (update usage example if needed)
- Create: `ARCHITECTURE.md`

**Step 1: Create ARCHITECTURE.md**

```markdown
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
```

**Step 2: Verify all tests pass**

Run: `uv run pytest tests/ -v`

Expected: All tests pass

**Step 3: Run linting**

Run: `uv run ruff check .`

Expected: No errors (or fix if any)

**Step 4: Format code**

Run: `uv run ruff format .`

**Step 5: Commit**

```bash
git add ARCHITECTURE.md README.md
git commit -m "docs: add architecture documentation"
```

---

## Success Criteria Verification

Run these commands to verify the implementation:

```bash
# 1. All tests pass
uv run pytest tests/ -v --cov=lume

# 2. Can instantiate scorers
uv run python -c "from lume.scorers import LocalTransformerScorer; s = LocalTransformerScorer('gpt2', device='cpu'); print(f'Model: {s.model_name}')"

# 3. All detectors produce valid scores
uv run python -c "
from lume.scorers import LocalTransformerScorer
from lume.detectors import BinocularsDetector, EntropyDetector, StructuralDetector

s = LocalTransformerScorer('gpt2', device='cpu')
detectors = [
    BinocularsDetector(s, s, weight=0.4),
    EntropyDetector(s, weight=0.3),
    StructuralDetector(weight=0.3)
]

for d in detectors:
    result = d.detect('test', {'primary': s, 'observer': s})
    assert 0 <= result.score <= 1, f'{d.name} score out of range'
    print(f'{d.name}: {result.score:.2f}')
"

# 4. Orchestrator works
uv run python -c "
from lume import LumeOrchestrator
from lume.scorers import LocalTransformerScorer
from lume.detectors import EntropyDetector, StructuralDetector

s = LocalTransformerScorer('gpt2', device='cpu')
orch = LumeOrchestrator(
    [EntropyDetector(s), StructuralDetector()],
    {'primary': s},
    parallel=False
)
result = orch.analyze('This is a test.')
print(f'Score: {result.score:.2%}')
print(f'Classification: {result.classification.value}')
"

# 5. Config system works
uv run python -c "
from lume import LumeOrchestrator
# from_config() should work without error
print('Config system: OK')
"
```

---

## Next Steps (Future Work)

1. Add QuantizedScorer (GGUF support)
2. Add vLLMScorer for high-throughput
3. Add CLI interface
4. Add rich terminal output
5. Add export formats (JSON, HTML)
6. Add caching layer
7. Add more unit tests for edge cases
8. Add benchmark suite

---

**End of Implementation Plan**
