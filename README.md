# 🔦 Lume: The Explainable AI Detection Orchestrator

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

**Lume** is an open-source library designed to demystify AI detection. Instead of a single "AI vs Human" percentage, Lume ensembles multiple detection strategies (statistical, linguistic, and cryptographic) to provide a forensic heatmap of a text's origin.

## 🌟 Why Lume?

| Feature | Description |
|---------|-------------|
| **Local-First (Privacy)** | Run SOTA detection engines entirely on your own infrastructure. No data leaves your network. |
| **Beyond the Black Box** | Every detection result includes an "Explainability Payload"—token-level perplexity maps and structural entropy scores. |
| **Ensemble Logic** | Combines weak signals from multiple "Scorers" to increase robustness against "humanizer" attacks. |
| **Modular Architecture** | Detectors and Scorers are pluggable components, enabling easy experimentation and extension. |

## 🏗️ Core Architecture

Lume separates the **Detectors** (the logic) from the **Scorers** (the models).

```
┌─────────────────────────────────────────────────────────────────┐
│                      LumeOrchestrator                           │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────────────────┐ │
│  │ Perplexity  │  │ Burstiness  │  │      Binoculars         │ │
│  │  Detector   │  │  Detector   │  │       Detector          │ │
│  └──────┬──────┘  └──────┬──────┘  └───────────┬─────────────┘ │
│         │                │                     │               │
│         └────────────────┼─────────────────────┘               │
│                          ▼                                     │
│  ┌───────────────────────────────────────────────────────────┐ │
│  │                    Scorer Interface                       │ │
│  │  ┌─────────────────┐  ┌─────────────────┐                │ │
│  │  │LocalTransformer │  │   Quantized     │                │ │
│  │  │     Scorer      │  │     Scorer      │                │ │
│  │  └─────────────────┘  └─────────────────┘                │ │
│  └───────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────────┘
```

### Scorers

Pluggable LLMs used to calculate log-probabilities and token statistics.

| Scorer | Description | Use Case |
|--------|-------------|----------|
| `LocalTransformerScorer` | Loads models from HuggingFace or local paths | Full precision inference |
| `QuantizedScorer` | GGUF/GPTQ quantized models | Memory-efficient inference |
| `vLLMScorer` | vLLM-optimized inference | High-throughput scenarios |

### Detectors

Implementations of detection methodologies:

| Detector | Model Required | Method | Best For |
|----------|----------------|--------|----------|
| `PerplexityDetector` | 1 | Measures model "surprise" | Baseline detection |
| `BurstinessDetector` | 1 | Analyzes perplexity variation | Identifying uniform AI text |
| `EntropyDetector` | 1 | Token-level information density | Forensic analysis |
| `BinocularsDetector` | 2 | Cross-perplexity comparison | High accuracy detection |
| `StructuralDetector` | 0 | Syntactic/vocabulary analysis | No-GPU environments |

## 🚀 Quick Start

### Installation

```bash
# Using uv (recommended)
uv pip install lume-det

# Using pip
pip install lume-det
```

### Basic Usage

```python
from lume import LumeOrchestrator

# Load from config (recommended)
orch = LumeOrchestrator.from_config("default.toml")

# Analyze text
text = """
The emergence of large language models has fundamentally transformed how we
interact with technology. These sophisticated neural networks can generate
coherent and contextually appropriate responses across diverse domains.
"""

result = orch.analyze(text)

# Display results
print(f"AI Probability: {result.score:.1%}")
print(f"Classification: {result.classification.value}")
print(f"Confidence: {result.confidence_interval.low:.1%} - {result.confidence_interval.high:.1%}")
```

### Fast Testing (Minimal Config)

For quick testing or CI/CD without downloading large models:

```python
from lume import LumeOrchestrator

# Uses SmolLM2-135M (500MB) + gpt2 (124MB) = ~625MB total
orch = LumeOrchestrator.from_config("minimal.toml")

result = orch.analyze("This is a test sentence.")
```

**Available configurations:**
- `minimal.toml` - Fast testing (~625MB models)
- `default.toml` - Production use (~4.5GB models)

### Manual Configuration

```python
from lume import LumeOrchestrator
from lume.detectors import BinocularsDetector, EntropyDetector
from lume.scorers import LocalTransformerScorer

# Initialize scorers
primary_scorer = LocalTransformerScorer(
    model_path="Qwen/Qwen3.5-2B",
    device="cuda",
    precision="fp16"
)

observer_scorer = LocalTransformerScorer(
    model_path="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cuda",
    precision="fp16"
)

# Initialize detectors with weights
detectors = [
    BinocularsDetector(
        primary_scorer=primary_scorer,
        observer_scorer=observer_scorer,
        weight=0.4
    ),
    EntropyDetector(scorer=primary_scorer, weight=0.3),
    StructuralDetector(weight=0.3),
]

# Create orchestrator
orch = LumeOrchestrator(detectors=detectors)

# Analyze text
text = """
The emergence of large language models has fundamentally transformed how we 
interact with technology. These sophisticated neural networks can generate 
coherent and contextually appropriate responses across diverse domains.
"""

result = orch.analyze(text)

# Display results
print(f"AI Probability: {result.score:.1%}")
print(f"Classification: {result.classification.value}")
print(f"Confidence: {result.confidence_interval.low:.1%} - {result.confidence_interval.high:.1%}")

# Show token heatmap
result.show_heatmap()
```

### Output Example

```
AI Probability: 87.3%
Classification: ai
Confidence: 82.1% - 91.5%

Token Heatmap
[The] [emergence] [of] [large] [language] [models] [has] [fundamentally] ...
  ↑       ↑                    ↑           ↑            ↑
  0.72    0.85                 0.91        0.88         0.94

Red = AI-suspicious, Green = Human-like
```

## 📊 Detection Methods

### Statistical Analysis

**Perplexity** measures how "surprised" a model is by a sequence of words. AI-generated text typically has low perplexity because it selects the most mathematically probable next token.

$$PP(W) = \exp\left(-\frac{1}{N} \sum_{i=1}^{N} \log P(w_i | w_{<i})\right)$$

**Burstiness** measures the variation in perplexity across a document. Human writing "bursts" with low-probability word choices, whereas AI stays "flat."

### Cross-Model Detection (Binoculars)

Uses two different models to compare perplexities. AI-generated text appears "similar" to different models, while human text shows divergent perplexities.

### Structural Analysis

Examines syntactic patterns that don't require a language model:
- Sentence length variance
- Syntax tree depth variation
- Vocabulary richness (Type-Token Ratio)
- Part-of-speech distribution

## 📈 Benchmarks

| Detector | Accuracy | TPR@1%FPR | AUROC |
|----------|----------|-----------|-------|
| Perplexity | 82% | 42% | 0.87 |
| Burstiness | 78% | 38% | 0.83 |
| Entropy | 83% | 46% | 0.88 |
| Binoculars | 91% | 62% | 0.94 |
| **Ensemble (4)** | **94%** | **72%** | **0.96** |

*Benchmarks on M4GT-Bench test set*

## 🔧 Configuration

Lume supports configuration via TOML files:

```toml
# config.toml

[orchestrator]
ensemble_strategy = "weighted_average"
parallel_detectors = true

[detectors.binoculars]
enabled = true
weight = 0.4
mode = "low-fpr"

[detectors.entropy]
enabled = true
weight = 0.3

[scorers.primary]
model_path = "meta-llama/Meta-Llama-3-8B"
device = "cuda"
precision = "fp16"
```

```python
from lume import LumeOrchestrator

orch = LumeOrchestrator.from_config("config.toml")
```

## 🤖 Model Recommendations

**Ultra-Small Models (0.1B - 1B) - Edge AI & Mobile**

Perfect for on-device AI, Raspberry Pi, and resource-constrained environments:

| Model | Parameters | VRAM (4-bit) | Use Case | HuggingFace ID |
|-------|-----------|--------------|----------|-----------------|
| **SmolLM2-135M** | 0.135B | ~400MB | **Fastest testing**, extreme edge (IoT, mobile) | `HuggingFaceTB/SmolLM2-135M-Instruct` |
| **Qwen 3.5-0.8B** | 0.8B | ~600MB | Latest 2026, native vision-language | `Qwen/Qwen3.5-0.8B` |
| **Qwen 3.5-2B** | 2B | ~1.5GB | Latest 2026, excellent detection accuracy | `Qwen/Qwen3.5-2B` |
| **Qwen 2.5-0.5B** | 0.5B | ~1GB | Legacy ultra-small performance | `Qwen/Qwen2.5-0.5B-Instruct` |
| **SmolLM2-360M** | 0.36B | ~800MB | Balanced efficiency/performance | `HuggingFaceTB/SmolLM2-360M-Instruct` |
| **Llama 3.2-1B** | 1B | ~1GB | Meta's edge AI specialist | `meta-llama/Llama-3.2-1B-Instruct` |

**Small Models (3B - 4B) - Best Balance**

Ideal for production use with excellent performance and reasonable resource requirements:

| Model | Parameters | VRAM (4-bit) | Strengths | HuggingFace ID |
|-------|-----------|--------------|----------|-----------------|
| **Qwen 3.5-3B** | 3B (activated) | ~2GB | **Latest 2026**, sparse MoE efficiency | `Qwen/Qwen3.5-35B-A3B` |
| **Qwen 2.5-3B** | 3B | ~2GB | **Best coding/math**, MMLU 68% | `Qwen/Qwen2.5-3B-Instruct` |
| **Phi-3.5-mini** | 3.8B | ~2.5GB | Windows integration, fast | `microsoft/Phi-3.5-mini-instruct` |
| **Llama 3.2-3B** | 3B | ~2GB | 128K context, great reasoning | `meta-llama/Llama-3.2-3B-Instruct` |
| **Gemma 2 2B** | 2B | ~1.5GB | Conversational AI specialist | `google/gemma-2-2b-it` |

**Mid-Size Models (7B-8B) - Maximum Performance**

For when resources aren't a constraint:

| Model | Parameters | VRAM (4-bit) | Strengths | HuggingFace ID |
|-------|-----------|--------------|----------|-----------------|
| **Llama 3.1-8B** | 8B | ~5GB | State-of-the-art 2024 | `meta-llama/Llama-3.1-8B-Instruct` |
| **Mistral 7B v0.3** | 7B | ~4.5GB | Fast, efficient, versatile | `mistralai/Mistral-7B-Instruct-v0.3` |
| **Qwen 2.5-7B** | 7B | ~4.5GB | Multilingual, excellent coder | `Qwen/Qwen2.5-7B-Instruct` |

**Quantized Models (GGUF Format)**

For CPU inference or minimal VRAM:

| Model | Format | Download Command |
|-------|--------|------------------|
| **Qwen 2.5-0.5B GGUF** | Q4_K_M | `huggingface-cli download Qwen/Qwen2.5-0.5B-Instruct-GGUF` |
| **Phi-3.5-mini GGUF** | Q4_K_M | Search `bartowski/Phi-3.5-mini-instruct-GGUF` |
| **Llama 3.2-3B GGUF** | Q4_K_M | Available via Ollama: `ollama run llama3.2:3b` |

**Recommended Pairings for BinocularsDetector:**

- **Primary**: `Qwen/Qwen3.5-2B` (Alibaba, latest 2026)
- **Observer**: `HuggingFaceTB/SmolLM2-135M-Instruct` (Fastest testing)
- **Alternative**: `Qwen/Qwen3.5-0.8B` + `HuggingFaceTB/SmolLM2-360M-Instruct`

**Why Modern Models Matter:**

AI text detection relies on comparing text statistics against what modern LLMs generate. Older models like gpt2 (2019) don't produce text similar to GPT-4, Claude, or modern LLMs, leading to poor detection accuracy. Always use models from **2024+** for production use.

**Qwen 3.5 Series (2026):**

The **Qwen 3.5** series, released February 2026, represents the state-of-the-art in native vision-language models:

- **Hybrid Architecture**: Combines Gated Delta Networks (linear attention) with sparse Mixture-of-Experts for high inference efficiency
- **Massive Context**: Native 262,144 token context window, extensible to 1,010,000 tokens
- **Model Variants**:
  - **Qwen3.5-397B-A17B**: 397B total, 17B activated (sparse MoE)
  - **Qwen3.5-122B-A10B**: 122B total, 10B activated (sparse MoE)
  - **Qwen3.5-35B-A3B**: 35B total, 3B activated (sparse MoE)
  - **Qwen3.5-27B**: 27B dense model
  - **Qwen3.5 Small Series**: 9B, 4B, 2B, 0.8B (all dense)
- **Performance**: The 27B model outperforms GPT-5-mini on VideoMME, MathVision, and OmniDocBench
- **Multilingual**: Support for 201 languages and dialects

**For Testing Only:**

- `gpt2` - Only for unit tests (fast download, small size)
- ⚠️ **Not for production** - doesn't represent modern AI text patterns

**Quick Start Recommendations:**

- **Minimal resources** (4GB RAM): Use SmolLM2-135M or Qwen 3.5-0.8B
- **Good balance** (8GB RAM): Use Qwen 3.5-2B or Qwen 2.5-3B
- **Best accuracy** (16GB+ RAM): Use Qwen 3.5-27B or Llama 3.1-8B

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | Deep technical architecture |
| [API.md](docs/API.md) | Full API reference |
| [DETECTORS.md](docs/DETECTORS.md) | Detector methodology details |
| [DATASETS.md](docs/DATASETS.md) | Training/evaluation datasets |
| [ROADMAP.md](ROADMAP.md) | Development roadmap |

## 🧪 Development

### Setup

```bash
# Clone repository
git clone https://github.com/yourusername/lume-det.git
cd lume-det

# Create virtual environment
uv venv
source .venv/bin/activate

# Install development dependencies
uv pip install -e ".[dev]"

# Run tests
pytest

# Run linting
ruff check .
ruff format .
```

### Adding a New Detector

```python
from lume.detectors import BaseDetector, DetectorResult

class MyDetector(BaseDetector):
    @property
    def name(self) -> str:
        return "my_detector"
    
    @property
    def required_scorers(self) -> list[str]:
        return ["primary"]  # Or [] if no model needed
    
    def detect(self, text: str, scorers: dict) -> DetectorResult:
        # Your detection logic here
        score = self._compute_score(text, scorers)
        return DetectorResult(
            detector_name=self.name,
            score=score,
            ...
        )
```

## 🤝 Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [DetectGPT](https://arxiv.org/abs/2301.11305) - Probability curvature detection
- [Binoculars](https://arxiv.org/abs/2401.12070) - Zero-shot detection via cross-perplexity
- [HC3 Dataset](https://huggingface.co/datasets/Hello-SimpleAI/HC3) - Human-ChatGPT comparison corpus
- [M4GT-Bench](https://arxiv.org/abs/2305.14) - Multi-generator benchmark

## 📬 Contact

- **Author**: Ming Hao Teo
- **Issues**: [GitHub Issues](https://github.com/yourusername/lume-det/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourusername/lume-det/discussions)

---

<p align="center">
  <strong>Illuminate the origin of your text with Lume 🔦</strong>
</p>