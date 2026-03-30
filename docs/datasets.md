# Lume Datasets & Benchmarks

This document catalogs relevant datasets for training, evaluating, and benchmarking AI text detection systems.

## Table of Contents

1. [Dataset Categories](#dataset-categories)
2. [Primary Training Datasets](#primary-training-datasets)
3. [Evaluation Benchmarks](#evaluation-benchmarks)
4. [Adversarial Datasets](#adversarial-datasets)
5. [Domain-Specific Datasets](#domain-specific-datasets)
6. [Recommended Dataset Combinations](#recommended-dataset-combinations)
7. [Dataset Integration Guide](#dataset-integration-guide)

---

## Dataset Categories

AI text detection datasets can be categorized by their purpose:

| Category | Purpose | Example Use Case |
|----------|---------|------------------|
| **Training** | Train classifier-based detectors | Supervised learning on human/AI pairs |
| **Evaluation** | Measure detection accuracy | Calculate F1, AUROC on held-out data |
| **Adversarial** | Test robustness | Evaluate against paraphrasing tools |
| **Domain-Specific** | Test generalization | Academic writing, creative fiction |
| **Multilingual** | Cross-language detection | Non-English text analysis |

---

## Primary Training Datasets

### 1. M4GT-Bench

**HuggingFace**: `yaful/M4GT-Bench`

**Description**: A comprehensive benchmark for machine-generated text detection, covering multiple generators and domains.

**Details**:
- **Sources**: GPT-4, GPT-3.5, ChatGPT, Claude, Llama, etc.
- **Domains**: News, academic, creative writing, reviews
- **Size**: ~400K samples
- **Languages**: English

**Key Features**:
```
Dataset Structure:
├── news/           # News articles
├── academic/       # Scientific papers
├── creative/       # Stories, poems
├── reviews/        # Product reviews
└── qa/             # Question-answer pairs
```

**Usage**:
```python
from datasets import load_dataset

dataset = load_dataset("yaful/M4GT-Bench")
# Access splits
train = dataset["train"]
test = dataset["test"]
```

**Strengths**:
- Diverse generator coverage
- Multiple domains
- Clean preprocessing

**Limitations**:
- No adversarial examples
- Limited to English

---

### 2. HC3 (Human-ChatGPT Comparison Corpus)

**HuggingFace**: `Hello-SimpleAI/HC3`

**Description**: A large-scale comparison corpus between human and ChatGPT-generated text.

**Details**:
- **Sources**: ChatGPT (gpt-3.5-turbo)
- **Domains**: Finance, medicine, psychology, law, computer science
- **Size**: ~37K question-answer pairs
- **Languages**: English, Chinese

**Dataset Schema**:
```python
{
    "question": str,           # The question asked
    "human_answers": list[str], # Human-written answers
    "chatgpt_answers": list[str], # ChatGPT answers
    "source": str,             # Data source
    "domain": str              # Subject domain
}
```

**Usage**:
```python
from datasets import load_dataset

dataset = load_dataset("Hello-SimpleAI/HC3", "english")

for sample in dataset["train"]:
    human_text = sample["human_answers"][0]
    ai_text = sample["chatgpt_answers"][0]
    # Process pair
```

**Strengths**:
- High-quality human baseline
- Multiple professional domains
- Bilingual (EN/CN)

**Limitations**:
- Only ChatGPT (no other models)
- QA format only

---

### 3. DetectGPT Dataset

**HuggingFace**: `roberta-base-openai-detector` (model) / Original paper data

**Description**: Dataset used in the DetectGPT paper for zero-shot detection evaluation.

**Details**:
- **Sources**: GPT-2, GPT-3
- **Domains**: News (XSum), scientific writing (PubMed), stories (WritingPrompts)
- **Size**: ~100K samples

**Papers**: Mitchell et al., "DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature" (2023)

---

### 4. OpenGPTText

**HuggingFace**: "gpt3mix"

**Description**: A mixed dataset of GPT-3 generated text across multiple domains.

**Details**:
- **Sources**: GPT-3 (davinci)
- **Domains**: News, stories, reviews, academic
- **Size**: ~500K samples

---

### 5. AI-Generated Text Detection Dataset (Kaggle)

**HuggingFace**: `ghanashyamvtatti/roberta-fake-news-detection`

**Description**: Dataset for fake news and AI-generated content detection.

**Details**:
- **Sources**: Multiple AI models
- **Domains**: News articles
- **Size**: ~40K samples

---

## Evaluation Benchmarks

### 1. Deepfake Text Detection Benchmark

**Source**: OpenAI / Research papers

**Description**: Comprehensive benchmark for detecting text from various LLMs.

**Evaluation Metrics**:
- True Positive Rate (TPR) at specific False Positive Rates (FPR)
- AUROC (Area Under ROC Curve)
- Accuracy by text length

**Recommended Protocol**:
```python
def evaluate_detector(detector, benchmark_data):
    results = {
        "tpr_at_1_fpr": [],
        "tpr_at_5_fpr": [],
        "tpr_at_10_fpr": [],
        "auroc": [],
        "accuracy": []
    }
    
    for text, label in benchmark_data:
        score = detector.detect(text)
        # Calculate metrics
        ...
    
    return results
```

---

### 2. GLTR Benchmark

**Source**: Georgetown University

**Description**: Benchmark for evaluating statistical detection methods.

**Papers**: Gehrmann et al., "GLTR: Statistical Detection and Visualization of Generated Text" (2019)

**Focus**:
- Token probability distributions
- Visual inspection tools
- Human-in-the-loop evaluation

---

### 3. Turing Bench

**HuggingFace**: `turingbench`

**Description**: Turing Test-style benchmark for AI text detection.

**Details**:
- **Evaluation**: Human and automated detection
- **Metrics**: Detection accuracy, confidence calibration
- **Models Tested**: GPT-2, GPT-3, Grover, etc.

---

### 4. MAGE Benchmark

**HuggingFace**: `mage-benchmark`

**Description**: Multi-generator, multi-domain evaluation benchmark.

**Key Metrics**:
| Metric | Description | Importance |
|--------|-------------|------------|
| Accuracy | Overall correct predictions | General performance |
| AUROC | Area under ROC curve | Threshold-agnostic |
| TPR@1%FPR | TPR when FPR fixed at 1% | Low false positive scenarios |
| TPR@0.1%FPR | TPR when FPR fixed at 0.1% | Very conservative |

---

## Adversarial Datasets

### 1. Paraphrased AI Text

**Description**: AI-generated text that has been paraphrased to evade detection.

**Methods**:
- Quillbot paraphrasing
- GPT-based rewriting
- Human post-editing

**Sources**:
- Custom generation using paraphrase APIs
- "Humanizer" tool outputs

**Example Construction**:
```python
from transformers import pipeline

# Generate paraphrases of AI text
paraphraser = pipeline("text2text-generation", model="t5-base")

def create_adversarial_dataset(ai_texts):
    adversarial = []
    for text in ai_texts:
        # Multiple paraphrase attempts
        for _ in range(3):
            paraphrased = paraphraser(f"paraphrase: {text}")
            adversarial.append(paraphrased)
    return adversarial
```

---

### 2. Polished/Rewritten Text

**Description**: AI text polished by humans or grammar tools.

**Sources**:
- Grammarly-edited AI text
- Human-revised AI text
- Mixed authorship documents

---

### 3. Humanizer Tool Outputs

**Description**: Text processed through "AI humanizer" services.

**Tools to Evaluate Against**:
- Quillbot
- Undetectable.ai
- StealthWriter
- Humanize AI

**Construction**:
```python
# Manual process:
# 1. Generate AI text
# 2. Process through humanizer tool
# 3. Label as "adversarial_ai"

adversarial_samples = [
    {
        "original_ai": "...",
        "humanized": "...",
        "humanizer_tool": "quillbot",
        "detection_score": ...  # Post-humanization
    }
]
```

---

## Domain-Specific Datasets

### 1. Academic Writing

**Dataset**: `arxiv-ai-generated`

**Description**: AI-generated academic abstracts and introductions.

**Details**:
- **Source**: ArXiv papers
- **AI Models**: GPT-4, Claude
- **Domain**: Physics, CS, Mathematics

**Use Case**: Evaluating detection in formal academic contexts.

---

### 2. Creative Writing

**Dataset**: `writing-prompts-ai`

**Description**: AI-generated creative fiction.

**Details**:
- **Source**: r/WritingPrompts
- **AI Models**: GPT-4, Claude
- **Domain**: Short stories, fiction

---

### 3. Code Documentation

**Dataset**: `code-docs-ai`

**Description**: AI-generated code documentation.

**Details**:
- **Source**: GitHub repositories
- **AI Models**: GPT-4, Copilot
- **Domain**: Programming documentation

---

### 4. News & Journalism

**Dataset**: `news-ai-generated`

**Description**: AI-generated news articles.

**Details**:
- **Source**: News websites, press releases
- **AI Models**: GPT-4, Claude, Jasper
- **Domain**: Journalism, news reporting

---

### 5. Social Media

**Dataset**: `social-media-ai`

**Description**: AI-generated social media content.

**Details**:
- **Source**: Twitter/X, Reddit
- **AI Models**: GPT-4, Claude
- **Domain**: Social media posts, comments

---

## Recommended Dataset Combinations

### For Initial Development

```
Training: HC3 + M4GT-Bench (train split)
Validation: M4GT-Bench (validation split)
Testing: M4GT-Bench (test split) + Deepfake Benchmark
```

### For Robustness Testing

```
Standard: M4GT-Bench (test split)
Adversarial: Paraphrased AI text + Humanizer outputs
Mixed: Partially human-edited AI text
```

### For Production Deployment

```
Training: HC3 + M4GT-Bench + Domain-specific data
Validation: Stratified sample across domains
Testing: Real-world samples + Adversarial
Monitoring: Continuous evaluation on new data
```

---

## Dataset Integration Guide

### Loading Datasets

```python
from datasets import load_dataset
from lume.utils import prepare_detection_pairs

# Load HC3
hc3 = load_dataset("Hello-SimpleAI/HC3", "english")

# Prepare human/AI pairs
pairs = prepare_detection_pairs(
    dataset=hc3["train"],
    human_field="human_answers",
    ai_field="chatgpt_answers",
    text_processor=lambda x: x[0] if isinstance(x, list) else x
)

# Load M4GT-Bench
m4gt = load_dataset("yaful/M4GT-Bench")

# Combine datasets
combined = concatenate_datasets([pairs, m4gt["train"]])
```

### Creating Evaluation Splits

```python
from sklearn.model_selection import train_test_split

def create_evaluation_splits(
    dataset,
    test_size=0.2,
    val_size=0.1,
    stratify_by="source"  # Ensure balanced AI model coverage
):
    # First split: train+val vs test
    train_val, test = train_test_split(
        dataset,
        test_size=test_size,
        stratify=dataset[stratify_by]
    )
    
    # Second split: train vs val
    train, val = train_test_split(
        train_val,
        test_size=val_size / (1 - test_size),
        stratify=train_val[stratify_by]
    )
    
    return {"train": train, "validation": val, "test": test}
```

### Benchmarking Protocol

```python
from lume import LumeOrchestrator
from lume.evaluation import evaluate_detector, BenchmarkResults

def run_benchmark(
    orchestrator: LumeOrchestrator,
    test_data: list[tuple[str, int]],
    benchmark_name: str
) -> BenchmarkResults:
    """
    Run benchmark evaluation.
    
    Args:
        orchestrator: Configured LumeOrchestrator
        test_data: List of (text, label) pairs (0=human, 1=AI)
        benchmark_name: Name for reporting
    
    Returns:
        BenchmarkResults with metrics
    """
    results = evaluate_detector(
        orchestrator=orchestrator,
        texts=[t for t, _ in test_data],
        labels=[l for _, l in test_data],
        metrics=[
            "accuracy",
            "precision",
            "recall",
            "f1",
            "auroc",
            "tpr_at_1_fpr",
            "tpr_at_5_fpr",
            "tpr_at_10_fpr"
        ]
    )
    
    # Save results
    results.save(f"benchmarks/{benchmark_name}_results.json")
    
    return results
```

### Continuous Evaluation

```python
from lume.evaluation import ContinuousEvaluator

# Set up continuous evaluation
evaluator = ContinuousEvaluator(
    orchestrator=orch,
    benchmark_datasets={
        "m4gt_test": m4gt["test"],
        "hc3_test": hc3["test"],
        "adversarial": adversarial_data
    },
    evaluation_schedule="daily",
    alert_thresholds={
        "accuracy": 0.85,
        "tpr_at_1_fpr": 0.50
    }
)

# Run evaluation
results = evaluator.run_all()
evaluator.generate_report("evaluation_report.html")
```

---

## Dataset Statistics Summary

| Dataset | Size | Generators | Domains | Languages | Best For |
|---------|------|------------|---------|-----------|----------|
| M4GT-Bench | 400K | 15+ | 5 | EN | Comprehensive training |
| HC3 | 37K | ChatGPT | 5 | EN, CN | High-quality pairs |
| DetectGPT | 100K | GPT-2/3 | 3 | EN | Statistical methods |
| Turing Bench | 20K | 5+ | 3 | EN | Human comparison |
| MAGE | 50K | 10+ | 4 | EN | Multi-model evaluation |

---

## Citation Guidelines

When using these datasets, please cite the original papers:

```bibtex
@inproceedings{m4gt2023,
  title={M4GT-Bench: A Comprehensive Benchmark for Machine-Generated Text Detection},
  author={Wang, Yuxia and others},
  booktitle={arXiv preprint arXiv:2305.14},
  year={2023}
}

@inproceedings{hc32023,
  title={HC3: Human-ChatGPT Comparison Corpus},
  author={Guo, Biyang and others},
  booktitle={arXiv preprint arXiv:2301.07597},
  year={2023}
}

@inproceedings{detectgpt2023,
  title={DetectGPT: Zero-Shot Machine-Generated Text Detection using Probability Curvature},
  author={Mitchell, Eric and others},
  booktitle={ICLR},
  year={2023}
}
```