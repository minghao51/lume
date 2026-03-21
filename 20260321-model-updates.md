# Model Selection Guide (2026-03-21)

## Overview

This document explains the model choices for Lume AI text detection as of March 2026.

## Default Configuration (default.toml)

### Primary Scorer: Qwen 3.5-2B
- **Model**: `Qwen/Qwen3.5-2B`
- **Parameters**: 2B (dense)
- **Why**: Latest 2026 release, native vision-language architecture, excellent detection accuracy
- **VRAM**: ~1.5GB (4-bit quantized)
- **Use Case**: Primary detection model for production use

### Observer Scorer: SmolLM2-135M
- **Model**: `HuggingFaceTB/SmolLM2-135M-Instruct`
- **Parameters**: 0.135B
- **Why**: Ultra-small model for fast cross-perplexity comparison in BinocularsDetector
- **VRAM**: ~400MB (4-bit quantized)
- **Use Case**: Observer model for BinocularsDetector

## Model Hierarchy

### For Testing
1. **Unit Tests**: `gpt2` (124M) - Only for unit testing, fast download, NOT for production
2. **Integration Tests**: `SmolLM2-135M` - Ultra-small, modern model for quick testing
3. **End-to-End Tests**: `Qwen 3.5-0.8B` - Small but representative

### For Production
1. **Edge AI**: `SmolLM2-135M` or `Qwen 3.5-0.8B` - Mobile, Raspberry Pi
2. **Balanced**: `Qwen 3.5-2B` - Recommended for most use cases
3. **High Accuracy**: `Qwen 3.5-27B` or `Llama 3.1-8B` - When resources aren't constrained

## Why Qwen 3.5 Series?

The **Qwen 3.5** series (released February 2026) represents state-of-the-art in AI text detection:

1. **Hybrid Architecture**: Gated Delta Networks + sparse MoE for high efficiency
2. **Modern Training**: Trained on data that represents current AI-generated text patterns
3. **Multilingual**: 201 languages support
4. **Massive Context**: 262K tokens native, 1M tokens extended

### Small Series Variants
- **Qwen3.5-0.8B**: ~600MB VRAM, edge AI specialist
- **Qwen3.5-2B**: ~1.5GB VRAM, best balance
- **Qwen3.5-9B**: ~4GB VRAM, high accuracy

## Why SmolLM2-135M?

**SmolLM2** is Hugging Face's ultra-small model series optimized for on-device performance:

1. **Extreme Efficiency**: Only 400MB VRAM (4-bit)
2. **Fast Inference**: Suitable for real-time detection
3. **Modern Architecture**: Trained in 2025 with current AI text patterns
4. **Cross-Family**: Different architecture from Qwen, ideal for BinocularsDetector

## Legacy Models (Not Recommended)

The following models are included for backward compatibility but NOT recommended:

- `gpt2` (2019): Only for unit testing, doesn't represent modern AI text
- `Llama 2` series (2023): Outperformed by Llama 3.x
- `Qwen 2` series (2024): Outperformed by Qwen 3.x

## Testing Strategy

### Unit Tests (tests/scorers/test_transformer_scorer.py)
- **Model**: `gpt2`
- **Reason**: Fast download (124MB), already cached on most systems
- **Purpose**: Test API functionality, not detection accuracy

### Integration Tests (tests/test_integration.py)
- **Model**: `SmolLM2-135M` or `Qwen 3.5-0.8B`
- **Reason**: Modern models representative of production use
- **Purpose**: Test detection accuracy with real-world models

### Production
- **Model**: `Qwen 3.5-2B` (primary) + `SmolLM2-135M` (observer)
- **Reason**: Best balance of accuracy and speed
- **Purpose**: Real AI text detection in production

## VRAM Requirements

| Model | FP16 | 8-bit | 4-bit |
|-------|------|-------|-------|
| SmolLM2-135M | ~500MB | ~400MB | ~300MB |
| Qwen 3.5-0.8B | ~1.6GB | ~1GB | ~600MB |
| Qwen 3.5-2B | ~4GB | ~2.5GB | ~1.5GB |
| Qwen 3.5-9B | ~18GB | ~10GB | ~5GB |
| Qwen 3.5-27B | ~54GB | ~30GB | ~15GB |

## Model Download

### Qwen 3.5 Models
```bash
# Via huggingface-cli
huggingface-cli download Qwen/Qwen3.5-2B --local-dir ./models/Qwen3.5-2B

# Via Python
from transformers import AutoModel, AutoTokenizer
model = AutoModel.from_pretrained("Qwen/Qwen3.5-2B")
```

### SmolLM2 Models
```bash
# Via huggingface-cli
huggingface-cli download HuggingFaceTB/SmolLM2-135M-Instruct --local-dir ./models/SmolLM2-135M

# Via Python
from transformers import AutoModel, AutoTokenizer
model = AutoModel.from_pretrained("HuggingFaceTB/SmolLM2-135M-Instruct")
```

## References

- [Qwen 3.5 Blog Post](https://qwen.ai/blog?id=qwen3.5)
- [Qwen 3.5 HuggingFace](https://huggingface.co/Qwen)
- [SmolLM2 HuggingFace](https://huggingface.co/HuggingFaceTB)
- [SmolLM2 Paper](https://arxiv.org/abs/2410.01018)
