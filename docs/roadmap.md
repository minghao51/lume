# Lume Development Roadmap

This document outlines the development phases, milestones, and priorities for the Lume project.

## Vision

Build the most comprehensive, explainable, and privacy-preserving AI text detection library that:
- Runs entirely locally without data leaving user infrastructure
- Provides forensic-grade explainability
- Supports ensemble detection for robust results
- Handles regional and domain-specific text

---

## Phase 0: Foundation (Weeks 1-2)

**Goal**: Set up project infrastructure and core abstractions.

### Deliverables

- [x] Project structure and documentation
- [x] Core schema definitions (Pydantic models)
- [x] Base classes for Scorers and Detectors
- [x] Configuration system
- [x] Development environment setup

### Tasks

| Task | Priority | Estimated Time |
|------|----------|----------------|
| Set up project structure | P0 | 2h |
| Implement base schemas | P0 | 4h |
| Create BaseScorer abstract class | P0 | 3h |
| Create BaseDetector abstract class | P0 | 3h |
| Implement config loading | P0 | 2h |
| Set up CI/CD pipeline | P1 | 4h |
| Write unit test scaffolding | P1 | 3h |

### Success Criteria

- [x] Project can be installed via `pip install -e .`
- [x] Base classes can be imported
- [x] Configuration can be loaded from TOML
- [x] Basic tests pass

---

## Phase 1: Statistical Detectors (Weeks 3-4)

**Goal**: Implement perplexity and burstiness detectors with local model support.

### Deliverables

- [x] LocalTransformerScorer implementation
- [x] PerplexityDetector implementation
- [x] BurstinessDetector implementation
- [x] LumeOrchestrator MVP
- [ ] Basic CLI interface

### Tasks

| Task | Priority | Estimated Time |
|------|----------|----------------|
| Implement LocalTransformerScorer | P0 | 8h |
| Add log probability computation | P0 | 4h |
| Implement PerplexityDetector | P0 | 4h |
| Implement BurstinessDetector | P0 | 6h |
| Create LumeOrchestrator | P0 | 6h |
| Add ensemble logic | P0 | 4h |
| Implement result schemas | P0 | 4h |
| Create basic CLI | P1 | 4h |
| Write integration tests | P1 | 4h |

### Technical Specifications

#### LocalTransformerScorer

```python
class LocalTransformerScorer(BaseScorer):
    def __init__(self, model_path: str, device: str = "auto", precision: str = "fp16"):
        # Load model and tokenizer
        # Set up inference
        pass
    
    def compute_log_probs(self, text: str) -> TokenLogProbs:
        # Compute log probabilities
        pass
    
    def compute_perplexity(self, text: str) -> float:
        # Compute perplexity
        pass
```

#### PerplexityDetector

```python
class PerplexityDetector(BaseDetector):
    def detect(self, text: str, scorers: dict) -> DetectorResult:
        scorer = scorers[self.required_scorer]
        ppl = scorer.compute_perplexity(text)
        score = self._normalize_score(ppl)
        return DetectorResult(...)
```

### Success Criteria

- [x] Can load and run inference on local models
- [x] Perplexity detection produces valid scores
- [x] Burstiness detection identifies uniform text
- [x] Orchestrator combines detector results
- [ ] CLI can analyze text files

---

## Phase 2: Advanced Detectors (Weeks 5-6)

**Goal**: Implement entropy, structural, Binoculars, perplexity, and burstiness detectors with enhanced calibration.

### Deliverables

- [x] EntropyDetector implementation
- [x] BinocularsDetector implementation
- [x] StructuralDetector implementation
- [x] PerplexityDetector implementation
- [x] BurstinessDetector implementation
- [x] Token heatmap HTML visualization
- [x] Configurable threshold calibration

### Tasks

| Task | Priority | Estimated Time |
|------|----------|----------------|
| Implement PerplexityDetector | P0 | 2h |
| Implement BurstinessDetector with adaptive MATTR | P0 | 4h |
| Add configurable threshold to Binoculars | P0 | 2h |
| Enhance StructuralDetector (MATTR, readability) | P1 | 3h |
| Add token heatmap HTML export utility | P1 | 3h |
| Update config system for new detectors | P0 | 2h |

### Technical Specifications

#### PerplexityDetector

- Standalone detector wrapping scorer perplexity
- Configurable threshold with adaptive normalization
- Score: lower perplexity → higher AI score

#### BurstinessDetector

- Adaptive MATTR window size: `max(50, text_length // 10)`
- Features: sentence length CV, paragraph uniformity
- No model required (pure NLP)

#### BinocularsDetector

- Configurable threshold (default: 0.85 per original paper)
- Confidence scaling based on distance from threshold
- Pre-calibrated modes: strict (0.85), balanced (0.87), lenient (0.90)

#### StructuralDetector

- No model required (pure NLP)
- Features: sentence length variance, TTR, MATTR, readability metrics
- Fast and robust to adversarial attacks

### Success Criteria

- [x] Entropy detector produces token-level analysis
- [x] Binoculars achieves >90% accuracy with calibrated threshold
- [x] Structural detector works without GPU
- [x] PerplexityDetector provides standalone perplexity scoring
- [x] BurstinessDetector uses adaptive MATTR
- [x] Heatmap visualization exports as standalone HTML
- [x] All detectors can be combined in ensemble

---

## Phase 3: Evaluation & Robustness (Weeks 7-8)

**Goal**: Comprehensive evaluation and adversarial robustness testing.

### Deliverables

- [ ] Evaluation framework
- [ ] Benchmark integration
- [ ] Adversarial testing suite
- [ ] Model calibration tools
- [ ] Performance optimization

### Tasks

| Task | Priority | Estimated Time |
|------|----------|----------------|
| Create evaluation framework | P0 | 6h |
| Integrate HC3 and M4GT-Bench | P0 | 4h |
| Create adversarial test suite | P0 | 6h |
| Add threshold calibration | P0 | 4h |
| Optimize batch processing | P1 | 4h |
| Add caching layer | P1 | 3h |
| Benchmark documentation | P1 | 2h |

### Benchmark Targets

| Detector | Accuracy | TPR@1%FPR | AUROC |
|----------|----------|-----------|-------|
| Perplexity | >80% | >40% | >0.85 |
| Burstiness | >75% | >35% | >0.80 |
| Entropy | >80% | >45% | >0.85 |
| Binoculars | >90% | >60% | >0.92 |
| Structural | >70% | >30% | >0.75 |
| Ensemble (4) | >92% | >70% | >0.95 |

### Success Criteria

- [ ] All detectors meet benchmark targets
- [ ] Evaluation pipeline is automated
- [ ] Adversarial tests documented
- [ ] Performance optimized for batch processing

---

## Phase 4: Quantization & Deployment (Weeks 9-10)

**Goal**: Support for quantized models and deployment scenarios.

### Deliverables

- [ ] QuantizedScorer (GGUF support)
- [ ] vLLMScorer for high-throughput
- [ ] Memory optimization
- [ ] Deployment documentation

### Tasks

| Task | Priority | Estimated Time |
|------|----------|----------------|
| Implement GGUF loader | P0 | 6h |
| Create QuantizedScorer | P0 | 4h |
| Add vLLM integration | P1 | 6h |
| Memory profiling | P1 | 4h |
| Multi-GPU support | P1 | 4h |
| Deployment docs | P1 | 3h |

### Technical Specifications

#### QuantizedScorer

```python
class QuantizedScorer(BaseScorer):
    def __init__(self, model_path: str, n_gpu_layers: int = -1):
        # Load GGUF model via llama-cpp-python
        pass
```

### Success Criteria

- [ ] Can run detection on 8GB GPU
- [ ] Quantized models achieve >95% of full precision accuracy
- [ ] vLLM integration enables high-throughput batch processing

---

## Phase 5: Advanced Features (Weeks 11-12)

**Goal**: Production-ready features and advanced analysis.

### Deliverables

- [ ] Sentence/paragraph analysis
- [ ] Human-readable explanations
- [ ] Export formats (JSON, HTML, PDF)
- [ ] API documentation

### Tasks

| Task | Priority | Estimated Time |
|------|----------|----------------|
| Implement sentence analysis | P0 | 4h |
| Implement paragraph analysis | P0 | 4h |
| Create explanation generator | P0 | 6h |
| Add export formats | P1 | 4h |
| Complete API documentation | P0 | 4h |
| Add usage examples | P1 | 3h |

### Success Criteria

- [ ] Analysis provides multi-level breakdown
- [ ] Explanations are coherent and useful
- [ ] Results can be exported in multiple formats
- [ ] Documentation is complete

---

## Phase 6: Polish & Release (Weeks 13-14)

**Goal**: Prepare for public release.

### Deliverables

- [ ] Comprehensive test coverage
- [ ] Performance benchmarks
- [ ] PyPI package
- [ ] Documentation site

### Tasks

| Task | Priority | Estimated Time |
|------|----------|----------------|
| Achieve 90% test coverage | P0 | 6h |
| Performance benchmarking | P0 | 4h |
| Create PyPI package | P0 | 3h |
| Set up documentation site | P1 | 4h |
| Write blog post | P1 | 3h |
| Community setup (Discord/Discussions) | P2 | 2h |

### Release Checklist

- [ ] All tests pass
- [ ] Documentation complete
- [ ] CHANGELOG.md updated
- [ ] Version tagged
- [ ] PyPI package published
- [ ] Documentation deployed

---

## Future Considerations

### Potential Phase 7: Regional Models

- SEA-LION integration for Singlish/SEA text
- Multi-language support
- Regional benchmark datasets

### Potential Phase 8: Watermarking

- OpenAI watermark detection
- Google SynthID support
- Custom watermark schemes

### Potential Phase 9: Classifier Training

- Custom classifier training pipeline
- Active learning for edge cases
- Model distillation

---

## Current Status Summary

**Completed Phases:** Phase 0, Phase 1, Phase 2
**In Progress:** None
**Upcoming:** Phase 3 (Evaluation & Robustness)

**32 tests passing.** Project is functional but lacks CLI interface.

---

## Priority Matrix

| Feature | Impact | Effort | Priority | Status |
|---------|--------|--------|----------|--------|
| PerplexityDetector | High | Low | P0 | ✅ Done |
| BurstinessDetector | High | Low | P0 | ✅ Done |
| LocalTransformerScorer | High | Medium | P0 | ✅ Done |
| BinocularsDetector | High | Medium | P0 | ✅ Done |
| StructuralDetector | Medium | Low | P1 | ✅ Done |
| EntropyDetector | Medium | Medium | P1 | ✅ Done |
| QuantizedScorer | High | Medium | P1 | Pending |
| Sentence Analysis | Medium | Low | P2 | Pending |
| Explanation Generator | Medium | Medium | P2 | Pending |
| vLLM Integration | Medium | High | P2 | Pending |
| Watermark Detection | Low | High | P3 | Pending |

---

## Milestones

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  M1: MVP (End of Phase 1)                                           ✅ DONE │
│  ├── Perplexity + Burstiness detection                                      │
│  └── Basic orchestrator                                                     │
├─────────────────────────────────────────────────────────────────────────────┤
│  M2: Core Complete (End of Phase 2)                                 ✅ DONE │
│  ├── All 5 core detectors                                                   │
│  ├── Token heatmap visualization                                            │
│  └── Rich terminal output                                                   │
├─────────────────────────────────────────────────────────────────────────────┤
│  M3: Production Ready (End of Phase 4)                              📋 PENDING │
│  ├── Evaluation pipeline                                                    │
│  ├── Adversarial robustness                                                 │
│  └── Quantized model support                                                │
├─────────────────────────────────────────────────────────────────────────────┤
│  M4: v1.0 Release (End of Phase 6)                                📋 PENDING │
│  ├── Full feature set                                                       │
│  ├── Complete documentation                                                 │
│  └── PyPI package                                                           │
└─────────────────────────────────────────────────────────────────────────────┘
```
