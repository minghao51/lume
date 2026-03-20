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
