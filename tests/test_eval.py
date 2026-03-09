import pytest
from src.metrics import MetricsEvaluator
from src.llm_judge import LLMJudge

# Initialize once for all tests to save time
metrics = MetricsEvaluator()
judge = LLMJudge()

def test_wer_exact_match():
    """Tests that Word Error Rate is 0.0 for identical strings."""
    score = metrics.calculate_wer("Hello world", "Hello world")
    assert score == 0.0

def test_wer_complete_mismatch():
    """Tests that Word Error Rate penalizes completely wrong text."""
    score = metrics.calculate_wer("Hello world", "Goodbye universe")
    assert score > 0.0

def test_semantic_similarity_high():
    """Tests that similar meanings score high, even with different words."""
    score = metrics.calculate_similarity(
        "The car is incredibly fast.", 
        "The automobile is very quick."
    )
    assert score > 0.8  # Should be highly similar

def test_deterministic_hallucination_judge():
    """
    Tests that the LLM judge correctly identifies a hallucination 
    and outputs the strict binary 1.
    """
    truth = "The dog walked in the park."
    hallucination = "The dog flew a spaceship to Mars."
    
    score = judge.evaluate_hallucination(truth, hallucination)
    assert score == 1  # 1 means hallucination detected