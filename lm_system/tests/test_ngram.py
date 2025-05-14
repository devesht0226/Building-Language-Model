"""Tests for the NgramModel implementation."""

import pytest
import torch
import numpy as np
import json
import yaml
from pathlib import Path
from unittest.mock import patch, MagicMock

from lm_system.models.ngram import NgramModel, LAPLACE_SMOOTHING, STUPID_BACKOFF, EPSILON
from lm_system.dataset import Dataset
from lm_system.tokenizer import Tokenizer


def test_ngram_initialization():
    """Test if NgramModel initializes with various configurations."""
    # Test with Laplace smoothing
    model1 = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    
    assert model1.model_name == "ngram"
    assert model1.n == 2
    assert model1.smoothing_method == LAPLACE_SMOOTHING
    assert model1.smoothing_params["alpha"] == 1.0
    
    # Test with Stupid Backoff
    model2 = NgramModel(n=3, tokenizer_type="whitespace", smoothing_method=STUPID_BACKOFF)
    assert model2.model_name == "ngram"
    assert model2.n == 3
    assert model2.smoothing_method == STUPID_BACKOFF
    assert model2.smoothing_params["lambda"] == 0.4
    
    # Test with invalid smoothing method
    with pytest.raises(ValueError):
        NgramModel(n=2, tokenizer_type="whitespace", smoothing_method="invalid")


def test_ngram_counting():
    """Test n-gram counting functionality."""
    model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    
    # Test unigram counting
    model._update_ngram_count((1,), 5)
    assert model._get_ngram_count((1,)) == 5
    
    # Test bigram counting
    model._update_ngram_count((1, 2), 3)
    assert model._get_ngram_count((1, 2)) == 3
    
    # Test updating existing counts
    model._update_ngram_count((1,), 2)
    assert model._get_ngram_count((1,)) == 7
    
    # Test non-existent n-grams
    assert model._get_ngram_count((5,)) == 0


def test_laplace_smoothing():
    """Test Laplace smoothing probability calculations."""
    model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    
    # Setup a minimal test case
    model.vocab = {0, 1, 2}  # 3 tokens in vocabulary
    
    # Add simple counts
    model._update_ngram_count((0,), 10)  # Token 0 appears 10 times
    model._update_ngram_count((1,), 5)   # Token 1 appears 5 times
    model._update_ngram_count((0, 1), 4) # Token 0 followed by 1 appears 4 times
    
    # Test bigram probability with Laplace smoothing
    prob = model._laplace_smoothing((0,), 1)
    # Expected: (count(0,1) + alpha) / (count(0) + alpha * |V|)
    expected = (4 + 1.0) / (10 + 1.0 * 3)
    assert pytest.approx(prob) == expected
    
    # Test unigram probability (no context)
    prob_unigram = model._laplace_smoothing((), 1)
    # Expected: (count(1) + alpha) / (total_tokens + alpha * |V|)
    expected_unigram = (5 + 1.0) / (10 + 5 + 1.0 * 3)
    assert pytest.approx(prob_unigram) == expected_unigram


def test_stupid_backoff():
    """Test Stupid Backoff probability calculations."""
    model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=STUPID_BACKOFF)
    
    # Setup a minimal test case
    model.vocab = {0, 1, 2}
    
    # Add simple counts
    model._update_ngram_count((0,), 10)  # Token 0 appears 10 times 
    model._update_ngram_count((1,), 5)   # Token 1 appears 5 times
    model._update_ngram_count((0, 1), 4) # Token 0 followed by 1 appears 4 times
    
    # Test when bigram exists
    prob = model._stupid_backoff((0,), 1)
    expected = 4 / 10  # count(0,1) / count(0)
    assert pytest.approx(prob) == expected
    
    # Test backoff to unigram when bigram doesn't exist
    prob_backoff = model._stupid_backoff((0,), 2)
    lambda_val = model.smoothing_params["lambda"]
    # We back off to unigram probability of token 2
    expected_backoff = lambda_val * (model._get_ngram_count((2,)) + EPSILON) / (10 + 5 + EPSILON)
    assert pytest.approx(prob_backoff) == expected_backoff
    
    # Test extreme case with zero counts
    prob_zero = model._stupid_backoff((5,), 6)  # Neither exists
    # Should back off to unigram, which is also zero, but uses EPSILON to avoid division by zero
    assert prob_zero > 0  # Should be small but positive


def test_get_probability_method():
    """Test if get_probability correctly calls the right smoothing method."""
    # Test with Laplace smoothing
    model_laplace = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    model_laplace.vocab = {0, 1, 2}
    model_laplace._update_ngram_count((0,), 5)
    model_laplace._update_ngram_count((0, 1), 2)
    
    # Get probability using Laplace smoothing directly and through get_probability
    direct_prob = model_laplace._laplace_smoothing((0,), 1)
    method_prob = model_laplace.get_probability((0,), 1)
    assert direct_prob == method_prob
    
    # Test with Stupid Backoff
    model_backoff = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=STUPID_BACKOFF)
    model_backoff.vocab = {0, 1, 2}
    model_backoff._update_ngram_count((0,), 5)
    model_backoff._update_ngram_count((0, 1), 2)
    
    # Get probability using Stupid Backoff directly and through get_probability
    direct_prob = model_backoff._stupid_backoff((0,), 1)
    method_prob = model_backoff.get_probability((0,), 1)
    assert direct_prob == method_prob


def test_call_method_shape():
    """Test the shape of output from the __call__ method."""
    model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    model.vocab = {0, 1, 2}  # 3 tokens
    
    # Create a simple input tensor
    input_ids = torch.tensor([[0, 1], [1, 2]])  # batch_size=2, seq_length=2
    
    # Get logits
    logits = model(input_ids)
    
    # Check shape: (batch_size, seq_length, vocab_size)
    assert logits.shape == (2, 2, 3)
    
    # Check that values are log probabilities (sum of exp of logits for each position ≈ 1)
    for b in range(2):
        for s in range(2):
            probs = torch.exp(logits[b, s])
            assert pytest.approx(torch.sum(probs).item(), abs=1e-5) == 1.0


def test_save_load(tmp_path):
    """Test saving and loading model functionality."""
    # Create a model with simple counts
    model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    model.vocab = {0, 1, 2}
    model._update_ngram_count((0,), 5)
    model._update_ngram_count((0, 1), 2)
    
    # Generate a trained model name
    model.trained_model_name = "test-ngram-2-test-whitespace-laplace-3"
    
    # Mock the cfg paths to point to the temporary directory
    with patch('lm_system.models.ngram.cfg.MODEL_PATH', tmp_path):
        # Save the model
        model.save()
        
        # Check that the files exist
        model_dir = tmp_path / model.model_name
        model_file = model_dir / f"{model.trained_model_name}_model.pkl"
        config_dir = tmp_path / "config"
        config_file = config_dir / f"{model.trained_model_name}.yaml"
        
        assert model_file.exists()
        assert config_file.exists()
        
        # Create a new model and load the saved one
        new_model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
        new_model.trained_model_name = model.trained_model_name
        new_model.load()
        
        # Check that the counts were loaded correctly
        assert new_model._get_ngram_count((0,)) == 5
        assert new_model._get_ngram_count((0, 1)) == 2
        assert new_model.vocab == {0, 1, 2}


def test_tokenize_decode():
    """Test tokenize and decode methods."""
    # Initialize model with mocked tokenizer
    model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    
    # Mock the tokenizer
    mock_tokenizer = MagicMock()
    mock_tokenizer.tokenize.return_value = [1, 2, 3]
    mock_tokenizer.decode.return_value = "test text"
    model.tokenizer = mock_tokenizer
    
    # Test tokenize method
    tokens = model.tokenize("test input")
    assert tokens == [1, 2, 3]
    mock_tokenizer.tokenize.assert_called_once_with("test input")
    
    # Test decode method
    text = model.decode([1, 2, 3])
    assert text == "test text"
    mock_tokenizer.decode.assert_called_once_with([1, 2, 3])


def test_generate():
    """Test text generation functionality."""
    model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    
    # Mock the tokenizer and predict_next_token methods
    model.tokenize = MagicMock(return_value=[0, 1])
    model.predict_next_token = MagicMock(side_effect=[2, 3, 4])
    model.decode = MagicMock(return_value="generated text")
    
    # Test generation with default parameters
    result = model.generate("test prompt")
    assert result == "generated text"
    assert model.tokenize.call_count == 1
    assert model.predict_next_token.call_count == 20  # Default max_length=20
    
    # Reset mocks
    model.tokenize.reset_mock()
    model.predict_next_token.reset_mock()
    
    # Test generation with custom max_length
    result = model.generate("test prompt", max_length=3)
    assert result == "generated text"
    assert model.tokenize.call_count == 1
    assert model.predict_next_token.call_count == 3


def test_evaluate(monkeypatch):
    """Test the evaluate method with a mock dataset."""
    # Create a simple model
    model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    model.vocab = {0, 1, 2, 3}  # Different tokens
    
    # Set up simple counts
    model._update_ngram_count((0,), 10)
    model._update_ngram_count((1,), 5)
    model._update_ngram_count((2,), 5)
    model._update_ngram_count((0, 1), 8)
    model._update_ngram_count((0, 2), 2)
    
    # Mock dataset and tokenizer
    class MockDataset:
        def __iter__(self):
            # Return two simple documents
            return iter(["first document", "second document"])
    
    class MockTokenizer:
        def tokenize_with_markers(self, text):
            # Simple tokenization returning the same sequence for any input
            return [0, 1, 2, 3]
    
    # Patch the Dataset.get method to return our mock dataset
    def mock_get(dataset_name):
        return MockDataset()
    
    monkeypatch.setattr(Dataset, "get", mock_get)
    
    # Run evaluation
    metrics = model.evaluate("dummy_dataset", MockTokenizer())
    
    # Check that the metrics dictionary has the expected keys
    assert "perplexity" in metrics
    assert "avg_log_likelihood" in metrics
    assert "total_tokens" in metrics
    assert metrics["total_tokens"] == 6  # 3 tokens per document (excluding first token) * 2 documents


def test_harry_potter_dataset():
    """Test using the Harry Potter dataset for training and evaluation."""
    # Skip test if Harry Potter dataset is not available
    if "harry-potter" not in Dataset.available():
        pytest.skip("Harry Potter dataset not available")
    
    # Setup a minimal model for testing with the dataset
    model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
    tokenizer = Tokenizer.get("whitespace")
    
    # Mock the actual training to avoid long computation
    with patch.object(model, '_update_ngram_count'), \
         patch.object(model, 'save'):
        
        # Test training on Harry Potter
        model.train("harry-potter", tokenizer)
        
        # Verify trained_model_name format
        assert "ngram-2-harry-potter-whitespace-laplace" in model.trained_model_name 