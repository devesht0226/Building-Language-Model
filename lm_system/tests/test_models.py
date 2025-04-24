from lm_system.models.model import Model, BigramModel
from lm_system.tokenizer import Tokenizer
import torch
import numpy as np
import pytest
import os
from pathlib import Path


def test_model_getter():
    """Test if models are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Model.get("not_a_model")

    # Test if the available models can be instantiated
    for model_name in Model.available():
        Model.get(model_name)


def test_bigram_model_initialization():
    """Test if the BigramModel initializes correctly"""
    model = Model.get('bigram')
    
    assert isinstance(model, BigramModel)
    assert model.model_name == "bigram"
    assert isinstance(model.bigram_counts, dict) or hasattr(model.bigram_counts, 'default_factory')
    assert isinstance(model.unigram_counts, dict) or hasattr(model.unigram_counts, 'default_factory')
    assert isinstance(model.vocab, set)


def test_bigram_probability_calculation():
    """Test the bigram probability calculation"""
    model = BigramModel()
    
    # Set up a basic vocabulary and counts
    model.vocab = {"<START>", "hello", "world", "<END>", "<UNK>"}
    token1, token2 = 1, 2  # Using token IDs instead of strings
    
    model.bigram_counts[token1][token2] = 2
    model.unigram_counts[token1] = 3
    
    # Test probability calculation
    prob = model.get_probability(token1, token2)
    expected_prob = (2 + 1) / (3 + len(model.vocab))  # Using Laplace smoothing
    assert pytest.approx(prob) == expected_prob


def test_save_load_model(tmp_path):
    """Test saving and loading a model"""
    model = BigramModel()
    
    # Set up some data
    model.vocab = {"<START>", "hello", "world", "<END>", "<UNK>"}
    token1, token2 = 0, 1  # Using token IDs
    
    model.bigram_counts[token1][token2] = 1
    model.unigram_counts[token1] = 1
    
    # Save the model
    save_path = tmp_path / "test_model"
    model.save_model(str(save_path))
    
    # Create a new model and load the saved one
    new_model = BigramModel()
    new_model.load_model(str(save_path))
    
    # Check if the data was loaded correctly
    assert new_model.bigram_counts[token1][token2] == 1
    assert new_model.unigram_counts[token1] == 1
    assert new_model.vocab == model.vocab


def test_call_method():
    """Test the __call__ method that produces logits"""
    model = BigramModel()
    
    # Set up a simple model with vocabulary
    model.vocab = {"<START>", "hello", "world"}
    start_id, hello_id, world_id = 0, 1, 2
    
    # Set up counts where "<START>" is more likely to be followed by "hello" than "world"
    model.bigram_counts[start_id][hello_id] = 9
    model.bigram_counts[start_id][world_id] = 1
    model.unigram_counts[start_id] = 10
    
    # Create input tensor with start token
    input_ids = torch.tensor([[start_id]])
    
    # Get logits
    logits = model(input_ids)
    
    # Verify basic shape
    assert logits.shape == (1, 1, len(model.vocab))  # (batch_size, seq_length, vocab_size)
    
    # Test prediction after start token
    probs = torch.exp(logits[0, 0])  # Convert logits to probabilities
    assert probs[hello_id] > probs[world_id]  # p(hello|<START>) should be > p(world|<START>)