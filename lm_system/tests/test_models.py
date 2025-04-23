from lm_system.models.model import Model, BigramModel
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
    assert model.vocab_size == 0
    assert len(model.bigram_counts) == 0
    assert len(model.unigram_counts) == 0


def test_bigram_probability_calculation():
    """Test the bigram probability calculation with Laplace smoothing"""
    model = BigramModel()
    
    # Set up a basic vocabulary and counts
    model.vocab_size = 5
    model.bigram_counts["hello"]["world"] = 2
    model.unigram_counts["hello"] = 3
    
    # Test probability calculation
    prob = model.get_bigram_probability("hello", "world")
    expected_prob = (2 + 1) / (3 + 5)  # (count(hello, world) + 1) / (count(hello) + V)
    assert pytest.approx(prob) == expected_prob
    
    # Test unseen bigram
    prob_unseen = model.get_bigram_probability("hello", "unseen")
    expected_prob_unseen = 1 / (3 + 5)  # (0 + 1) / (count(hello) + V)
    assert pytest.approx(prob_unseen) == expected_prob_unseen


def test_bigram_training():
    """Test the bigram model training on a small example"""
    model = BigramModel()
    
    # Create sample tokenized text
    tokenized_text = [
        ["the", "quick", "brown", "fox"],
        ["the", "lazy", "dog"]
    ]
    
    # Train the model
    model._train(tokenized_text)
    
    # Check if counts are updated correctly
    assert model.bigram_counts["<START>"]["the"] == 2
    assert model.bigram_counts["the"]["quick"] == 1
    assert model.bigram_counts["the"]["lazy"] == 1
    assert model.bigram_counts["fox"]["<END>"] == 1
    assert model.bigram_counts["dog"]["<END>"] == 1
    
    assert model.unigram_counts["<START>"] == 2
    assert model.unigram_counts["the"] == 2
    assert model.unigram_counts["quick"] == 1


def test_text_generation():
    """Test text generation functionality"""
    model = BigramModel()
    
    # Set up a deterministic model
    model.vocab_size = 3
    model.bigram_counts["<START>"]["hello"] = 1
    model.bigram_counts["hello"]["world"] = 1
    model.bigram_counts["world"]["<END>"] = 1
    
    model.unigram_counts["<START>"] = 1
    model.unigram_counts["hello"] = 1
    model.unigram_counts["world"] = 1
    
    # Mock the _sample_next_word method to make it deterministic
    def deterministic_sample(current_word):
        if current_word == "<START>":
            return "hello"
        elif current_word == "hello":
            return "world"
        else:
            return "<END>"
    
    # Store the original method
    original_sample = model._sample_next_word
    # Replace with our deterministic version
    model._sample_next_word = deterministic_sample
    
    # Test generation
    generated = model.generate_text(start_token="<START>")
    assert generated == "hello world"
    
    # Restore the original method
    model._sample_next_word = original_sample


def test_save_load_model(tmp_path):
    """Test saving and loading a model"""
    model = BigramModel()
    
    # Set up some data
    model.vocab_size = 3
    model.bigram_counts["<START>"]["hello"] = 1
    model.bigram_counts["hello"]["world"] = 1
    model.unigram_counts["<START>"] = 1
    model.unigram_counts["hello"] = 1
    model.vocab = {"<START>", "hello", "world", "<END>", "<UNK>"}
    model.token_to_id = {"<START>": 0, "<END>": 1, "<UNK>": 2, "hello": 3, "world": 4}
    model.id_to_token = {0: "<START>", 1: "<END>", 2: "<UNK>", 3: "hello", 4: "world"}
    
    # Save the model
    save_path = tmp_path / "test_model"
    model.save_model(str(save_path))
    
    # Create a new model and load the saved one
    new_model = BigramModel()
    new_model.load_model(str(save_path))
    
    # Check if the data was loaded correctly
    assert new_model.vocab_size == model.vocab_size
    assert new_model.bigram_counts["<START>"]["hello"] == 1
    assert new_model.bigram_counts["hello"]["world"] == 1
    assert new_model.unigram_counts["<START>"] == 1
    assert new_model.unigram_counts["hello"] == 1
    assert new_model.vocab == model.vocab
    assert new_model.token_to_id == model.token_to_id
    assert new_model.id_to_token == model.id_to_token


def test_call_method():
    """Test the __call__ method that produces logits"""
    model = BigramModel()
    
    # Set up a simple model
    model.vocab_size = 3
    model.vocab = {"<START>", "hello", "world"}
    model.token_to_id = {"<START>": 0, "hello": 1, "world": 2}
    model.id_to_token = {0: "<START>", 1: "hello", 2: "world"}
    
    # Set up bigram counts where "<START>" is more likely to be followed by "hello" than "world"
    model.bigram_counts["<START>"]["hello"] = 9
    model.bigram_counts["<START>"]["world"] = 1
    
    # Set up unigram counts
    model.unigram_counts["<START>"] = 10
    
    # Create input tensor with just the start token
    input_ids = torch.tensor([[0]])  # [<START>]
    
    # Get logits
    logits = model(input_ids)
    
    # Verify basic shape
    assert logits.shape == (1, 1, 3)  # (batch_size, seq_length, vocab_size)
    
    # Now test a longer sequence to check next token prediction
    input_ids = torch.tensor([[0, 1]])  # [<START>, hello]
    logits = model(input_ids)
    
    # Check shape
    assert logits.shape == (1, 2, 3)  # (batch_size, seq_length, vocab_size)
    
    # The probability for "hello" after "<START>" should be higher than for "world" after "<START>"
    # This affects position 1 in the output (which is what we're predicting for the input at position 0)
    hello_idx = model.token_to_id["hello"]
    world_idx = model.token_to_id["world"]
    
    # Get the log probabilities at position 1
    hello_log_prob = logits[0, 1, hello_idx].item()
    world_log_prob = logits[0, 1, world_idx].item()
    
    # Check that p(<START> -> hello) > p(<START> -> world)
    assert hello_log_prob > world_log_prob 