from lm_system.tokenizer import Tokenizer
import pytest
import torch

def test_tokenizer_getter():
    """Test if tokenizers are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Tokenizer.get("not_a_tokenizer")

    for tokenizer_name in Tokenizer.available():
        Tokenizer.get(tokenizer_name)

def test_batch_encoding():
    """ TODO """
    assert True

def test_whitespace():
    """Test if the whitespace tokenizer works as expected"""
    tokenizer = Tokenizer.get('whitespace')
    tokens = tokenizer._tokenize("the quick brown fox")  # internal method returns list
    assert tokens == ["the", "quick", "brown", "fox"]

