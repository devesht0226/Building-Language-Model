from lm_system.tokenizer import Tokenizer
import pytest
import torch

def test_tokenizer_getter():
    """Test if tokenizers are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Tokenizer.get("not_a_tokenizer")

    # TODO changed due to configuration, update test to reflect this. 
    for tokenizer_name in Tokenizer.available():
        Tokenizer.get(tokenizer_name)

def test_batch_encoding():
    """ TODO """
    assert True

def test_whitespace():
    """Test if the whitespace tokenizer works as expected"""
    tokenizer = Tokenizer.get('whitespace-dev-100')
    test_text = "the quick brown fox"
    
    # Test the internal _tokenize method which returns raw tokens
    raw_tokens = tokenizer._tokenize(test_text)
    assert raw_tokens == ["the", "quick", "brown", "fox"]
    
    # Test the __call__ method which returns BatchEncoding
    encoding = tokenizer(test_text)
    assert isinstance(encoding["input_ids"], torch.Tensor)
    assert isinstance(encoding["attention_mask"], torch.Tensor)
    
    # Print debug information
    print("Input IDs:", encoding["input_ids"].tolist())
    
    # Decode back to tokens
    tokens = tokenizer.decode(encoding)
    print("Decoded tokens:", tokens)
    assert tokens == ["the", "quick", "brown", "fox"]
    tokenizer = Tokenizer.get('whitespace') # TODO fails probabaly, update to load via 'trained_tok_name"
    tokens = tokenizer._tokenize("the quick brown fox")  # internal method returns list
    assert tokens == ["the", "quick", "brown", "fox"]

# TODO make test for training whitespace tokenizer
# data = "lorem impsum"
# check if files are there
# check if vocabulary is correct

# TODO
# Test creating a dummy tokenizer whitespace-dev-100 (all files there, all files correct)
# Test what when files are already there/not there/ parent directories don't exist
# Test loading the config: Tokenizer.available() returns `whitespace-dev-100` if and only if the files (config, vocab) are there