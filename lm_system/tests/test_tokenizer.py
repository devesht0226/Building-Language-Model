from lm_system.tokenizer import Tokenizer
import pytest
import torch

def test_tokenizer_getter():
    """Test if tokenizers are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Tokenizer.get("not_a_tokenizer")

    # TODO changed due to configuration, update test to reflect this. 
    """for tokenizer_name in Tokenizer.available():
        #Tokenizer.get(tokenizer_name)
        Tokenizer.get(tokenizer_name, trained_tok_name=tokenizer_name)"""
    # Test each available trained tokenizer configuration
    for trained_tok_name in Tokenizer.available():
        # Extract base tokenizer name (e.g., 'bpe' from 'bpe-dev-2000')
        base_tokenizer_name = trained_tok_name.split('-')[0]
        # Create tokenizer with the trained configuration
        Tokenizer.get(base_tokenizer_name, trained_tok_name=trained_tok_name)

def test_batch_encoding():
    """ TODO """
    assert True

def test_whitespace():
    """Test if the whitespace tokenizer works as expected"""
    tokenizer = Tokenizer.get('whitespace')
    #tokenizer = Tokenizer.get('whitespace-dev-100')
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
    tokenizer = Tokenizer.get('whitespace', trained_tok_name='whitespace')
    tokens = tokenizer._tokenize("the quick brown fox")  # internal method returns list
    assert tokens == ["the", "quick", "brown", "fox"]

def test_rulebasedbank(): #rule-based-tokenizer
    """Test if the rulebased tokenizer works as expected"""
    tok = Tokenizer.get("rulebased")
    text = "He can't visit John's house, can he?"
    raw = tok._tokenize(text)
    assert raw == ["He", "ca", "n't", "visit", "John", "'s", "house", ",", "can", "he", "?"]
    enc = tok(text)
    assert isinstance(enc["input_ids"], torch.Tensor)
    assert isinstance(enc["attention_mask"], torch.Tensor)
    assert tok.decode(enc) == raw

def test_bpetokenizer():
    """Test if the BPE tokenizer works as expected (default, no training)."""
    tok = Tokenizer.get("bpe")
    
    # Internal _tokenize: each word becomes its characters + '</w>'
    #    e.g. "hi" → ["h", "i", "</w>"]
    raw_tokens = tok._tokenize("hi")
    assert raw_tokens == ["h", "i", "</w>"]
    
    encoding = tok("hi")
    assert isinstance(encoding["input_ids"], torch.Tensor)
    assert isinstance(encoding["attention_mask"], torch.Tensor)
    
    #Decode should reconstruct the original word "hi"
    decoded = tok.decode(encoding)
    assert decoded == "hi"
    
    # Multi-word input: "hi bye"
    raw_tokens2 = tok._tokenize("hi bye")
    # Expect ["h","i","</w>", "b","y","e","</w>"]
    assert raw_tokens2 == ["h", "i", "</w>", "b", "y", "e", "</w>"]
    
    enc2 = tok("hi bye")
    decoded2 = tok.decode(enc2)
    assert decoded2 == "hi bye"


# TODO make test for training whitespace tokenizer
# data = "lorem impsum"
# check if files are there
# check if vocabulary is correct

# TODO
# Test creating a dummy tokenizer whitespace-dev-100 (all files there, all files correct)
# Test what when files are already there/not there/ parent directories don't exist
# Test loading the config: Tokenizer.available() returns `whitespace-dev-100` if and only if the files (config, vocab) are there