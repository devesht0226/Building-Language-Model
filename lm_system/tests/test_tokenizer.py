from lm_system.tokenizer import Tokenizer
import pytest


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
    # tokenizer = Tokenizer.get('whitespace')
    # # print(tokenizer.tokenize("the quick brown fox"))
    # assert tokenizer("the quick brown fox") == ["the", "quick", "brown", "fox"]
    tokenizer = Tokenizer.get('whitespace')
    result = tokenizer("the quick brown fox")
    # Test that we get a BatchEncoding object with the correct structure
    assert 'input_ids' in result
    assert 'attention_mask' in result
    # Test that we can decode back to the original tokens
    decoded = tokenizer.decode(result)
    assert decoded == ["the", "quick", "brown", "fox"]
