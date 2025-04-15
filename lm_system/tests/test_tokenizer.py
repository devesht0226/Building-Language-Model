from lm_system.tokenizer import Tokenizer
import pytest


def test_tokenizer_getter():
    """Test if tokenizers are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Tokenizer.get("not_a_tokenizer")

    for tokenizer in Tokenizer.__subclasses__():
        Tokenizer.get(tokenizer.tokenizer_name)


def test_whitespace():
    """Test if the whitespace tokenizer works as expected"""
    tokenizer = Tokenizer.get('whitespace_tokenizer')
    # print(tokenizer.tokenize("the quick brown fox"))
    assert tokenizer("the quick brown fox") == ["the", "quick", "brown", "fox"]
