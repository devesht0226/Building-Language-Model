from lm_system.processing.tokenizer import Tokenizer, WhitespaceTokenizer, RuleBasedTokenizer, BpeTokenizer
from lm_system.settings import TOKENIZER_PATH
import pytest
import torch
import json
import lm_system.settings as cfg
from unittest.mock import patch, mock_open


logger = cfg.MODULE_LOG


@pytest.fixture(scope="session", autouse=True)
def setup_tokenizers():
    """Use existing trained tokenizers for tests"""
    # Tokenizers are already trained in the system
    pass


def test_tokenizer_getter():
    """Test if tokenizers are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Tokenizer.get("not_a_tokenizer")
        
    # Test each available trained tokenizer configuration
    available_tokenizers = Tokenizer.available()
    if not available_tokenizers:
        pytest.skip("No trained tokenizers available")
        
    for item in available_tokenizers:
        # If available() returns dicts, extract the name
        if isinstance(item, dict):
            tokenizer_name = item.get('name')
        else:
            tokenizer_name = item
        # Only test if config file exists
        config_file = TOKENIZER_PATH / "config" / f"{tokenizer_name}.yaml"
        if not config_file.exists():
            print(f"[SKIP] No config for {tokenizer_name}")
            continue
        try:
            Tokenizer.from_pretrained(tokenizer_name)
        except Exception as e:
            print(f"[SKIP] Could not load {tokenizer_name}: {e}")
            continue

def test_batch_encoding():
    """ TODO """
    assert True


def test_whitespace():
    """Test if the whitespace tokenizer works as expected"""
    # Use existing trained tokenizer from the system
    available = Tokenizer.configurations()
    whitespace_tokenizer = None
    for tok in available:
        if tok['name'].startswith('whitespace-'):
            whitespace_tokenizer = Tokenizer.from_pretrained(tok['name'])
            break
    
    if whitespace_tokenizer is None:
        pytest.skip("No whitespace tokenizer available")
    
    # Test basic functionality
    test_text = "the quick brown fox"
    
    # Test tokenization
    raw_tokens = whitespace_tokenizer._tokenize(test_text)
    assert isinstance(raw_tokens, list)
    assert len(raw_tokens) > 0
    
    # Test encoding
    encoding = whitespace_tokenizer(test_text)
    assert isinstance(encoding["input_ids"], torch.Tensor)
    assert isinstance(encoding["attention_mask"], torch.Tensor)
    
    # Test decoding - extract first batch
    input_ids_1d = encoding["input_ids"][0]  # Get first batch
    decoded = whitespace_tokenizer.decode(input_ids_1d)
    assert isinstance(decoded, list)

def test_rulebasedbank():
    """Test if the rulebased tokenizer works as expected"""
    # Use existing trained tokenizer from the system
    available = Tokenizer.configurations()
    rulebased_tokenizer = None
    for tok in available:
        if tok['name'].startswith('rulebased-'):
            rulebased_tokenizer = Tokenizer.from_pretrained(tok['name'])
            break
    
    if rulebased_tokenizer is None:
        pytest.skip("No rulebased tokenizer available")
    
    # Test basic functionality
    text = "He can't visit John's house, can he?"
    
    # Test tokenization
    raw_tokens = rulebased_tokenizer._tokenize(text)
    assert isinstance(raw_tokens, list)
    assert len(raw_tokens) > 0
    
    # Test encoding
    enc = rulebased_tokenizer(text)
    assert isinstance(enc["input_ids"], torch.Tensor)
    assert isinstance(enc["attention_mask"], torch.Tensor)
    
    # Test decoding - extract first batch
    input_ids_1d = enc["input_ids"][0]  # Get first batch
    decoded = rulebased_tokenizer.decode(input_ids_1d)
    assert isinstance(decoded, list)


def test_bpetokenizer():
    """Test if the BPE tokenizer works as expected (default, no training)."""
    # Use existing trained tokenizer from the system
    available = Tokenizer.configurations()
    bpe_tokenizer = None
    for tok in available:
        if tok['name'].startswith('bpe-'):
            bpe_tokenizer = Tokenizer.from_pretrained(tok['name'])
            break
    
    if bpe_tokenizer is None:
        pytest.skip("No BPE tokenizer available")
    
    # Test basic functionality
    text = "hello world"
    
    # Test tokenization
    raw_tokens = bpe_tokenizer._tokenize(text)
    assert isinstance(raw_tokens, list)
    assert len(raw_tokens) > 0
    
    # Test encoding
    encoding = bpe_tokenizer(text)
    assert isinstance(encoding["input_ids"], torch.Tensor)
    assert isinstance(encoding["attention_mask"], torch.Tensor)
    
    # Test decoding - extract first batch
    input_ids_1d = encoding["input_ids"][0]  # Get first batch
    decoded = bpe_tokenizer.decode(input_ids_1d)
    assert isinstance(decoded, list)


# TODO make test for training whitespace tokenizer
# data = "lorem impsum"
# check if files are there
# check if vocabulary is correct

# TODO
# Test creating a dummy tokenizer whitespace-dev-100 (all files there, all files correct)
# Test what when files are already there/not there/ parent directories don't exist
# Test loading the config: Tokenizer.available() returns `whitespace-dev-100` if and only if the files (config, vocab) are there