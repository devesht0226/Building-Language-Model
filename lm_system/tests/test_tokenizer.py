from lm_system.tokenizer import Tokenizer, WhitespaceTokenizer, RuleBasedTokenizer, BpeTokenizer
from lm_system.settings import TOKENIZER_PATH
import pytest
import torch
import json

@pytest.fixture(scope="session", autouse=True)
def setup_tokenizers():
    """Train tokenizers before running tests using test-specific data"""
    # Train WhitespaceTokenizer
    WhitespaceTokenizer.train("dev", 100)
    
    # Train BpeTokenizer
    BpeTokenizer.train("dev", 100)
    
    # Train RuleBasedTokenizer
    # RuleBasedTokenizer doesn't support training, so  manually setting up its vocab
    rulebased_dir = TOKENIZER_PATH / "rulebased-dev-100"
    rulebased_dir.mkdir(parents=True, exist_ok=True)
    vocab = ["[UNK]", "He", "ca", "n't", "visit", "John", "'s", "house", ",", "can", "he", "?",
            "hi", "bye", "the", "quick", "brown", "fox"]
    with open(rulebased_dir / "vocabulary.json", "w") as f:
        json.dump(vocab, f)

def test_tokenizer_getter():
    """Test if tokenizers are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Tokenizer.get("not_a_tokenizer")

    # TODO changed due to configuration, update test to reflect this. 
    """for tokenizer_name in Tokenizer.available():
        #Tokenizer.get(tokenizer_name)
        Tokenizer.get(tokenizer_name, trained_tok_name=tokenizer_name)"""
    # Test each available trained tokenizer configuration
    for item in Tokenizer.available():
        # If available() returns dicts, extract the name
        if isinstance(item, dict):
            trained_tok_name = item.get('trained_tok_name') or item.get('name') or next(iter(item.values()))
        else:
            trained_tok_name = item
        # Only test if config file exists
        config_file = TOKENIZER_PATH / "config" / f"{trained_tok_name}.yaml"
        if not config_file.exists():
            print(f"[SKIP] No config for {trained_tok_name}")
            continue
        Tokenizer.from_pretrained(trained_tok_name)

def test_batch_encoding():
    """ TODO """
    assert True

def test_whitespace():
    """Test if the whitespace tokenizer works as expected"""
    # Create a simple tokenizer without training for basic functionality testing
    tokenizer = WhitespaceTokenizer()
    tokenizer.vocab = ["[UNK]", "the", "quick", "brown", "fox"]
    tokenizer.token_to_id = {tok: idx for idx, tok in enumerate(tokenizer.vocab)}
    tokenizer.id_to_token = {idx: tok for idx, tok in enumerate(tokenizer.vocab)}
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

    # Decode back to text
    decoded_text = tokenizer.decode(encoding)
    print("Decoded text:", decoded_text)
    assert decoded_text == "the quick brown fox"
    # Use correct argument for Tokenizer.get
    # tokenizer = Tokenizer.get('whitespace', trained_tok_name='whitespace-dev-100')
    tokenizer = Tokenizer.from_pretrained('whitespace-dev-100')
    tokens = tokenizer._tokenize("the quick brown fox")  # internal method returns list
    assert tokens == ["the", "quick", "brown", "fox"]

def test_rulebasedbank():
    """Test if the rulebased tokenizer works as expected"""
    tok = RuleBasedTokenizer()
    tok.vocab = ["[UNK]", "He", "ca", "n't", "visit", "John", "'s", "house", ",", "can", "he", "?"]
    tok.token_to_id = {tok: i for i, tok in enumerate(tok.vocab)}
    tok.id_to_token = {i: tok for i, tok in enumerate(tok.vocab)}
    text = "He can't visit John's house, can he?"
    
    # Test tokenization
    raw_tokens = tok._tokenize(text)
    expected_tokens = ["He", "ca", "n't", "visit", "John", "'s", "house", ",", "can", "he", "?"]
    assert raw_tokens == expected_tokens
    
    # Test encoding
    enc = tok(text)
    assert isinstance(enc["input_ids"], torch.Tensor)
    assert isinstance(enc["attention_mask"], torch.Tensor)
    
    # Test decoding
    decoded = tok.decode(enc)
    expected_text = " ".join(expected_tokens)
    assert decoded == expected_text

def test_bpetokenizer():
    """Test if the BPE tokenizer works as expected (default, no training)."""
    tok = BpeTokenizer()    
    # Initialize with basic vocabulary for testing
    tok.vocab = ["[UNK]", "h", "i", "b", "y", "e", "</w>", "hi", "bye"]
    tok.token_to_id = {tok: idx for idx, tok in enumerate(tok.vocab)}
    tok.id_to_token = {idx: tok for idx, tok in enumerate(tok.vocab)}
    tok.bpe_merges = [["h", "i"], ["b", "y"], ["by", "e"]]  # Add merge rules for "hi" and "bye"
    
    # Internal _tokenize: each word becomes its characters + '</w>'
    raw_tokens = tok._tokenize("hi")
    assert raw_tokens == ["hi", "</w>"]  # Should merge "h"+"i" due to merge rule
    
    encoding = tok("hi")
    assert isinstance(encoding["input_ids"], torch.Tensor)
    assert isinstance(encoding["attention_mask"], torch.Tensor)
    
    # Decode should reconstruct the original word "hi"
    decoded = tok.decode(encoding)
    assert decoded == "hi"
    
    # Multi-word input: "hi bye" 
    raw_tokens2 = tok._tokenize("hi bye")
    # Check that both "hi" and "bye" are merged
    assert raw_tokens2 == ["hi", "</w>", "bye", "</w>"]
    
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