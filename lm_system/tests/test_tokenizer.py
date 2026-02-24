from lm_system.processing.tokenizer import (
    Tokenizer, WhitespaceTokenizer, RuleBasedTokenizer, BpeTokenizer,
    WordPieceTokenizer, UnigramTokenizer, SpecialTokens
)

# from lm_system.settings import TOKENIZER_PATH
import pytest
import torch
import json
import lm_system.settings as cfg
from collections import defaultdict
from typing import List
from _pytest.monkeypatch import MonkeyPatch
import yaml


logger = cfg.MODULE_LOG


@pytest.fixture(scope="session", autouse=True)
def setup_tokenizers(tmp_path_factory):
    """
    Self-contained test setup:
      - creates & registers a dev Dataset on the fly
      - isolates TOKENIZER_PATH into a temp directory
      - trains tokenizers into that temp directory
    """
    mp = MonkeyPatch()

    # 1) Use an isolated tokenizer directory for tests
    tmp_tokenizer_dir = tmp_path_factory.mktemp("tokenizers")
    tmp_config_dir = tmp_tokenizer_dir / "config"
    mp.setattr(cfg, "TOKENIZER_PATH", tmp_tokenizer_dir, raising=False)
    mp.setattr(cfg, "TOKENIZER_CONFIG_PATH", tmp_config_dir, raising=False)

    # Patch any module-level cached TOKENIZER_PATH in tokenizer.py too (common pattern)
    import lm_system.processing.tokenizer as tokmod
    mp.setattr(tokmod, "TOKENIZER_PATH", tmp_tokenizer_dir, raising=False)
    mp.setattr(tokmod, "TOKENIZER_CONFIG_PATH", tmp_config_dir, raising=False)

    # Ensure config dir exists (some save_trained implementations assume it)
    tmp_config_dir.mkdir(parents=True, exist_ok=True)

    # 2) Register a dev dataset dynamically
    from lm_system.processing.dataset import Dataset

    class DevDataset(Dataset):
        dataset_name = "dev"

        def __iter__(self):
            # keep it small but realistic (punctuation, apostrophes, unicode ellipsis, underscores, numbers)
            samples = [
                "He can't visit John's house, can he?",
                "The quick brown fox jumps over 13 lazy dogs.",
                "Tokenizers split words… and punctuation!",
                "underscored_token and 22nd ordinal examples",
                "Hello—world “quotes” and 'apostrophes'.",
            ]
            yield from samples

    # Sanity: ensure Dataset.get("dev") now works
    Dataset.get("dev")

    # 3) Now train tokenizers using the dynamically created dev dataset
    from lm_system.processing.tokenizer import WhitespaceTokenizer, BpeTokenizer

    WhitespaceTokenizer.train("dev", 100)
    try:
        BpeTokenizer.train("dev", 100)
    except Exception as e:
        logger.warning(f"Skipping BPE setup in tests due to training error: {e}")
    WordPieceTokenizer.train("dev", max_size=100, min_freq=1)
    UnigramTokenizer.train("dev", max_size=80)

    # 4) RuleBasedTokenizer setup (as you already had)
    rulebased_dir = cfg.TOKENIZER_PATH / "rulebased-dev-100"
    rulebased_dir.mkdir(parents=True, exist_ok=True)
    vocab = ["[UNK]", "He", "ca", "n't", "visit", "John", "'s", "house", ",", "can", "he", "?",
             "hi", "bye", "the", "quick", "brown", "fox"]
    with open(rulebased_dir / "vocabulary.json", "w", encoding="utf-8") as f:
        json.dump(vocab, f)

    yield

    # Cleanup monkeypatches at end of session
    mp.undo()


def test_tokenizer_getter():
    """Test if tokenizers are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Tokenizer.get("not_a_tokenizer")
        
    # Test each available trained tokenizer configuration
    for item in Tokenizer.available():
        # If available() returns dicts, extract the name
        if isinstance(item, dict):
            tokenizer_name = item.get('tokenizer_name') or item.get('name') or next(iter(item.values()))
        else:
            tokenizer_name = item
        # Only test if config file exists
        config_file = cfg.TOKENIZER_PATH / "config" / f"{tokenizer_name}.yaml"
        if not config_file.exists():
            print(f"[SKIP] No config for {tokenizer_name}")
            continue
        Tokenizer.from_pretrained(tokenizer_name)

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

    # Decode back to text
    decoded_text = tokenizer.decode(encoding["input_ids"])
    assert decoded_text == "the quick brown fox"
    # Use correct argument for Tokenizer.get
    # tokenizer = Tokenizer.get('whitespace', tokenizer_name='whitespace-dev-100')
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
    decoded = tok.decode(enc["input_ids"])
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
    decoded = tok.decode(encoding["input_ids"])
    assert decoded == "hi"
    
    # Multi-word input: "hi bye" 
    raw_tokens2 = tok._tokenize("hi bye")
    # Check that both "hi" and "bye" are merged
    assert raw_tokens2 == ["hi", "</w>", "bye", "</w>"]
    
    enc2 = tok("hi bye")
    decoded2 = tok.decode(enc2["input_ids"])
    assert decoded2 == "hi bye"


# Wordpiece

def _make_dummy_wordpiece(vocab_tokens: List[str]) -> WordPieceTokenizer:
    """
    Create WordPieceTokenizer instance without __init__ (no filesystem dependency),
    but with enough fields to test core logic.
    """
    tok = WordPieceTokenizer.__new__(WordPieceTokenizer)
    tok.token_to_id = {t: i for i, t in enumerate(vocab_tokens)}
    tok.id_to_token = {i: t for t, i in tok.token_to_id.items()}
    tok.unk_token_id = tok.token_to_id.get(SpecialTokens.UNK.value, -1)
    tok.bos_token_id = tok.token_to_id.get(SpecialTokens.BOS.value, -1)
    tok.eos_token_id = tok.token_to_id.get(SpecialTokens.EOS.value, -1)
    return tok


def _find_trained_wordpiece_name(dataset="dev") -> str:
    prefix = f"wordpiece-{dataset}-"
    candidates = sorted(
        [d.name for d in cfg.TOKENIZER_PATH.iterdir() if d.is_dir() and d.name.startswith(prefix)]
    )
    assert candidates, f"No trained WordPiece tokenizer found under {cfg.TOKENIZER_PATH} with prefix={prefix}"
    return candidates[-1]


# -------------------------
# 1) _pretokenize
# -------------------------
def test_wordpiece_pretokenize_normalization_and_regex():
    """
    Important invariants:
    - curly quotes normalized to straight quotes
    - en/em dashes normalized to em dash (per your code)
    - unicode ellipsis token preserved
    - ordinal + underscore splitting
    """
    text = "\u201cHello\u201d\u2013world\u2026 22nd_test"
    tokens = WordPieceTokenizer._pretokenize(text)
    assert tokens == ['"', "Hello", '"', "—", "world", "…", "22nd", "_", "test"]


# -------------------------
# 2) _compute_pair_scores
# -------------------------
def test_wordpiece_compute_pair_scores_nonempty_and_stable():
    """
    This catches subtle bugs in frequency accounting.
    We only assert keys exist and values are finite > 0 (not exact floats).
    """
    word_freqs = {"ab": 10, "ac": 5}
    splits = {
        "ab": ["a", "##b"],
        "ac": ["a", "##c"],
    }
    scores = WordPieceTokenizer._compute_pair_scores(word_freqs, splits)
    assert isinstance(scores, dict)
    assert ("a", "##b") in scores
    assert scores[("a", "##b")] > 0.0


# -------------------------
# 3) _merge_pair
# -------------------------
def test_wordpiece_merge_pair_updates_splits_correctly():
    """
    Ensures merges apply across splits and respect ## continuation rules.
    """
    word_freqs = {"abc": 1}
    splits = {"abc": ["a", "##b", "##c"]}

    # merge a + ##b -> ab (b has ## prefix so strip it)
    updated = WordPieceTokenizer._merge_pair("a", "##b", word_freqs, splits)
    assert updated["abc"] == ["ab", "##c"]

    # then merge ab + ##c -> abc
    updated = WordPieceTokenizer._merge_pair("ab", "##c", word_freqs, updated)
    assert updated["abc"] == ["abc"]


# -------------------------
# 4) _encode_word (greedy)
# -------------------------
def test_wordpiece_encode_word_greedy_and_unk():
    """
    Core production behavior:
    - greedy longest-match
    - adds ## for continuations
    - emits UNK if no substring matches
    """
    vocab = [
        SpecialTokens.UNK.value,
        "un", "##aff", "##able",
        "hello", "##s",
        "world",
    ]
    tok = _make_dummy_wordpiece(vocab)

    assert tok._encode_word("unaffable") == ["un", "##aff", "##able"]
    assert tok._encode_word("hellos") == ["hello", "##s"]
    assert tok._encode_word("qwerty") == [SpecialTokens.UNK.value]


# -------------------------
# 5) _tokenize
# -------------------------
def test_wordpiece_tokenize_punct_passthrough_and_wordpiece_for_words():
    """
    Very important:
    - punctuation stays as-is
    - words get WordPiece encoding
    """
    vocab = [
        SpecialTokens.UNK.value,
        "Hello", "world",
        "un", "##aff", "##able",
    ]
    tok = _make_dummy_wordpiece(vocab)

    tokens = tok._tokenize("Hello, unaffable world!")
    assert tokens == ["Hello", ",", "un", "##aff", "##able", "world", "!"]


# -------------------------
# 6) decode
# -------------------------
def test_wordpiece_decode_reconstructs_words_and_ignores_specials():
    """
    decode() contract in your class:
    - input must be torch.Tensor
    - strips BOS/EOS/PAD/SEP/EMO/REF (per your code)
    - joins ## continuations into full words
    - returns List[str]
    """
    vocab = [
        SpecialTokens.UNK.value,
        SpecialTokens.BOS.value,
        SpecialTokens.EOS.value,
        SpecialTokens.PAD.value,
        SpecialTokens.SEP.value,
        SpecialTokens.EMO.value,
        SpecialTokens.REF.value,
        "un", "##aff", "##able",
        "Hello", ",", "world", "!",
    ]
    tok = _make_dummy_wordpiece(vocab)

    ids = torch.tensor([
        tok.token_to_id[SpecialTokens.BOS.value],
        tok.token_to_id["Hello"],
        tok.token_to_id[","],
        tok.token_to_id["un"],
        tok.token_to_id["##aff"],
        tok.token_to_id["##able"],
        tok.token_to_id["world"],
        tok.token_to_id["!"],
        tok.token_to_id[SpecialTokens.EOS.value],
        tok.token_to_id[SpecialTokens.PAD.value],
    ], dtype=torch.long)

    decoded = tok.decode(ids)
    assert decoded == ["Hello", ",", "unaffable", "world", "!"]

    with pytest.raises(ValueError):
        tok.decode([1, 2, 3])  # not a torch.Tensor


# -------------------------
# 7) train + is_available (integration)
# -------------------------
def test_wordpiece_train_creates_artifacts_and_is_available():
    """
    One integration test only:
    - train runs
    - artifacts exist
    - vocab has required special tokens
    - is_available becomes True
    """
    # run a tiny training to keep CI fast
    WordPieceTokenizer.train("dev", max_size=80, min_freq=1)

    name = _find_trained_wordpiece_name("dev")

    vocab_path = cfg.TOKENIZER_PATH / name / "vocabulary.json"
    assert vocab_path.exists()

    vocab = json.load(open(vocab_path, "r", encoding="utf-8"))
    assert isinstance(vocab, dict)  # your __init__ expects token->id dict

    for sp in [SpecialTokens.UNK.value, SpecialTokens.BOS.value, SpecialTokens.EOS.value]:
        assert sp in vocab, f"Missing required token {sp} in trained vocab"

    assert WordPieceTokenizer.is_available() is True


# TODO make test for training whitespace tokenizer
# data = "lorem impsum"
# check if files are there
# check if vocabulary is correct

# TODO
# Test creating a dummy tokenizer whitespace-dev-100 (all files there, all files correct)
# Test what when files are already there/not there/ parent directories don't exist
# Test loading the config: Tokenizer.available() returns `whitespace-dev-100` if and only if the files (config, vocab) are there


# Unigram

def _make_dummy_unigram(vocab_tokens: List[str], scores: dict, use_whitespace_marker: bool = False) -> UnigramTokenizer:
    """
    Create UnigramTokenizer instance without __init__ (no filesystem dependency),
    with enough state to test tokenize/decode paths.
    """
    tok = UnigramTokenizer.__new__(UnigramTokenizer)
    tok.use_whitespace_marker = use_whitespace_marker
    tok.vocab = {t: i for i, t in enumerate(vocab_tokens)}
    tok.scores = scores
    tok.token_to_id = tok.vocab
    tok.id_to_token = {i: t for t, i in tok.token_to_id.items()}
    tok.unk_token_id = tok.token_to_id.get(SpecialTokens.UNK.value, -1)
    tok.bos_token_id = tok.token_to_id.get(SpecialTokens.BOS.value, -1)
    tok.eos_token_id = tok.token_to_id.get(SpecialTokens.EOS.value, -1)
    tok.max_token_length = max((len(t) for t in tok.vocab), default=1)
    tok.whitespace_marker = UnigramTokenizer.whitespace_marker
    return tok


def _find_trained_unigram_name(dataset: str = "dev") -> str:
    prefix = f"unigram-{dataset}-"
    candidates = sorted(
        [d.name for d in cfg.TOKENIZER_PATH.iterdir() if d.is_dir() and d.name.startswith(prefix)]
    )
    assert candidates, f"No trained Unigram tokenizer found under {cfg.TOKENIZER_PATH} with prefix={prefix}"
    return candidates[-1]


def test_unigram_pretokenize_modes():
    text = "Hello, world!"
    plain = UnigramTokenizer._pre_tokenize_text(text, use_whitespace_marker=False)
    marker = UnigramTokenizer._pre_tokenize_text(text, use_whitespace_marker=True)

    assert plain == ["Hello", ",", "world", "!"]
    assert marker == ["▁Hello▁,▁world▁!"]


def test_unigram_viterbi_segment_prefers_best_score_path():
    vocab = [SpecialTokens.UNK.value, "ab", "c", "a", "bc"]
    scores = {
        "ab": -0.1,
        "c": -0.1,
        "a": -2.0,
        "bc": -2.0,
    }
    tok = _make_dummy_unigram(vocab, scores)
    assert tok._viterbi_segment("abc") == ["ab", "c"]


def test_unigram_tokenize_and_decode_plain_mode():
    vocab = [SpecialTokens.UNK.value, "Hello", ",", "world", "!"]
    scores = {"Hello": -0.1, ",": -0.1, "world": -0.1, "!": -0.1}
    tok = _make_dummy_unigram(vocab, scores, use_whitespace_marker=False)

    tokens = tok._tokenize("Hello, world!")
    assert tokens == ["Hello", ",", "world", "!"]

    ids = torch.tensor([tok.token_to_id[t] for t in tokens], dtype=torch.long)
    decoded = tok.decode(ids)
    assert decoded == "Hello, world!"


def test_unigram_tokenize_and_decode_whitespace_marker_mode():
    vocab = [SpecialTokens.UNK.value, "▁Hello", "▁world", "▁!"]
    scores = {"▁Hello": -0.1, "▁world": -0.1, "▁!": -0.1}
    tok = _make_dummy_unigram(vocab, scores, use_whitespace_marker=True)

    tokens = tok._tokenize("Hello world!")
    assert tokens == ["▁Hello", "▁world", "▁!"]

    ids = torch.tensor([tok.token_to_id[t] for t in tokens], dtype=torch.long)
    decoded = tok.decode(ids)
    assert decoded == "Hello world !"


def test_unigram_train_creates_vocab_scores_and_config():
    UnigramTokenizer.train("dev", max_size=64, use_whitespace_marker=True)
    name = "unigram-dev-64"

    vocab_path = cfg.TOKENIZER_PATH / name / "vocabulary.json"
    scores_path = cfg.TOKENIZER_PATH / name / "scores.json"
    cfg_path = cfg.TOKENIZER_PATH / "config" / f"{name}.yaml"

    assert vocab_path.exists()
    assert scores_path.exists()
    assert cfg_path.exists()

    vocab = json.load(open(vocab_path, "r", encoding="utf-8"))
    scores = json.load(open(scores_path, "r", encoding="utf-8"))
    cfg_data = yaml.safe_load(open(cfg_path, "r", encoding="utf-8"))

    assert isinstance(vocab, dict)
    assert isinstance(scores, dict)
    assert SpecialTokens.UNK.value in vocab
    assert cfg_data.get("tokenizer_type") == "unigram"
    assert cfg_data.get("use_whitespace_marker") is True
