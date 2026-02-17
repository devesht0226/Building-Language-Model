""" Various tokenizer classes. 
Each tokenizer should inherit from `Tokenizer` and declare a `tokenizer_type`

The interface should be similar to huggingface.

Usage:
Check which pretrained tokenizers are available:
>>> tokenizer_names: List = Tokenizer.available() 

When loading a pretrained tokenizer:
>>> from lm_system.tokenizer import Tokenizer
>>> tokenizer = Tokenizer.from_pretrained(<tokenizer_name>)
>>> tokenized_string = tokenizer(<string>)

To train:
>>> WhitespaceTokenizer.train("dev", 50000)
# train, save vocabulary to config_dir, and save configuration to config_dir

"""
import lm_system.settings as cfg
from pathlib import Path
from typing import List, Optional, Dict, Any, TYPE_CHECKING, Union
# Lazy import torch - only needed for tokenization, not preprocessing
try:
    import torch
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None

# For type hints when torch might not be available
if TYPE_CHECKING:
    from torch import Tensor as TorchTensor
else:
    TorchTensor = Any  # Fallback type when torch not available

from lm_system.processing.dataset import Dataset
from lm_system.processing.preprocessor import Preprocessor
from lm_system.utility.types import SpecialTokens, re_special_tokens
from collections import UserDict
from lm_system.settings import TOKENIZER_PATH, TOKENIZER_CONFIG_PATH
from abc import ABC, abstractmethod
import re
import yaml
import json


logger = cfg.MODULE_LOG


class BatchEncoding(UserDict):
    """ Adapted from Huggingfacer to be compatible with their interface.
    This simply packages the tokenized texts in a dict.
    See: 
        https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/tokenization_utils_base.py#L193
    """

    def __init__(self, 
                 data: Dict[str, Any]):
        if not ('input_ids' in data and 'attention_mask' in data):
            raise ValueError('Malformed encoding. BatchEncoding data should contain' \
            '`input_ids` and `attention_mask`')
        
        if TORCH_AVAILABLE:
            if not (isinstance(data['input_ids'], torch.Tensor) and
                    isinstance(data['attention_mask'], torch.Tensor)):
                raise ValueError('Malformed encoding. BatchEncoding data should contain' \
                '`input_ids` and `attention_mask` as torch.Tensor')
            if len(data['input_ids'].shape) != 2:
                raise ValueError(f"Malformed encoding. `input_ids` should be a 2D torch.Tensor, found {len(data['input_ids'].shape)}")
        # If torch not available, allow creation for preprocessing (will fail later if used for training)
        
        super().__init__(data)


class Tokenizer(ABC):
    """Tokenizer Baseclass 
    To add a new tokenizer, create a new class that inherits from `Tokenizers`, 
    set the `tokenizer_type` property, and overwrite the `__call__()` class. 

    TOKENIZER_BASE_PATH defines a path to store pre-training data, if neccessary. 
    """
    @classmethod
    def from_pretrained(cls, tokenizer_name) -> 'Tokenizer':
        """ Load the tokenizer with the provided name. 
        """
        try:
            config_file = cfg.TOKENIZER_CONFIG_PATH / f"{tokenizer_name}.yaml"
            config = yaml.load(open(config_file), yaml.Loader)
        except FileNotFoundError as e:
            logger.error(f"Config file for {tokenizer_name} not found: {e}")
            raise ValueError(f"No registered tokenizer with the name {tokenizer_name}")
        
        tok_class = cls.get(config.get("tokenizer_type"))        
        return tok_class(**config)

    @classmethod
    def get(cls, tokenizer_type) -> type:
        """ Getter. Return the `Tokenizer` subclass with the matching `tokenizer_type`
        """
        for tok in cls.__subclasses__():
            if tokenizer_type == tok.tokenizer_type: 
                return tok
        raise ValueError(f"No registered tokenizer with the name {tokenizer_type}")

    @classmethod
    def get_configuration(cls, tokenizer_name) -> type:
        """ Return the configuration of the specific tokenizer
        """
        config_file = (cfg.TOKENIZER_PATH / "config" / f"{tokenizer_name}.yaml")
        if not config_file.exists():
            raise ValueError(f"No configuration found for tokenizer {tokenizer_name}")
        return yaml.load(open(config_file), yaml.Loader)

    @classmethod
    def available(cls) -> List[dict]:
        """ Return all registered `Tokenizer` subclasses.
        :return: List of Tokenizer subclasses as dict {name, description}
        """
        return [{"name": tok.tokenizer_type, "description": tok.__doc__} for tok in cls.__subclasses__()]

    @classmethod
    def configurations(cls) -> List[dict]:
        """ Look in the cache `cfg.TOKENIZER_PATH / config` which tokenizer configurations are prepared, and return the configuration/id of these. 
        :return: List of dicts with tokenizer configurations.
        """
        # each subfolder name is a tokenizer_name, e.g. "whitespace-dev-50000"
        # Filter for directories that follow the pattern <tokenizer_type>-<dataset>-<size>
        # and contain a vocabulary.json file
        configurations = [
            yaml.load(open(settings_file), yaml.Loader)
            for settings_file in (TOKENIZER_PATH / "config").glob("*.yaml")
        ]

        # normalize the "name" parameter across all `configurations()` methods
        for _config in configurations:
            _config["name"] = _config["tokenizer_name"]
        
        return configurations

    @abstractmethod
    def _tokenize(self, text) -> List[str]:
        return list()

    def __call__(self, text: str) -> BatchEncoding:
        """
        Tokenize text and return BatchEncoding with input_ids and attention_mask.
        """
        if not TORCH_AVAILABLE:
            raise ImportError("torch is required for tokenization. Install it with: pip install torch")
        
        tokens = self.tokenize(text)
        print(tokens)
        ids = [
            self.token_to_id[tok] 
            if tok in self.token_to_id 
            else self.token_to_id[SpecialTokens.UNK.value]
            for tok in tokens
        ]
        print(ids)
        
        if not TORCH_AVAILABLE:
            raise ImportError("torch is required for tokenization. Install it with: pip install torch")
        _ids = torch.tensor([ids])
        attention_mask = torch.ones_like(_ids)

        return BatchEncoding({"input_ids": _ids,
                              "attention_mask": attention_mask})

    def tokenize(cls, text) -> List[str]:
        """ Split of the special tokens, then use the _tokenize implementation for remainder """
        tokenized = []
        special_tokens = re.findall(re_special_tokens, text)
        splits = re.split(re_special_tokens, text)

        for s in splits:
            if s != '':
                tokenized.extend(cls._tokenize(s))
            if special_tokens:
                tokenized.append(special_tokens.pop(0))

        return tokenized

    @classmethod
    def save_trained(cls, tokenizer_name, dataset, max_size, vocabulary):
        """ Save vocabulary and config for a trained tokenizer """
        tokenizer_dir = TOKENIZER_PATH / tokenizer_name
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        
        # Save vocab
        vocab_path = tokenizer_dir / "vocabulary.json"
        json.dump(vocabulary, open(vocab_path, "w", encoding="utf-8"))
        
        # Save config
        cfg_file = TOKENIZER_CONFIG_PATH / f"{tokenizer_name}.yaml"
        cfg_data = {
            "tokenizer_name": tokenizer_name,
            "tokenizer_type": cls.tokenizer_type,
            "dataset_name": dataset,
            "max_size": max_size,
        }
        with open(str(cfg_file), "w", encoding="utf-8") as cf:
            yaml.safe_dump(cfg_data, cf, default_flow_style=False)

        logger.info(f"Saved trained tokenizer {tokenizer_name}")


class WhitespaceTokenizer(Tokenizer):
    """ Simple whitespace tokenizer, split at the " " character."""
    tokenizer_type = "whitespace"
    re_whitespace = re.compile(r"\s+")

    def __init__(self, 
                 tokenizer_name: str,
                 **kwargs):
        logger.info(f"Loading tokenizer {tokenizer_name} with {kwargs}")
        self.tokenizer_name = tokenizer_name

        # Paths for vocabulary and configuration
        self.vocab_filename = cfg.TOKENIZER_PATH / self.tokenizer_name / f"vocabulary.json"
        cfg_file = TOKENIZER_CONFIG_PATH / f"{tokenizer_name}.yaml"

        self.vocab = json.load(open(self.vocab_filename, 'r', encoding='utf-8'))
        self.token_to_id = self.vocab
        self.id_to_token = {idx: tok for tok, idx in self.vocab.items()}

        self.unk_token_id = self.token_to_id.get(SpecialTokens.UNK.value, -1)
        self.bos_token_id = self.token_to_id.get(SpecialTokens.BOS.value, -1)
        self.eos_token_id = self.token_to_id.get(SpecialTokens.EOS.value, -1)

        # By default use the class-level regex
        self.re_whitespace = WhitespaceTokenizer.re_whitespace
        
        # Override default regex if a tokenizer-specific config exists
        if cfg_file.exists():
            try:
                with open(cfg_file, 'r', encoding='utf-8') as cf:
                    cfg_data = yaml.safe_load(cf)
                    pattern_str = cfg_data.get('pattern', self.re_whitespace.pattern)
                    self.re_whitespace = re.compile(pattern_str)
            except Exception as e:
                logger.warning(f"Error loading config for {self.tokenizer_name}: {str(e)}")
  
    def _tokenize(self, text: str) -> List[str]:
        """ Split the string by whitespace and return a List """
        parts = re.split(self.re_whitespace, text)
        return [tok for tok in parts if tok]
    
    @classmethod
    def train(cls, dataset: str, max_size: int = 50000, min_freq: int = 1, **kwargs) -> None:
        """ 
        # TODO implement min_freq
        # TODO What happens when the vocabulary/dataset becomes very large?
        Build the vocabulary and store it in `cfg.TOKENIZER_PATH`

        :param dataset: id of a `dataset.Dataset`
        :param max_size: prune the vocabulary to this value, defaults to 50000
        """
        ds = Dataset.get(dataset)
        
        # Initialize unified preprocessor to ensure vocabulary includes special tokens
        # TODO the training datasets should be preprocessed before using them for training
        unified_preprocessor = Preprocessor.get("unified")
        logger.info(f"Using UnifiedPreprocessor for tokenizer training on dataset '{dataset}'")

        # Count the tokens in the dataset using preprocessed text
        freq: Dict[str, int] = {}

        for text in ds:
            # Preprocess text with complete preprocessing pipeline
            processed_text = unified_preprocessor(text)

            # Remove the special tokens
            processed_text = " ".join(re.split(re_special_tokens, processed_text))

            for tok in cls._tokenize(cls, processed_text):
                freq[tok] = freq.get(tok, 0) + 1
        
        # Sort tokens by frequency
        sorted_tokens = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        vocabulary = [_.value for _ in SpecialTokens] + [_[0] for _ in sorted_tokens]
        
        if len(vocabulary) > max_size:
            vocabulary = vocabulary[:max_size]
        else:
            max_size = len(vocabulary)
            logger.warning(f"Given `max_size` is larger than possible. Training tokenizer with maxiumum vocabulary size of {max_size} instead")
        vocabulary = {v: k for k, v in enumerate(vocabulary)}

        # Save Tokenizer
        tokenizer_name = f"{cls.tokenizer_type}-{dataset}-{max_size}"
        cls.save_trained(tokenizer_name, dataset, max_size, vocabulary)
    
    def decode(self, encoding: Union[TorchTensor, Any]) -> List[str]:
        """Takes a BatchEncoding or a list of token IDs and returns a list of string tokens."""
        # If input is a list of ints, decode directly
        if not TORCH_AVAILABLE:
            raise ImportError("torch is required for decode. Install it with: pip install torch")
        if not isinstance(encoding, torch.Tensor):
            raise ValueError(f"Decode expects torch.Tensor, got {type(encoding)}")
        tokens = [self.id_to_token.get(i, SpecialTokens.UNK) 
                  for i in encoding.tolist()]
        # Filter out special tokens if they exist
        filtered_tokens = [tok for tok in tokens 
                           if tok not in [SpecialTokens.BOS, SpecialTokens.EOS]]
        return filtered_tokens

    def tokenize(self, text: str) -> list:
        """Public method to tokenize text, matching pipeline/model expectations."""
        return self._tokenize(text)


class RuleBasedTokenizer(Tokenizer):
    """A rule-based tokenizer. 
    It uses a selection of regular expressions to tokenize text.
    """
    tokenizer_type = "rulebased"

    def __init__(self, 
                 tokenizer_name: str = None,
                 **kwargs):
        super().__init__()
        self.tokenizer_name = tokenizer_name

        self.vocab_filename = cfg.TOKENIZER_PATH / tokenizer_name / "vocabulary.json"
        
        self.vocab = json.load(open(self.vocab_filename, 'r', encoding='utf-8'))
        self.token_to_id = self.vocab
        self.id_to_token = {idx: tok for tok, idx in self.vocab.items()}

        self.unk_token_id = self.token_to_id.get(SpecialTokens.UNK.value, -1)
        self.bos_token_id = self.token_to_id.get(SpecialTokens.BOS.value, -1)
        self.eos_token_id = self.token_to_id.get(SpecialTokens.EOS.value, -1)

    def _tokenize(self, text: str) -> List[str]:
        """
        A simple regex-based approximation of PTB tokenization:
        splits words and punctuation into separate tokens.
        """
        print(text)
        # 0) normalize curly apostrophes
        text = text.replace("'", "'").replace("'", "'")
        text = text.replace('"', '"').replace('"', '"')

        # 1) Starting quotes
        STARTING_QUOTES = [
            (re.compile(r'^"'), r' `` '),
            (re.compile(r"(``)"), r" \1 "),
            (re.compile(r"([ \({<])(\"|'{2})"), r"\1 `` "),
        ]
        for patt, repl in STARTING_QUOTES:
            text = patt.sub(repl, text)
        # 2) Punctuation handling
        PUNCTUATION = [
            (re.compile(r'([:,])([^\d])'), r' \1 \2'),
            (re.compile(r'([:,])$'), r' \1 '),
            (re.compile(r'\.\.\.'), r' ... '),
            (re.compile(r'[;@#$%&]'), r' \g<0> '),
            (
                re.compile(r'([^\.])(\.)([\)}>"\']*)\s*$'),
                r"\1 \2\3 ",
            ),  # Final period, possibly followed by closing punctuation
            (re.compile(r'[?!.]'), r' \g<0> '),
            (re.compile(r"([^'])' "), r"\1 ' "),
        ]
        for patt, repl in PUNCTUATION:
            text = patt.sub(repl, text)
        # 3) Double dashes
        DOUBLE_DASHES = (re.compile(r"--"), r" -- ")
        text = DOUBLE_DASHES[0].sub(DOUBLE_DASHES[1], text)

        # 4) Parentheses and brackets
        PARENS_BRACKETS = (re.compile(r"[\(\)\{\}\<\>]"), r" \g<0> ")
        text = PARENS_BRACKETS[0].sub(PARENS_BRACKETS[1], text)

        # 6) Ending quotes
        ENDING_QUOTES = [
            (re.compile(r"''"), r" '' "),
            (re.compile(r'"'), r" '' "),
            (re.compile(r"([^' ])('s)\b"), r"\1 \2 "),
            (re.compile(r"([^' ])('m)\b"), r"\1 \2 "),
            (re.compile(r"([^' ])('d)\b"), r"\1 \2 "),
            (re.compile(r"([^' ])('ll|'LL|'re|'RE|'ve|'VE|n't|N'T)\b"), r"\1 \2 "),
        ]
        for patt, repl in ENDING_QUOTES:
            text = patt.sub(repl, text)

        # 7) Remove email addresses (anything like foo@bar.baz)
        # https://www.regular-expressions.info/email.html
        text = re.sub(r'\b[\w\.-]+@[\w\.-]+\.\w+\b', SpecialTokens.REF.value, text)

        # 8) Strip out anything that looks like a phone number (7+ digits, with optional "+" and separators)
        #    This matches E.164 style (+44 20 1234 5678), US style (123-456-7890), 
        #    or any other grouping like (123)456 7890, 123.456.7890, etc.
        # stackoverflow.com/questions/49887511
        text = re.sub(
            r'\+?(?:[ \-\.\(\)]*\d){7,}(?:[ \-\.\(\)]*\d)*', 
            SpecialTokens.REF.value, 
            text
        )

        text = re.sub(r"[=:;8][\-o\*']?[\)\]\(\[dDpP/\:\}\{@\|\\]", SpecialTokens.EMO.value, text)

        # 9) Strip out any emoticon or kaomoji (2–3 char Western‐style emoticons like :) :D :-/ :'(
        #    plus a broad set of multi‐char "pixel‐art" faces from ygorg/Emoticon_Regex)
        # optional "hat" decorations above the face (e.g. *<, 3>, (), etc.)
        # common eye shapes (ASCII, letters, symbol variants) or the special '(:)'
        # optional "nose" characters: hyphen, apostrophe, o, caret, tilde
        # mouth shapes: parentheses, brackets, letters, and various symbols
        # "pixel‐art" kaomoji: multi‐character sequences like <3, (づ｡◕‿‿◕｡)づ, []==[], etc.
        # https://github.com/ygorg/Emoticon_Regex/blob/master/README.md
        _hat = r"(?:\*?[03<>]|\(\)|3>)"
        _eyes = r"(?:[¦\|:;=38Xxz@%+]|\(:\))"
        _nose = r"[-'o^~]"
        _mouth = r"[\)\(\|\]\[}{>3DdQPpoXxs@€*$#\/\\°~]"
        _pixelart = (
            r"<(?:/|\\)?3"
            r"|&\[ \]"
            r"|\[]==\[]"
            r"|\(___\(--#"
            r"|>°\)"
            r"|><"
            r"|69"
            r"|\(\.\\°\)"
            r"|\([_ ][Y¤\)()][_ ]\)"
            r"|\( [o\.] (?:\)\(|Y) [o\.] \)"
            r"|(?:\(_\)_\)|[c83])=+[D3]"
            r"|{\('\)}"
            r"|_@_/"
            r"|i@_"
            r"|@}[->',]+"
        )
        kaomoji = re.compile(rf"(?:{_hat}?{_eyes}'?{_nose}?{_mouth}|{_pixelart})")
        text = kaomoji.sub(SpecialTokens.EMO.value, text)

        # 10) Strip out any "unknown" kaomoji in parentheses (ASCII or full-width)
        generic_kaomoji = re.compile(r'(?:\(|（)[^()\s]{2,15}(?:\)|）)')
        text = generic_kaomoji.sub(SpecialTokens.EMO.value, text)

        # 11) Split on whitespace
        tokens = [tok for tok in text.split() if tok]
        return tokens

    def decode(self, encoding: Union[TorchTensor, Any]) -> List[str]:
        """Takes a BatchEncoding or a list of token IDs and returns a string."""
        # Handle list of token IDs directly
        if not TORCH_AVAILABLE:
            raise ImportError("torch is required for decode. Install it with: pip install torch")
        if not isinstance(encoding, torch.Tensor):
            raise ValueError(f"Decode expects torch.Tensor, got {type(encoding)}")
        
        tokens = [self.id_to_token.get(i, SpecialTokens.UNK.value) 
                  for i in encoding.tolist()]
        # Filter out special tokens if they exist
        special_token_values = [token.value for token in SpecialTokens]
        filtered_tokens = [tok for tok in tokens if tok not in special_token_values]
        return filtered_tokens

    @classmethod
    def is_available(cls) -> bool:
        if not TOKENIZER_PATH.exists():
            return False
        prefix = f"{cls.tokenizer_type}-"
        return any(
            d.is_dir() and d.name.startswith(prefix)
            for d in TOKENIZER_PATH.iterdir()
        )    
    
    @classmethod
    def train(cls, dataset: str, max_size: int = 50000, **kwargs) -> None:
        """
        Build and save a rule-based vocab of up to `max_size` tokens,
        where `dataset` is an lm_system.dataset.Dataset ID.
        """
        ds = Dataset.get(dataset)
        
        # Initialize unified preprocessor to ensure vocabulary includes special tokens
        unified_preprocessor = Preprocessor.get("unified")
        logger.info(f"Using UnifiedPreprocessor for tokenizer training on dataset '{dataset}'")

        # Count the tokens in the dataset using preprocessed text
        freq: Dict[str, int] = {}

        for text in ds:
            # Preprocess text with complete preprocessing pipeline
            processed_text = unified_preprocessor(text)
            # Remove the special tokens
            processed_text = " ".join(re.split(re_special_tokens, processed_text))

            for tok in cls._tokenize(cls, processed_text):
                freq[tok] = freq.get(tok, 0) + 1
        
        # Sort tokens by frequency
        sorted_tokens = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        vocabulary = [_.value for _ in SpecialTokens] + [_[0] for _ in sorted_tokens]
        
        if len(vocabulary) > max_size:
            vocabulary = vocabulary[:max_size]
        else:
            max_size = len(vocabulary)
            logger.warning(f"Given `max_size` is larger than possible. Training tokenizer with maxiumum vocabulary size of {max_size} instead")
        vocabulary = {v: k for k, v in enumerate(vocabulary)}

        # Save Tokenizer
        tokenizer_name = f"{cls.tokenizer_type}-{dataset}-{max_size}"
        cls.save_trained(tokenizer_name, dataset, max_size, vocabulary)


class BpeTokenizer(Tokenizer):
    """Byte-Pair Encoding tokenizer (subword-level).
    Learns merges over characters + </w> and produces a subword vocabulary.
    """
    tokenizer_type = "bpe"

    def __init__(self, 
                 tokenizer_name: str = None,
                 **kwargs):
        super().__init__() 
        self.tokenizer_name = tokenizer_name

        # Paths for vocab and merges
        vocab_path = cfg.TOKENIZER_PATH / tokenizer_name / "vocabulary.json"
        merges_path = cfg.TOKENIZER_PATH / tokenizer_name / "merges.json"

        # Load vocabulary
        self.vocab = json.load(open(vocab_path, 'r', encoding="utf-8"))

        # Build lookup maps
        self.token_to_id = self.vocab
        self.id_to_token = {idx: tok for tok, idx in self.vocab.items()}
        self.unk_token_id = self.token_to_id.get(SpecialTokens.UNK.value, -1)
        self.bos_token_id = self.token_to_id.get(SpecialTokens.BOS.value, -1)
        self.eos_token_id = self.token_to_id.get(SpecialTokens.EOS.value, -1)

        # Load merge rules (list of tuples, e.g. [["c", "a"], ["ca", "t"], ...])
        self.bpe_merges = json.load(open(merges_path, 'r', encoding="utf-8"))

    @classmethod
    def train(cls, dataset: str, max_size: int = 50000, **kwargs) -> None:
        """
        Build a BPE vocabulary & merge rules from the given Dataset.
        - `dataset`: identifier for lm_system.dataset.Dataset
        - `num_merges`: number of merge operations to perform
        """
        ds = Dataset.get(dataset)

        # Initialize unified preprocessor to ensure vocabulary includes special tokens
        unified_preprocessor = Preprocessor.get("unified")
        logger.info(f"Using UnifiedPreprocessor for BpeTokenizer training on dataset '{dataset}'")

        # 1) Build initial word-frequency dictionary, where each word is represented
        #    as a tuple of symbols: characters + an end-of-word marker '</w>'.
        #    E.g. "cat" -> ['c','a','t','</w>'].
        word_freq = {}
        for line in ds:
            # Preprocess text with complete preprocessing pipeline
            processed_line = unified_preprocessor(line)
            processed_line = " ".join(re.split(re_special_tokens, processed_line))

            for word in re.split(r"\s+", processed_line.strip()):
                if not word:
                    continue
                symbols = list(word) + ["</w>"]
                word_freq[tuple(symbols)] = word_freq.get(tuple(symbols), 0) + 1

        # Helper: count all symbol‐pair frequencies in the corpus
        def get_pair_counts(word_freq_dict):
            pairs = {}
            for symbols, freq in word_freq_dict.items():
                for i in range(len(symbols) - 1):
                    pair = (symbols[i], symbols[i+1])
                    pairs[pair] = pairs.get(pair, 0) + freq
            return pairs

        # 2) Merge until vocab size ≥ max_size or no pairs left
        merges = []
        while True:
            # current subword set
            subword_set = set()
            for symbols in word_freq:
                subword_set.update(symbols)

            if len(subword_set) >= max_size:
                break

            pair_counts = get_pair_counts(word_freq)
            if not pair_counts:
                break

            best = max(pair_counts, key=pair_counts.get)
            merges.append(list(best))

            # apply that merge everywhere
            pattern = re.compile(rf"(?<!\S){re.escape(best[0])}\s{re.escape(best[1])}(?!\S)")
            new_wf = {}
            for symbols, freq in word_freq.items():
                s = " ".join(symbols)
                s_new = pattern.sub(best[0] + best[1], s)
                new_wf[tuple(s_new.split())] = new_wf.get(tuple(s_new.split()), 0) + freq
            word_freq = new_wf

        # 3) Build final vocabulary of subwords
        subword_set = set()
        for symbols in word_freq:
            subword_set.update(symbols)
        subword_list = sorted(list(subword_set))

        # Filter out special tokens from subword list (they get reserved positions)
        special_token_values = [token.value for token in SpecialTokens]
        regular_subwords = [sw for sw in subword_list 
                            if sw not in special_token_values]
        
        # Build vocabulary with reserved positions for special tokens
        vocabulary = [_.value for _ in SpecialTokens] + regular_subwords

        if len(vocabulary) > max_size:
            vocabulary = vocabulary[:max_size]
        else:
            max_size = len(vocabulary)
            logger.warning(f"Given `max_size` is larger than possible. Training tokenizer with maxiumum vocabulary size of {max_size} instead")
        vocabulary = {v: k for k, v in enumerate(vocabulary)}

        tokenizer_name = f"{cls.tokenizer_type}-{dataset}-{max_size}"
        cls.save_trained(tokenizer_name, dataset, max_size, vocabulary)

        merges_path = TOKENIZER_PATH / tokenizer_name / "merges.json"
        json.dump(merges, open(str(merges_path), "w", encoding="utf-8"))

    def _apply_bpe(self, word: str) -> List[str]:
        """
        Given a single word (string), apply the stored BPE merges iteratively
        to produce a list of subword tokens.
        E.g. 'low' -> ['l','ow','</w>'] depending on merges.
        """
        # Represent as list of symbols: characters + '</w>'
        symbols = list(word) + ["</w>"]

        # Build a mapping from (symbol_i, symbol_{i+1}) -> rank (merge order)
        merge_ranks = {tuple(pair): idx for idx, pair in enumerate(self.bpe_merges)}

        # Merge loop: repeatedly merge the highest‐priority adjacent pair
        while True:
            # Collect all adjacent pairs with their ranks
            pairs = [(symbols[i], symbols[i + 1]) for i in range(len(symbols)-1)]
            candidate_ranks = {
                pair: merge_ranks[pair]
                for pair in pairs
                if pair in merge_ranks
            }
            if not candidate_ranks:
                break  # no more merges available

            # Pick the best pair to merge (lowest rank index)
            best_pair = min(candidate_ranks, key=lambda p: merge_ranks[p])
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and (symbols[i], symbols[i + 1]) == best_pair:
                    new_symbols.append(symbols[i] + symbols[i + 1])
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols

        return symbols

    def _tokenize(self, text: str) -> List[str]:
        """Split text on whitespace, then apply BPE to each "word"."""
        tokens = []
        for word in re.split(r"\s+", text.strip()):
            if not word:
                continue
            subwords = self._apply_bpe(word)
            tokens.extend(subwords)
        return tokens

    def decode(self, encoding: Union[TorchTensor, Any]) -> List[str]:
        """
        Reconstruct a string from BPE IDs. 
        Joins subwords, removing the end-of-word token. 
        """
        if not TORCH_AVAILABLE:
            raise ImportError("torch is required for decode. Install it with: pip install torch")
        if not isinstance(encoding, torch.Tensor):
            raise ValueError(f"Decode expects torch.Tensor, got {type(encoding)}")
    
        ids = encoding.tolist()
        subwords = [self.id_to_token.get(i, SpecialTokens.UNK) for i in ids]
        # Remove [START]/[END] if present
        subwords = [sw for sw in subwords if sw not in (SpecialTokens.BOS, SpecialTokens.EOS)]
        words = []
        current = ""
        for sw in subwords:
            if sw.endswith("</w>"):
                current += sw[:-4]  # drop the </w> marker
                words.append(current)
                current = ""
            else:
                current += sw
        # In case last token didn't end with </w>
        if current:
            words.append(current)
        return words

    @classmethod
    def is_available(cls) -> bool:
        if not TOKENIZER_PATH.exists():
            return False
        prefix = f"{cls.tokenizer_type}-"
        return any(
            d.is_dir() and d.name.startswith(prefix)
            for d in TOKENIZER_PATH.iterdir()
        )


if __name__ == "__main__":
    logger.info(f"Available Tokenizers: {Tokenizer.configurations()}")
    t = Tokenizer.from_pretrained("whitespace-loremipsum-439")
    print(t("[BOS] Lorem ipsum dolor sit amet, [SEP] consectetur adipiscing elit. [EOS]"))
