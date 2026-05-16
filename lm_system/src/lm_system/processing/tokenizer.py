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
import torch
from lm_system.processing.dataset import Dataset
from lm_system.processing.preprocessor import Preprocessor
from lm_system.utility.types import SpecialTokens, re_special_tokens
from collections import UserDict
from typing import List, Optional, Dict, Any, Tuple, Set
from lm_system.settings import TOKENIZER_PATH, TOKENIZER_CONFIG_PATH
from abc import ABC, abstractmethod
import re
import yaml
import json
import random
import math
import unicodedata
import heapq
try:
    import resource
except ImportError:
    resource = None
from collections import Counter, defaultdict
from dataclasses import dataclass


logger = cfg.MODULE_LOG


class BatchEncoding(UserDict):
    """ Adapted from Huggingfacer to be compatible with their interface.
    This simply packages the tokenized texts in a dict.
    See: 
        https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/tokenization_utils_base.py#L193
    """

    def __init__(self, 
                 data: Dict[str, torch.Tensor]):
        if not ('input_ids' in data and 
                'attention_mask' in data and
                isinstance(data['input_ids'], torch.Tensor) and
                isinstance(data['attention_mask'], torch.Tensor)):
            raise ValueError('Malformed encoding. BatchEncoding data should contain' \
            '`input_ids` and `attention_mask` as torch.Tensor')
        if len(data['input_ids'].shape) != 2:
            raise ValueError(f"Malformed encoding. `input_ids` should be a 2D torch.Tensor, found {len(data['input_ids'].shape)}")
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
        for tok in cls._all_subclasses():
            if tokenizer_type == tok.tokenizer_type: 
                return tok
        raise ValueError(f"No registered tokenizer with the name {tokenizer_type}")

    @classmethod
    def _all_subclasses(cls) -> List[type]:
        """Return all subclasses, including indirect ones."""
        all_subs = set()
        queue = list(cls.__subclasses__())
        while queue:
            sub = queue.pop()
            if sub in all_subs:
                continue
            all_subs.add(sub)
            queue.extend(sub.__subclasses__())
        return list(all_subs)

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
        return [{"name": tok.tokenizer_type, "description": tok.__doc__} for tok in cls._all_subclasses()]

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
        tokens = self.tokenize(text)
        ids = [
            self.token_to_id[tok] 
            if tok in self.token_to_id 
            else self.token_to_id[SpecialTokens.UNK.value]
            for tok in tokens
        ]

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
        elif len(vocabulary) < max_size:
            max_size = len(vocabulary)
            logger.warning(f"Given `max_size` is larger than possible. Training tokenizer with maxiumum vocabulary size of {max_size} instead")
        vocabulary = {v: k for k, v in enumerate(vocabulary)}

        # Save Tokenizer
        tokenizer_name = f"{cls.tokenizer_type}-{dataset}-{max_size}"
        cls.save_trained(tokenizer_name, dataset, max_size, vocabulary)
    
    def decode(self, encoding: torch.Tensor) -> List[str]:
        """Takes a BatchEncoding or a list of token IDs and returns a list of string tokens."""
        # If input is a list of ints, decode directly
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

    def decode(self, encoding: torch.Tensor) -> List[str]:
        """Takes a BatchEncoding or a list of token IDs and returns a string."""
        # Handle list of token IDs directly
        if not isinstance(encoding, torch.Tensor):
            raise ValueError(f"Decode expects torch.Tensor, got {type(encoding)}")
        
        tokens = [self.id_to_token.get(i, SpecialTokens.UNK.value) 
                  for i in encoding.tolist()]
        # Filter out special tokens if they exist
        filtered_tokens = [tok for tok in tokens if tok not in SpecialTokens]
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
        elif len(vocabulary) < max_size:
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

            # apply that merge everywhere (use lambda so replacement is literal, not regex-escaped)
            pattern = re.compile(rf"(?<!\S){re.escape(best[0])}\s{re.escape(best[1])}(?!\S)")
            repl = best[0] + best[1]
            new_wf = {}
            for symbols, freq in word_freq.items():
                s = " ".join(symbols)
                s_new = pattern.sub(lambda m: repl, s)
                new_wf[tuple(s_new.split())] = new_wf.get(tuple(s_new.split()), 0) + freq
            word_freq = new_wf

        # 3) Build final vocabulary of subwords
        subword_set = set()
        for symbols in word_freq:
            subword_set.update(symbols)
        subword_list = sorted(list(subword_set))

        # Filter out special tokens from subword list (they get reserved positions)
        special_values = {e.value for e in SpecialTokens}
        regular_subwords = [sw for sw in subword_list 
                            if sw not in special_values]
        
        # Build vocabulary with reserved positions for special tokens
        vocabulary = [_.value for _ in SpecialTokens] + regular_subwords

        if len(vocabulary) > max_size:
            vocabulary = vocabulary[:max_size]
        elif len(vocabulary) < max_size:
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

    def decode(self, encoding: torch.Tensor) -> List[str]:
        """
        Reconstruct a string from BPE IDs. 
        Joins subwords, removing the end-of-word token. 
        """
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


class UnigramTokenizer(Tokenizer):
    """Unigram tokenizer trained with EM and pruning."""
    tokenizer_type = "unigram"
    whitespace_marker = "▁"

    def __init__(self, 
                 tokenizer_name: str = None,
                 **kwargs):
        super().__init__()
        self.tokenizer_name = tokenizer_name
        self.use_whitespace_marker = bool(kwargs.get("use_whitespace_marker", False))

        vocab_path = cfg.TOKENIZER_PATH / tokenizer_name / "vocabulary.json"
        scores_path = cfg.TOKENIZER_PATH / tokenizer_name / "scores.json"

        self.vocab = json.load(open(vocab_path, 'r', encoding="utf-8"))
        if isinstance(self.vocab, list):
            self.vocab = {tok: idx for idx, tok in enumerate(self.vocab)}

        self.scores = json.load(open(scores_path, 'r', encoding="utf-8"))

        self.token_to_id = self.vocab
        self.id_to_token = {idx: tok for tok, idx in self.vocab.items()}
        self.unk_token_id = self.token_to_id.get(SpecialTokens.UNK.value, -1)
        self.bos_token_id = self.token_to_id.get(SpecialTokens.BOS.value, -1)
        self.eos_token_id = self.token_to_id.get(SpecialTokens.EOS.value, -1)

        self.max_token_length = max((len(tok) for tok in self.vocab.keys()), default=1)

    @classmethod
    def _pre_tokenize_text(cls, text: str, use_whitespace_marker: bool = False) -> List[str]:
        if use_whitespace_marker:
            normalized = re.sub(r"\s+", " ", text.strip())
            if not normalized:
                return []
            tokens = re.findall(r"\w+|[^\w\s]", normalized)
            sp_text = cls.whitespace_marker + " ".join(tokens).replace(" ", cls.whitespace_marker)
            return [sp_text]

        # if use_whitespace_marker:
        #     tokens = []
        #     for chunk in re.split(r"\s+", text.strip()):
        #         if not chunk:
        #             continue
        #         pieces = re.findall(r"\w+|[^\w\s]", chunk)
        #         if not pieces:
        #             continue
        #         for piece in pieces:
        #             if re.match(r"^\w+$", piece):
        #                 tokens.append(cls.whitespace_marker + piece)
        #             else:
        #                 tokens.append(piece)
        #     return tokens

        tokens = []
        for chunk in re.split(r"\s+", text.strip()):
            if not chunk:
                continue
            pieces = re.findall(r"\w+|[^\w\s]", chunk)
            if not pieces:
                continue
            tokens.extend(pieces)
        return tokens

    @staticmethod
    def _logsumexp(a: float, b: float) -> float:
        if a == -math.inf:
            return b
        if b == -math.inf:
            return a
        if a < b:
            a, b = b, a
        return a + math.log1p(math.exp(b - a))

    def _viterbi_segment(self, word: str) -> List[str]:
        scores = self.scores
        vocab_set = set(self.vocab.keys())
        max_len = self.max_token_length
        n = len(word)
        dp = [-math.inf] * (n + 1)
        back = [None] * (n + 1)
        dp[0] = 0.0

        for i in range(n):
            if dp[i] == -math.inf:
                continue
            for l in range(1, max_len + 1):
                j = i + l
                if j > n:
                    break
                sub = word[i:j]
                if sub not in vocab_set:
                    continue
                score = scores.get(sub, -math.inf)
                cand = dp[i] + score
                if cand > dp[j]:
                    dp[j] = cand
                    back[j] = (i, sub)

        if dp[n] == -math.inf:
            return [SpecialTokens.UNK.value]

        pieces = []
        idx = n
        while idx > 0:
            prev = back[idx]
            if prev is None:
                return [SpecialTokens.UNK.value]
            idx, tok = prev
            pieces.append(tok)
        pieces.reverse()
        return pieces

    def _tokenize(self, text: str) -> List[str]:
        tokens = []
        if self.use_whitespace_marker:
            sp_texts = self._pre_tokenize_text(text, use_whitespace_marker=True)
            for sp_text in sp_texts:
                tokens.extend(self._viterbi_segment(sp_text))
            return tokens

        for word in self._pre_tokenize_text(text, use_whitespace_marker=False):
            tokens.extend(self._viterbi_segment(word))
        return tokens

    def decode(self, encoding: torch.Tensor) -> List[str]:
        if not isinstance(encoding, torch.Tensor):
            raise ValueError(f"Decode expects torch.Tensor, got {type(encoding)}")

        ids = encoding.tolist()
        tokens = [self.id_to_token.get(i, SpecialTokens.UNK.value) for i in ids]
        filtered = [t for t in tokens if t not in (SpecialTokens.BOS.value, SpecialTokens.EOS.value)]

        special_values = {_.value for _ in SpecialTokens}
        if self.use_whitespace_marker:
            pieces = []
            for tok in filtered:
                if tok in special_values:
                    continue
                pieces.append(tok)
            text = "".join(pieces)
            text = text.replace(self.whitespace_marker, " ").strip()
            return text

        text_parts = []
        for tok in filtered:
            if tok in special_values:
                continue
            if not text_parts:
                text_parts.append(tok)
                continue
            if re.match(r"^[^\w\s]$", tok):
                text_parts[-1] = text_parts[-1] + tok
            else:
                text_parts.append(" " + tok)
        return "".join(text_parts)

    @classmethod
    def train(cls, dataset: str, max_size: int = 50000, **kwargs) -> None:
        ds = Dataset.get(dataset)
        unified_preprocessor = Preprocessor.get("unified")
        logger.info(f"Using UnifiedPreprocessor for UnigramTokenizer training on dataset '{dataset}'")
        use_whitespace_marker = bool(kwargs.get("use_whitespace_marker", False))

        # Memory-safe defaults for very large corpora (e.g., Gutenberg-scale).
        dataset_name = str(getattr(ds, "dataset_name", ""))
        is_large_corpus = dataset_name == "gutenberg"
        if hasattr(ds, "file_path"):
            try:
                is_large_corpus = is_large_corpus or (Path(ds.file_path).exists() and Path(ds.file_path).stat().st_size >= 2 * 1024**3)
            except OSError:
                pass

        initial_vocab_default = max(max_size * 2, 5000)
        max_subword_types_default = max(initial_vocab_default * 2, 100000)
        max_word_types_default = max(initial_vocab_default * 4, 200000)
        min_word_freq_default = 2 if is_large_corpus else 1

        max_substring_len = int(kwargs.get("max_substring_len", 10))
        initial_vocab_size = int(kwargs.get("initial_vocab_size", initial_vocab_default))
        percent_to_remove = float(kwargs.get("percent_to_remove", 0.1))
        max_word_types = int(kwargs.get("max_word_types", max_word_types_default))
        max_subword_types = int(kwargs.get("max_subword_types", max_subword_types_default))
        min_word_freq = int(kwargs.get("min_word_freq", min_word_freq_default))
        score_eval_limit = int(kwargs.get("score_eval_limit", 50000))

        if percent_to_remove <= 0.0 or percent_to_remove >= 1.0:
            raise ValueError("percent_to_remove must be in the interval (0, 1)")

        logger.info(
            "Unigram training config: "
            f"initial_vocab_size={initial_vocab_size}, max_word_types={max_word_types}, "
            f"max_subword_types={max_subword_types}, min_word_freq={min_word_freq}, "
            f"score_eval_limit={score_eval_limit}, large_corpus={is_large_corpus}"
        )

        def prune_counter(counter: Counter, max_items: int, min_freq: int = 1) -> Counter:
            if min_freq > 1:
                counter = Counter({k: v for k, v in counter.items() if v >= min_freq})
            if max_items > 0 and len(counter) > max_items:
                counter = Counter(dict(counter.most_common(max_items)))
            return counter

        word_freq = Counter()
        for line in ds:
            processed_line = unified_preprocessor(line)
            processed_line = " ".join(re.split(re_special_tokens, processed_line))
            if use_whitespace_marker:
                normalized = re.sub(r"\s+", " ", processed_line.strip())
                if not normalized:
                    continue
                tokens = re.findall(r"\w+|[^\w\s]", normalized)
                sp_text = cls.whitespace_marker + " ".join(tokens).replace(" ", cls.whitespace_marker)
                for part in [p for p in sp_text.split(cls.whitespace_marker) if p]:
                    word_freq[cls.whitespace_marker + part] += 1
            else:
                for tok in cls._pre_tokenize_text(processed_line, use_whitespace_marker=False):
                    word_freq[tok] += 1
            if len(word_freq) > max_word_types * 2:
                word_freq = prune_counter(word_freq, max_word_types, min_freq=1)

        word_freq = prune_counter(word_freq, max_word_types, min_freq=1)
        filtered_word_freq = prune_counter(word_freq, max_word_types, min_word_freq)
        if not filtered_word_freq:
            if min_word_freq > 1:
                logger.warning(
                    "word_freq became empty after min_word_freq filtering; retrying with min_word_freq=1"
                )
                filtered_word_freq = word_freq
            if not filtered_word_freq:
                raise ValueError(
                    "Unigram training produced an empty word frequency table. "
                    "Verify dataset streaming/preprocessing and try lowering min_word_freq."
                )
        word_freq = filtered_word_freq

        special_tokens = [_.value for _ in SpecialTokens]
        char_freqs = Counter()
        subword_freqs = Counter()
        for word, freq in word_freq.items():
            word_len = len(word)
            max_len = min(word_len, max_substring_len)
            for i in range(word_len):
                char_freqs[word[i]] += freq
                for j in range(i + 2, min(word_len, i + max_substring_len) + 1):
                    subword_freqs[word[i:j]] += freq
            if len(subword_freqs) > max_subword_types * 2:
                subword_freqs = prune_counter(subword_freqs, max_subword_types, min_word_freq)

        subword_freqs = prune_counter(subword_freqs, max_subword_types, min_word_freq)

        max_subwords = max(0, initial_vocab_size - len(char_freqs))
        token_freqs = dict(char_freqs)
        token_freqs.update(dict(subword_freqs.most_common(max_subwords)))
        logger.info(f"Initial Unigram vocab size: {len(token_freqs)}")

        def build_model_costs(freqs: Dict[str, int]) -> Dict[str, float]:
            total = sum(freqs.values())
            return {tok: -math.log(freq / total) for tok, freq in freqs.items()}

        def encode_word(word: str, model_costs: Dict[str, float]) -> Tuple[List[str], Optional[float]]:
            best = [{"start": 0, "score": 0.0}] + [{"start": None, "score": None} for _ in range(len(word))]
            for start_idx in range(len(word)):
                best_score = best[start_idx]["score"]
                if best_score is None:
                    continue
                for end_idx in range(start_idx + 1, len(word) + 1):
                    token = word[start_idx:end_idx]
                    if token in model_costs:
                        score = best_score + model_costs[token]
                        if best[end_idx]["score"] is None or score < best[end_idx]["score"]:
                            best[end_idx] = {"start": start_idx, "score": score}

            segmentation = best[-1]
            if segmentation["score"] is None:
                return [SpecialTokens.UNK.value], None

            score = segmentation["score"]
            start = segmentation["start"]
            end = len(word)
            tokens = []
            while start != 0:
                tokens.insert(0, word[start:end])
                next_start = best[start]["start"]
                end = start
                start = next_start
            tokens.insert(0, word[start:end])
            return tokens, score

        def compute_loss_and_counts(model_costs: Dict[str, float]) -> Tuple[float, Counter]:
            loss = 0.0
            token_counts = Counter()
            for word, freq in word_freq.items():
                tokens, word_loss = encode_word(word, model_costs)
                if word_loss is None:
                    continue
                loss += freq * word_loss
                for tok in tokens:
                    token_counts[tok] += freq
            return loss, token_counts

        def compute_replacement_cost(token: str, model_costs: Dict[str, float]) -> Optional[float]:
            if len(token) == 1:
                return model_costs.get(token)
            best = [{"start": 0, "score": 0.0}] + [{"start": None, "score": None} for _ in range(len(token))]
            for start_idx in range(len(token)):
                best_score = best[start_idx]["score"]
                if best_score is None:
                    continue
                for end_idx in range(start_idx + 1, len(token) + 1):
                    piece = token[start_idx:end_idx]
                    if piece == token:
                        continue
                    piece_cost = model_costs.get(piece)
                    if piece_cost is None:
                        continue
                    score = best_score + piece_cost
                    if best[end_idx]["score"] is None or score < best[end_idx]["score"]:
                        best[end_idx] = {"start": start_idx, "score": score}
            return best[-1]["score"]

        def compute_scores(model_costs: Dict[str, float]) -> Tuple[Dict[str, float], float]:
            model_loss, token_counts = compute_loss_and_counts(model_costs)
            scores = {}
            multi_char_tokens = [tok for tok in model_costs.keys() if len(tok) > 1]
            if len(multi_char_tokens) > score_eval_limit:
                # Keep the scoring set bounded for large runs: low-use tokens are pruned first.
                eval_candidates = sorted(
                    multi_char_tokens,
                    key=lambda t: token_counts.get(t, 0)
                )[:score_eval_limit]
            else:
                eval_candidates = multi_char_tokens

            eval_set = set(eval_candidates)
            for tok, tok_cost in model_costs.items():
                if len(tok) == 1:
                    continue
                if tok not in eval_set:
                    scores[tok] = 0.0
                    continue
                if token_counts.get(tok, 0) == 0:
                    scores[tok] = 0.0
                    continue
                repl_cost = compute_replacement_cost(tok, model_costs)
                if repl_cost is None:
                    scores[tok] = float("inf")
                    continue
                scores[tok] = (repl_cost - tok_cost) * token_counts[tok]
            return scores, model_loss

        model_costs = build_model_costs(token_freqs)
        total_words = sum(word_freq.values()) or 1
        _, model_loss = compute_scores(model_costs)
        avg_loss = model_loss / total_words
        logger.info(f"Iteration 1 - avg NLL {avg_loss:.4f}")

        step = 1
        while len(model_costs) > max_size:
            scores, model_loss = compute_scores(model_costs)
            sorted_scores = sorted(scores.items(), key=lambda x: x[1])
            remove_count = max(1, int(len(model_costs) * percent_to_remove))

            removed = 0
            for tok, _ in sorted_scores:
                if len(tok) == 1:
                    continue
                if tok in token_freqs:
                    token_freqs.pop(tok, None)
                    removed += 1
                if removed >= remove_count:
                    break

            model_costs = build_model_costs(token_freqs)
            step += 1
            new_loss, _ = compute_loss_and_counts(model_costs)
            avg_loss = new_loss / total_words
            logger.info(f"Iteration {step} - avg NLL {avg_loss:.4f}")
            logger.info(f"Pruned Unigram vocab to {len(model_costs)} tokens")

        scores = {tok: -cost for tok, cost in model_costs.items()}

        final_tokens = sorted(scores.keys(), key=lambda t: scores.get(t, -math.inf), reverse=True)
        vocab_list = special_tokens + final_tokens

        if len(vocab_list) > max_size:
            vocab_list = vocab_list[:max_size]
        elif len(vocab_list) < max_size:
            max_size = len(vocab_list)
            logger.warning(f"Given `max_size` is larger than possible. Training tokenizer with maxiumum vocabulary size of {max_size} instead")

        vocabulary = {v: k for k, v in enumerate(vocab_list)}
        tokenizer_name = f"{cls.tokenizer_type}-{dataset}-{max_size}"
        cls.save_trained(tokenizer_name, dataset, max_size, vocabulary)

        scores_path = cfg.TOKENIZER_PATH / tokenizer_name / "scores.json"
        final_scores = {tok: scores[tok] for tok in vocab_list if tok in scores}
        with open(scores_path, "w", encoding="utf-8") as sf:
            json.dump(final_scores, sf, indent=2, ensure_ascii=False)

        if use_whitespace_marker:
            cfg_file = TOKENIZER_CONFIG_PATH / f"{tokenizer_name}.yaml"
            if cfg_file.exists():
                cfg_data = yaml.safe_load(open(cfg_file, "r", encoding="utf-8")) or {}
                cfg_data["use_whitespace_marker"] = True
                with open(str(cfg_file), "w", encoding="utf-8") as cf:
                    yaml.safe_dump(cfg_data, cf, default_flow_style=False)

    @classmethod
    def is_available(cls) -> bool:
        if not TOKENIZER_PATH.exists():
            return False
        prefix = f"{cls.tokenizer_type}-"
        return any(
            d.is_dir() and d.name.startswith(prefix)
            for d in TOKENIZER_PATH.iterdir()
        )


class WordPieceTokenizer(Tokenizer):
    """WordPiece tokenizer (BERT-style).
    
    Uses custom pre-tokenizer and follows HuggingFace WordPiece training approach.
    """
    tokenizer_type = "wordpiece"
    continuation_prefix = "##"

    @staticmethod
    def _pretokenize(text: str) -> List[str]:
        """Custom pre-tokenizer matching HuggingFace behavior."""
        if not text:
            return []

        def pretokenize_chunk(chunk: str) -> List[str]:
            if not chunk:
                return []

            # Protect unicode ellipsis
            chunk = chunk.replace("…", "<ELLIPSIS>")

            # NFKC normalize
            chunk = unicodedata.normalize("NFKC", chunk)

            # Normalize quotes/dashes
            chunk = chunk.replace("\u2018", "'").replace("\u2019", "'")
            chunk = chunk.replace("\u201c", '"').replace("\u201d", '"')
            chunk = chunk.replace("\u2013", "—").replace("\u2014", "—")

            # Restore protected ellipsis
            chunk = chunk.replace("<ELLIPSIS>", "…")

            # Token regex
            pattern = re.compile(
                r"""
                \d+(?:st|nd|rd|th)          # ordinals like 22nd
                | \d+                        # numbers
                | [^\W\d_]+                  # words (letters only)
                | …                          # unicode ellipsis
                | _                          # underscore
                | [^\w\s]                    # any single punctuation
                """,
                flags=re.UNICODE | re.VERBOSE
            )

            return pattern.findall(chunk)

        parts = re.split(re_special_tokens, text)
        specials = re.findall(re_special_tokens, text)
        tokens = []
        for part in parts:
            if part:
                tokens.extend(pretokenize_chunk(part))
            if specials:
                tokens.append(specials.pop(0))

        return tokens

    @classmethod
    def _compute_pair_scores(cls, word_freqs: Dict[str, int], splits_dict: Dict[str, List[str]]):
        """Compute WordPiece pair scores for the current splits."""
        letter_freqs = defaultdict(int)
        pair_freqs = defaultdict(int)
        denominator = None
        
        for word, freq in word_freqs.items():
            split = splits_dict[word]
            if len(split) == 1:
                letter_freqs[split[0]] += freq
                continue
            
            for i in range(len(split) - 1):
                pair = (split[i], split[i + 1])
                letter_freqs[split[0]] += freq
                pair_freqs[pair] += freq
            
            letter_freqs[split[-1]] += freq

            denominator = letter_freqs[split[0]] * letter_freqs[split[-1]]
            if denominator == 0:
                continue

        if not denominator:
            return {}

        return {
            pair: freq / denominator
            for pair, freq in pair_freqs.items()
        }

    @classmethod
    def _merge_pair(cls, a: str, b: str, word_freqs: Dict[str, int], splits_dict: Dict[str, List[str]]):
        """Merge a pair across all splits and return updated splits."""
        for word in word_freqs:
            split = splits_dict[word]
            if len(split) == 1:
                continue
            
            i = 0
            while i < len(split) - 1:
                if split[i] == a and split[i + 1] == b:
                    merge = a + b[2:] if b.startswith(cls.continuation_prefix) else a + b
                    split = split[:i] + [merge] + split[i + 2:]
                else:
                    i += 1
            splits_dict[word] = split
        
        return splits_dict

    def _encode_word(self, word: str) -> List[str]:
        """Encode a single word using greedy longest-match."""
        tokens = []
        while len(word) > 0:
            i = len(word)
            # Try longest substring first
            while i > 0 and word[:i] not in self.token_to_id:
                i -= 1
            
            if i == 0:
                return [SpecialTokens.UNK.value]
            
            tokens.append(word[:i])
            word = word[i:]
            
            # Add ## prefix to continuation
            if len(word) > 0:
                word = f"{self.continuation_prefix}{word}"
        
        return tokens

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

    @classmethod
    def train(cls,
              dataset: str,
              max_size: int = 50000,
              min_freq: int = 2,
              **kwargs) -> None:
        """Train WordPiece tokenizer using HuggingFace approach."""
        
        ds = Dataset.get(dataset)
        unified_preprocessor = Preprocessor.get("unified")
        logger.info(f"Training WordPieceTokenizer on dataset '{dataset}'")
        batch_size = int(kwargs.get("batch_size", 1000))
        max_unique_words = int(kwargs.get("max_unique_words", 200_000))
        max_words_for_splits = int(kwargs.get("max_words_for_splits", 50_000))
        max_token_length = kwargs.get("max_token_length")
        max_digit_count = kwargs.get("max_digit_count")
        max_underscore_count = kwargs.get("max_underscore_count")

        # Step 1: Pre-tokenize using our custom pre-tokenizer
        def my_pretokenize(text: str):
            return cls._pretokenize(text)

        # Step 2: Build word frequencies
        def should_keep_token(token: str) -> bool:
            if not token:
                return False
            if max_token_length is not None and len(token) > max_token_length:
                return False
            if max_digit_count is not None:
                digit_count = sum(1 for ch in token if ch.isdigit())
                if digit_count > max_digit_count:
                    return False
            if max_underscore_count is not None:
                if token.count("_") > max_underscore_count:
                    return False
            return True

        def prune_word_freqs(freqs: Dict[str, int], limit: int) -> Dict[str, int]:
            if len(freqs) <= limit:
                return freqs
            top_items = sorted(freqs.items(), key=lambda x: x[1], reverse=True)[:limit]
            return {w: f for w, f in top_items}

        word_freqs: Dict[str, int] = defaultdict(int)
        batch_seen = 0
        for text in ds:
            text = unified_preprocessor(text)
            text = " ".join(re.split(re_special_tokens, text))
            words = my_pretokenize(text)
            for word in words:
                if not should_keep_token(word):
                    continue
                # Use get() to be robust when word_freqs has been pruned to a plain dict
                word_freqs[word] = word_freqs.get(word, 0) + 1
            batch_seen += 1
            if batch_seen >= batch_size:
                if len(word_freqs) > max_unique_words:
                    word_freqs = prune_word_freqs(word_freqs, max_unique_words)
                batch_seen = 0

        if len(word_freqs) > max_unique_words:
            word_freqs = prune_word_freqs(word_freqs, max_unique_words)

        # Filter by minimum frequency
        if min_freq > 1:
            word_freqs = {w: f for w, f in word_freqs.items() if f >= min_freq}

        if len(word_freqs) > max_words_for_splits:
            word_freqs = prune_word_freqs(word_freqs, max_words_for_splits)

        logger.info(f"Collected {len(word_freqs)} unique words for splits")

        # Step 3: Build alphabet (base characters)
        alphabet_set: Set[str] = set()
        for word in word_freqs.keys():
            if not word:
                continue
            alphabet_set.add(word[0])
            for letter in word[1:]:
                token = f"{cls.continuation_prefix}{letter}"
                alphabet_set.add(token)

        alphabet = sorted(alphabet_set)

        # Step 4: Initialize vocabulary with special tokens + alphabet
        vocab = [_.value for _ in SpecialTokens] + alphabet
        vocab_set = set(vocab)

        logger.info(f"Initial vocabulary size: {len(vocab)}")

        # Step 5: Initialize splits (each word split into characters)
        splits = {
            word: [c if i == 0 else f"{cls.continuation_prefix}{c}" for i, c in enumerate(word)]
            for word in word_freqs.keys()
        }

        merges = []
        if len(vocab) >= max_size:
            logger.warning(
                f"Initial vocabulary size ({len(vocab)}) >= max_size ({max_size}); "
                f"training will stop with max_size set to {len(vocab)}."
            )
            max_size = len(vocab)

        # Step 6: Build initial letter/pair frequencies
        letter_freqs: Dict[str, int] = defaultdict(int)
        pair_freqs: Dict[Tuple[str, str], int] = defaultdict(int)
        token_to_pairs: Dict[str, Set[Tuple[str, str]]] = defaultdict(set)

        for word, freq in word_freqs.items():
            symbols = splits[word]
            for s in symbols:
                letter_freqs[s] += freq
            for i in range(len(symbols) - 1):
                pair = (symbols[i], symbols[i + 1])
                pair_freqs[pair] += freq

        for pair in pair_freqs.keys():
            token_to_pairs[pair[0]].add(pair)
            token_to_pairs[pair[1]].add(pair)

        def pair_score(pair: Tuple[str, str]) -> Optional[float]:
            freq = pair_freqs.get(pair, 0)
            if freq <= 0:
                return None
            denom = letter_freqs.get(pair[0], 0) * letter_freqs.get(pair[1], 0)
            if denom <= 0:
                return None
            return freq / denom

        def push_pair_score(pair: Tuple[str, str], heap: List[Tuple[float, str, str]]) -> None:
            score = pair_score(pair)
            if score is None:
                return
            heapq.heappush(heap, (-score, pair[0], pair[1]))

        def adjust_letter(token: str, delta: int) -> None:
            new_val = letter_freqs.get(token, 0) + delta
            if new_val <= 0:
                letter_freqs.pop(token, None)
            else:
                letter_freqs[token] = new_val

        def add_pair(pair: Tuple[str, str], delta: int) -> None:
            if delta == 0:
                return
            new_val = pair_freqs.get(pair, 0) + delta
            if new_val <= 0:
                pair_freqs.pop(pair, None)
                token_to_pairs[pair[0]].discard(pair)
                token_to_pairs[pair[1]].discard(pair)
            else:
                pair_freqs[pair] = new_val
                token_to_pairs[pair[0]].add(pair)
                token_to_pairs[pair[1]].add(pair)

        heap: List[Tuple[float, str, str]] = []
        for pair in pair_freqs.keys():
            push_pair_score(pair, heap)

        # Step 7: Iteratively merge best pairs with incremental updates
        merge_count = 0
        while len(vocab) < max_size:
            best_pair = None
            best_score = None

            while heap:
                neg_score, a, b = heapq.heappop(heap)
                current_score = pair_score((a, b))
                if current_score is None:
                    continue
                if abs(current_score + neg_score) > 1e-12:
                    heapq.heappush(heap, (-current_score, a, b))
                    continue
                best_pair = (a, b)
                best_score = current_score
                break

            if best_pair is None:
                logger.info("No more pairs to merge")
                break

            a, b = best_pair
            new_token = (
                a + b[2:]
                if b.startswith(cls.continuation_prefix)
                else a + b
            )

            merges.append({
                "a": a,
                "b": b,
                "new_token": new_token,
                "score": float(best_score) if best_score is not None else None,
            })

            if new_token not in vocab_set:
                vocab.append(new_token)
                vocab_set.add(new_token)

            affected_tokens = {a, b, new_token}

            for word, freq in word_freqs.items():
                symbols = splits[word]
                if len(symbols) < 2:
                    continue

                i = 0
                changed = False
                while i < len(symbols) - 1:
                    if symbols[i] == a and symbols[i + 1] == b:
                        left = symbols[i - 1] if i > 0 else None
                        right = symbols[i + 2] if i + 2 < len(symbols) else None

                        if left is not None:
                            add_pair((left, a), -freq)
                        add_pair((a, b), -freq)
                        if right is not None:
                            add_pair((b, right), -freq)

                        if left is not None:
                            add_pair((left, new_token), freq)
                        if right is not None:
                            add_pair((new_token, right), freq)

                        adjust_letter(a, -freq)
                        adjust_letter(b, -freq)
                        adjust_letter(new_token, freq)

                        symbols[i:i + 2] = [new_token]
                        changed = True
                        i += 1
                    else:
                        i += 1

                if changed:
                    splits[word] = symbols

            touched_pairs: Set[Tuple[str, str]] = set()
            for token in affected_tokens:
                for pair in token_to_pairs.get(token, set()):
                    touched_pairs.add(pair)
            for pair in touched_pairs:
                push_pair_score(pair, heap)

            merge_count += 1
            if merge_count % 500 == 0:
                rss_msg = ""
                if resource is not None:
                    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                    rss_msg = f" | RSS: {rss_kb} KB"
                logger.info(
                    f"Merges: {merge_count} | vocab size: {len(vocab)} | "
                    f"active pairs: {len(pair_freqs)}{rss_msg}"
                )

        # Step 7: Save vocabulary
        vocabulary = {token: idx for idx, token in enumerate(vocab)}
        tokenizer_name = f"{cls.tokenizer_type}-{dataset}-{len(vocab)}"
        cls.save_trained(tokenizer_name, dataset, len(vocab), vocabulary)
        merges_path = TOKENIZER_PATH / tokenizer_name / "merges.json"
        with open(merges_path, "w", encoding="utf-8") as mf:
            json.dump(merges, mf, ensure_ascii=False)
        
        logger.info(f"Training complete. Final vocabulary size: {len(vocab)}")

    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text using WordPiece algorithm."""
        
        # Pre-tokenize
        def my_pretokenize(text: str):
            return self._pretokenize(text)

        def is_punct(tok: str) -> bool:
            """Check if token is single punctuation."""
            return bool(re.fullmatch(r"[^\w\s]", tok, flags=re.UNICODE))

        # Pre-tokenize and encode each word
        pre_tokens = my_pretokenize(text)
        output_tokens = []
        
        for token in pre_tokens:
            if is_punct(token):
                # Punctuation as-is
                output_tokens.append(token)
            else:
                # Apply WordPiece encoding
                output_tokens.extend(self._encode_word(token))
        
        return output_tokens

    def decode(self, encoding: torch.Tensor) -> List[str]:
        """Decode token IDs back to text."""
        if not isinstance(encoding, torch.Tensor):
            raise ValueError(f"Decode expects torch.Tensor, got {type(encoding)}")

        ids = encoding.tolist()
        tokens = [self.id_to_token.get(i, SpecialTokens.UNK.value) for i in ids]
        
        # Remove special tokens
        tokens = [
            t for t in tokens 
            if t not in [
                SpecialTokens.BOS.value, 
                SpecialTokens.EOS.value, 
                SpecialTokens.PAD.value,
                SpecialTokens.SEP.value,
                SpecialTokens.EMO.value,
                SpecialTokens.REF.value
            ]
        ]
        
        # Reconstruct text
        words = []
        current_word = ""
        
        for token in tokens:
            if token == SpecialTokens.UNK.value:
                if current_word:
                    words.append(current_word)
                    current_word = ""
                continue
            
            if token.startswith(self.continuation_prefix):
                # Continuation - append without ##
                current_word += token[len(self.continuation_prefix):]
            else:
                # New token - save previous and start new
                if current_word:
                    words.append(current_word)
                current_word = token
        
        # Don't forget the last word
        if current_word:
            words.append(current_word)
        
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
    logger.info("Available Tokenizers: %s", Tokenizer.configurations())
