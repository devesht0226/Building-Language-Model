""" Various tokenizer classes. 
Each tokenizer should inherit from `Tokenizer` and declare a `tokenizer_name`

The interface should be similar to huggingface.

Usage:
Check which pretrained tokenizers are available:
>>> trained_tok_names: List = Tokenizer.available() 

When loading a pretrained tokenizer:
>>> from lm_system.tokenizer import Tokenizer
>>> tokenizer = Tokenizer.from_pretrained(<trained_tok_name>)
>>> tokenized_string = tokenizer(<string>)

To train:
>>> WhitespaceTokenizer.train("dev", 50000)
# train, save vocabulary to config_dir, and save configuration to config_dir

"""
import lm_system.settings as cfg
from lm_system.settings import SettingX
from pathlib import Path
import torch
from lm_system.dataset import Dataset
from collections import UserDict
from typing import List, Optional, Dict, Any
from lm_system.settings import TOKENIZER_PATH
from abc import ABC
from enum import Enum
import click
import re
import os
import yaml
import json

# Use centralized logging from settings
from lm_system.settings import get_logger
logger = get_logger(__name__)


UNK_TOKEN = "[UNK]"
BOS_TOKEN = "[START]"
EOS_TOKEN = "[END]"
SEP_TOKEN = "[SEP]"
PAD_TOKEN = "[PAD]"


class BatchEncoding(UserDict):
    """ Adapted from Huggingfacer to be compatible with their interface.
    This simply packages the tokenized texts in a dict.
    See: 
        https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/tokenization_utils_base.py#L193
    """

    def __init__(self, 
                 data: Optional[Dict[str, Any]]):
        if not ('input_ids' in data and 
                'attention_mask' in data and
                isinstance(data['input_ids'], torch.Tensor) and
                isinstance(data['attention_mask'], torch.Tensor)):
            raise ValueError('Malformed encoding. BatchEncoding data should contain' \
            '`input_ids` and `attention_mask` as torch.Tensor')
   
        super().__init__(data)


class Tokenizer(ABC):
    """Tokenizer Baseclass 
    To add a new tokenizer, create a new class that inherits from `Tokenizers`, 
    set the `tokenizer_name` property, and overwrite the `__call__()` class. 

    TOKENIZER_BASE_PATH defines a path to store pre-training data, if neccessary. 
    """
    @classmethod
    def from_pretrained(cls, trained_tokenizer_name) -> 'Tokenizer':
        """ Load the tokenizer with the provided name. 
        """
        try:
            config_file = TOKENIZER_PATH / "config" / f"{trained_tokenizer_name}.yaml"
            config = yaml.load(open(config_file), yaml.Loader)
        except FileNotFoundError as e:
            logger.error(f"Config file for {trained_tokenizer_name} not found", e)
            raise ValueError(f"No registered tokenizer with the name {trained_tokenizer_name}")
        
        for tok in cls.__subclasses__():
            if config["tokenizer_name"] == tok.tokenizer_name: 
                return tok(**config)

    @classmethod
    def get(cls, tokenizer_name) -> type:
        """ Getter. Return the `Tokenizer` subclass with the matching `tokenizer_name`
        """
        for tok in cls.__subclasses__():
            if tokenizer_name == tok.tokenizer_name: 
                return tok
        raise ValueError(f"No registered tokenizer with the name {tokenizer_name}")

    @classmethod
    def get_configuration(cls, trained_tokenizer_name) -> type:
        """ Return the configuration of the specific tokenizer
        """
        config_file = (TOKENIZER_PATH / "config" / f"{trained_tokenizer_name}.yaml")
        if not config_file.exists():
            raise ValueError(f"No configuration found for tokenizer {trained_tokenizer_name}")
        return yaml.load(open(config_file), yaml.Loader)

    @classmethod
    def available(cls) -> List[dict]:
        """ Return all registered `Tokenizer` subclasses.
        :return: List of Tokenizer subclasses as dict {name, description}
        """
        return [{"name": tok.tokenizer_name, "description": tok.__doc__} for tok in cls.__subclasses__()]

    @classmethod
    def configurations(cls) -> List[dict]:
        """ Look in the cache `cfg.TOKENIZER_PATH / config` which tokenizer configurations are prepared, and return the configuration/id of these. 
        :return: List of dicts with tokenizer configurations.
        """
        if not TOKENIZER_PATH.exists():
            return []
        # each subfolder name is a trained_tok_name, e.g. "whitespace-dev-50000"
        # Filter for directories that follow the pattern <tokenizer_name>-<dataset>-<size>
        # and contain a vocabulary.json file
        configurations = [
            yaml.load(open(settings_file), yaml.Loader)
            for settings_file in (TOKENIZER_PATH / "config").glob("*.yaml")
        ]

        # normalize the "name" parameter across all `configurations()` methods
        for _config in configurations:
            _config["name"] = _config["trained_tok_name"]
        
        return configurations


class WhitespaceTokenizer(Tokenizer):
    """ Simple whitespace tokenizer, split at the " " character."""
    tokenizer_name = "whitespace"
    re_whitespace = re.compile(r"\s+")

    def __init__(self, 
                 trained_tok_name: str,
                 **kwargs):
        logger.info(f"Loading tokenizer {trained_tok_name} with {kwargs}")
        self.trained_tok_name = trained_tok_name

        # If no trained_tok_name is provided, use a default configuration
        # Should never happen
        # if not trained_tok_name:
        #     self.vocab = [UNK_TOKEN]
        #     self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
        #     self.id_to_token = {idx: tok for idx, tok in enumerate(self.vocab)}
        #     self.re_whitespace = WhitespaceTokenizer.re_whitespace
        #     return

        # Paths for vocabulary and configuration
        self.vocab_filename = cfg.TOKENIZER_PATH / self.trained_tok_name / f"vocabulary.json"
        cfg_file = SettingX.config_path(self.trained_tok_name)

        self.vocab = json.loads(open(self.vocab_filename, 'r', encoding='utf-8').read())
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.id_to_token = {idx: tok for idx, tok in enumerate(self.vocab)}
        # else:  # TODO should never happen. Let the error happen instead
        #     logger.warning(f"Vocabulary file not found for {self.trained_tok_name}, using default")
        #     self.vocab = [UNK_TOKEN]
        #     self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
        #     self.id_to_token = {idx: tok for idx, tok in enumerate(self.vocab)}

        self.unk_token_id = self.token_to_id.get(UNK_TOKEN, None)
        self.bos_token_id = self.token_to_id.get(BOS_TOKEN, None)
        self.eos_token_id = self.token_to_id.get(EOS_TOKEN, None)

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
                logger.warning(f"Error loading config for {self.trained_tok_name}: {str(e)}")

    def __call__(self, text: str, add_special_tokens: bool = False) -> BatchEncoding:
        """
        Tokenize text and return BatchEncoding with input_ids and attention_mask.
        If add_special_tokens is True, adds [START] and [END] markers (defaults to False for training-inference consistency).
        """
        text_path = Path(text)
        if text_path.is_file():
            text = text_path.read_text(encoding="utf-8")

        tokens = self._tokenize(text)
        if add_special_tokens:
            for special_token in ["[START]", "[END]"]:
                if special_token not in self.token_to_id:
                    # Only add special tokens if they don't exist
                    # This is acceptable since special tokens are part of the standard interface
                    self.vocab.append(special_token)
                    idx = len(self.token_to_id)
                    self.token_to_id[special_token] = idx
                    self.id_to_token[idx] = special_token
            tokens = ["[START]"] + tokens + ["[END]"]

        # FIXED: Use [UNK] for unknown tokens instead of dynamic expansion
        # This maintains vocabulary stability which is critical for ML models
        ids = []
        for tok in tokens:
            if tok in self.token_to_id:
                ids.append(self.token_to_id[tok])
            else:
                # Use [UNK] token for any unknown tokens
                ids.append(self.token_to_id["[UNK]"])

        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return BatchEncoding({"input_ids": input_ids,
                              "attention_mask": attention_mask})
        
    def _tokenize(self, text: str) -> List[str]:
        """ Split the string by whitespace and return a List """
        parts = re.split(self.re_whitespace, text)
        return [tok for tok in parts if tok]
    
    @classmethod
    def train(cls, dataset: str, max_size: int = 50000, min_freq: int = 1, **kwargs) -> None:
        """ 
        # TODO implement min_freq
        Build the vocabulary and store it in `cfg.TOKENIZER_PATH`

        :param dataset: id of a `dataset.Dataset`
        :param max_size: prune the vocabulary to this value, defaults to 50000
        """
        ds = Dataset.get(dataset)
        
        # define variables for the tokenizer we train
        trained_tok_name = f"{cls.tokenizer_name}-{dataset}-{max_size}"

        # Count the tokens in the dataset
        freq: Dict[str, int] = {}

        for text in ds:
            for tok in cls._tokenize(cls, text):
                freq[tok] = freq.get(tok, 0) + 1

        sorted_tokens = sorted(freq.items(), key=lambda x: x[1], reverse=True) # Sort tokens by frequency
        # Prune the vocabulary to the max size
        top_tokens = [tok for tok, _ in sorted_tokens[:max_size - 1]]
        vocabulary = ["[UNK]"] + top_tokens # Start with [UNK] token
        (TOKENIZER_PATH / trained_tok_name).mkdir(parents=True, exist_ok=True)
        (TOKENIZER_PATH / "config").mkdir(parents=True, exist_ok=True)
        
        # Save vocabulary
        vocab_file = (TOKENIZER_PATH / trained_tok_name) / "vocabulary.json"
        
        vocab_file.write_text(json.dumps(vocabulary, ensure_ascii=False), encoding="utf-8")

        logger.info(f"Tokenizer '{cls.tokenizer_name}' trained with vocab size {len(vocabulary)}")

        # YAML under the same run name
        cfg_file = SettingX.config_path(trained_tok_name)

        cfg_file.write_text(
            yaml.safe_dump({"trained_tok_name": trained_tok_name,
                            "tokenizer_name": cls.tokenizer_name,
                            "dataset_name": dataset,
                            "max_size": max_size}, 
                           default_flow_style=False, 
                           sort_keys=False), 
                           encoding="utf-8")

        logger.info(f"Whitespace config for dataset '{dataset}' saved to {cfg_file}")
    
    def decode(self, encoding: torch.Tensor) -> str:
        """Takes a BatchEncoding or a list of token IDs and returns a string."""
        # If input is a list of ints, decode directly
        if not isinstance(encoding, torch.Tensor):
            raise ValueError(f"Decode expects torch.Tensor, got {type(encoding)}")
        
        tokens = [self.id_to_token.get(i, '[UNK]') 
                  for i in encoding.tolist()]
        # Filter out special tokens if they exist
        filtered_tokens = [tok for tok in tokens if tok not in ['[START]', '[END]']]
        return " ".join(filtered_tokens)

    @classmethod
    def is_available(cls) -> bool:
        """ Check if the static/prepared resources to load this dataset are available 
        
        # TODO if the vocabulary in `cfg.TOKENIZER_PATH` does not exist, return False
        # TODO This check should not check the class, but return a list of all available configurations
        """        
        if not TOKENIZER_PATH.exists():
            return False
        prefix = f"{cls.tokenizer_name}-"
        return any(
            d.is_dir() and d.name.startswith(prefix)
            for d in TOKENIZER_PATH.iterdir()
        )

    def tokenize(self, text: str) -> list:
        """Public method to tokenize text, matching pipeline/model expectations."""
        return self._tokenize(text)


class RuleBasedTokenizer(Tokenizer):
    """A rule-based tokenizer. 
    It uses a selection of regular expressions to tokenize text:

    # TODO
    """
    tokenizer_name = "rulebased"

    def __init__(self, 
                 trained_tok_name: str = None,
                 **kwargs):
        super().__init__()
        self.trained_tok_name = trained_tok_name

        # If no pretrained name given, start with only [UNK]
        if not trained_tok_name:
            self.vocab = [UNK_TOKEN.value]
        else:
            vocab_file = Path(TOKENIZER_PATH) / trained_tok_name / "vocabulary.json"
            if vocab_file.exists():
                with open(vocab_file, 'r', encoding='utf-8') as f:
                    self.vocab = json.load(f)
            else:
                raise FileNotFoundError(f"Vocabulary file not found for '{trained_tok_name}'. The RuleBasedTokenizer requires a vocabulary file when initialized with a trained_tok_name.")

        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}
        self.id_to_token = {i: tok for i, tok in enumerate(self.vocab)}
        self.unk_token_id = self.token_to_id.get(UNK_TOKEN, None)
        self.bos_token_id = self.token_to_id.get(BOS_TOKEN, None)
        self.eos_token_id = self.token_to_id.get(EOS_TOKEN, None)

    def _tokenize(self, text: str) -> List[str]:
        """
        A simple regex-based approximation of PTB tokenization:
        splits words and punctuation into separate tokens.
        """

        # 0) normalize curly apostrophes
        text = text.replace("’", "'").replace("‘", "'")
        text = text.replace("“", '"').replace("”", '"')

        # 1) Starting quotes
        STARTING_QUOTES = [
            (re.compile(r'^"'), r' `` '),
            (re.compile(r"(``)"), r" \1 "),
            (re.compile(r"([ \(\[{<])(\"|'{2})"), r"\1 `` "),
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
                re.compile(r'([^\.])(\.)([\]\)}>"\']*)\s*$'),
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
        PARENS_BRACKETS = (re.compile(r"[\]\[\(\)\{\}\<\>]"), r" \g<0> ")
        text = PARENS_BRACKETS[0].sub(PARENS_BRACKETS[1], text)

        # 5) Convert parentheses to PTB symbols
        CONVERT_PARENTHESES = [
            (re.compile(r"\("), "-LRB-"),
            (re.compile(r"\)"), "-RRB-"),
            (re.compile(r"\["), "-LSB-"),
            (re.compile(r"\]"), "-RSB-"),
            (re.compile(r"\{"), "-LCB-"),
            (re.compile(r"\}"), "-RCB-"),
        ]
        for patt, repl in CONVERT_PARENTHESES:
            text = patt.sub(f" {repl} ", text)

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
        text = re.sub(r'\b[\w\.-]+@[\w\.-]+\.\w+\b', '', text)

        # 8) Strip out anything that looks like a phone number (7+ digits, with optional “+” and separators)
        #    This matches E.164 style (+44 20 1234 5678), US style (123-456-7890), 
        #    or any other grouping like (123)456 7890, 123.456.7890, etc.
        # stackoverflow.com/questions/49887511
        text = re.sub(
            r'\+?(?:[ \-\.\(\)]*\d){7,}(?:[ \-\.\(\)]*\d)*', 
            '', 
            text
        )

        # 9) Strip out any emoticon or kaomoji (2–3 char Western‐style emoticons like :) :D :-/ :'(
        #    plus a broad set of multi‐char “pixel‐art” faces from ygorg/Emoticon_Regex)
        # optional “hat” decorations above the face (e.g. *<, 3>, (), etc.)
        # common eye shapes (ASCII, letters, symbol variants) or the special '(:)'
        # optional “nose” characters: hyphen, apostrophe, o, caret, tilde
        # mouth shapes: parentheses, brackets, letters, and various symbols
        # “pixel‐art” kaomoji: multi‐character sequences like <3, (づ｡◕‿‿◕｡)づ, []==[], etc.
        # https://github.com/ygorg/Emoticon_Regex/blob/master/README.md
        _hat = r"(?:\*?[03<>]|\(\)|3>)"
        _eyes = r"(?:[¦\|:;=38BEXxz@%+]|\(:\))"
        _nose = r"[-'o^~]"
        _mouth = r"[\)\(\|\]\[}{>3DdQPpOoXxSs@€*$#\/\\°~]"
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
        text = kaomoji.sub("", text)

        # 10) Strip out any “unknown” kaomoji in parentheses (ASCII or full-width)
        generic_kaomoji = re.compile(r'(?:\(|（)[^()\s]{2,15}(?:\)|）)')
        text = generic_kaomoji.sub("", text)

        # 11) Split on whitespace
        tokens = [tok for tok in text.split() if tok]
        return tokens

    def __call__(self, text: str, add_special_tokens: bool = False) -> BatchEncoding:
        # load from file if path given
        path = Path(text)
        if path.is_file():
            text = path.read_text(encoding='utf-8')

        tokens = self._tokenize(text)

        if add_special_tokens:
            for special in ["[START]", "[END]"]:
                if special not in self.token_to_id:
                    # Only add special tokens if they don't exist
                    # This is acceptable since special tokens are part of the standard interface
                    idx = len(self.token_to_id)
                    self.token_to_id[special] = idx
                    self.id_to_token[idx] = special
                    self.vocab.append(special)
            tokens = [BOS_TOKEN] + tokens + [EOS_TOKEN]

        # FIXED: Use [UNK] for unknown tokens instead of dynamic expansion
        # This maintains vocabulary stability which is critical for ML models
        ids = []
        for tok in tokens:
            if tok in self.token_to_id:
                ids.append(self.token_to_id[tok])
            else:
                # Use [UNK] token for any unknown tokens
                ids.append(self.token_to_id[UNK_TOKEN])

        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

        return BatchEncoding({"input_ids": input_ids, "attention_mask": attention_mask})

    def decode(self, encoding: torch.Tensor) -> str:
        """Takes a BatchEncoding or a list of token IDs and returns a string."""
        # Handle list of token IDs directly
        if not isinstance(encoding, torch.Tensor):
            raise ValueError(f"Decode expects torch.Tensor, got {type(encoding)}")
        
        tokens = [self.id_to_token.get(i, 'UNK_TOKEN') 
                  for i in encoding.tolist()]
        # Filter out special tokens if they exist
        filtered_tokens = [tok for tok in tokens if tok not in ['[START]', '[END]']]
        return " ".join(filtered_tokens)

    @classmethod
    def is_available(cls) -> bool:
        if not TOKENIZER_PATH.exists():
            return False
        prefix = f"{cls.tokenizer_name}-"
        return any(
            d.is_dir() and d.name.startswith(prefix)
            for d in TOKENIZER_PATH.iterdir()
        )    
    
    @classmethod
    def train(cls, dataset: str, max_size: int = 50000, **kwargs) -> None:
        """RuleBasedTokenizer has no trainable vocabulary - it uses fixed rules."""
        raise NotImplementedError("RuleBasedTokenizer has no trainable vocabulary - it uses fixed rules.")
    # Build a vocabulary from Rule-Based tokenization
    @classmethod
    def build_ptb_vocab(cls,
                       dataset: str,
                       max_size: int = 50000, **kwargs) -> None:
        """
        Build and save a rule-based vocab of up to `max_size` tokens,
        where `dataset` is an lm_system.dataset.Dataset ID.
        """
        # 1) Pull your dataset
        ds = Dataset.get(dataset)

        # 2) Count rule-based tokens
        freq: Dict[str, int] = {}
        tmp = cls()  # no trained_tok_name -> uses only rules
        for line in ds:
            for tok in tmp._tokenize(line):
                freq[tok] = freq.get(tok, 0) + 1

        # 3) Sort & prune
        sorted_tokens = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        # leave room for [UNK]
        top = [t for t,_ in sorted_tokens[: max_size-1]]
        vocab = [UNK_TOKEN] + top

        # 4) Write out into TOKENIZER_PATH/<trained_name>/
        trained_name = f"{cls.tokenizer_name}-{dataset}-{max_size}"
        SettingX.ensure_dirs()
        td = TOKENIZER_PATH / trained_name
        td.mkdir(parents=True, exist_ok=True)

        (td / "vocabulary.json").write_text(
            json.dumps(vocab, ensure_ascii=False, indent=2),
            encoding="utf-8"
        )

        # 5) Save a small YAML config alongside
        cfg_file = SettingX.config_path(trained_name)
        cfg_file.parent.mkdir(parents=True, exist_ok=True)
        cfg_data = {
            "trained_tok_name":  trained_name,
            "tokenizer_name":   cls.tokenizer_name,
            "dataset_name":     dataset,
            "max_size":         max_size
        }
        cfg_file.write_text(
            yaml.safe_dump(cfg_data, default_flow_style=False, sort_keys=False),
            encoding="utf-8"
        )
        logger.info(f"RuleBasedTokenizer vocab ({len(vocab)} tokens) saved to {td}")


class BpeTokenizer(Tokenizer):
    """Byte-Pair Encoding tokenizer (subword-level).
    Learns merges over characters + </w> and produces a subword vocabulary.
    """
    tokenizer_name = "bpe"

    def __init__(self, 
                 trained_tok_name: str = None,
                 **kwargs):
        # TODO: if vocab does not exist -> raise error (like the others do)
        super().__init__() 
        self.trained_tok_name = trained_tok_name

        # If no trained_tok_name provided, fall back to a minimal default
        if not trained_tok_name:
            self.vocab = [UNK_TOKEN]
            self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
            self.id_to_token = {idx: tok for idx, tok in enumerate(self.vocab)}
            self.bpe_merges = []
            return

        # Paths for vocab and merges
        vocab_path = SettingX.vocab_path(self.trained_tok_name)
        merges_path = vocab_path.parent / "merges.json"

        # Load vocabulary
        if vocab_path.is_file():
            with open(vocab_path, 'r', encoding="utf-8") as f:
                self.vocab = json.load(f)
        else:  # If vocab file missing, error out
            logger.warning(f"BPE vocab not found for '{trained_tok_name}'")

        # Build lookup maps
        self.token_to_id = {tok: idx for idx, tok in enumerate(self.vocab)}
        self.id_to_token = {idx: tok for idx, tok in enumerate(self.vocab)}
        self.unk_token_id = self.token_to_id.get(UNK_TOKEN, None)
        self.bos_token_id = self.token_to_id.get(BOS_TOKEN, None)
        self.eos_token_id = self.token_to_id.get(EOS_TOKEN, None)

        # Load merge rules (list of tuples, e.g. [["c", "a"], ["ca", "t"], ...])
        if merges_path.is_file():
            with open(merges_path, 'r', encoding="utf-8") as mf:
                self.bpe_merges = json.load(mf)
        else:
            logger.warning(f"BPE merges not found for '{trained_tok_name}'")
            #self.bpe_merges = []"""

    @classmethod
    def train(cls, dataset: str, max_size: int = 50000, **kwargs) -> None:
        """
        Build a BPE vocabulary & merge rules from the given Dataset.
        - `dataset`: identifier for lm_system.dataset.Dataset
        - `num_merges`: number of merge operations to perform
        """
        # TODO change method so it uses max size of vocabulary as stopping criterion instead of merge rules
        # Load raw text lines from the Dataset
        ds = Dataset.get(dataset)

        # 1) Build initial word-frequency dictionary, where each word is represented
        #    as a tuple of symbols: characters + an end-of-word marker '</w>'.
        #    E.g. "cat" -> ['c','a','t','</w>'].
        word_freq = {}
        for line in ds:
            for word in re.split(r"\s+", line.strip()):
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
                s_new = pattern.sub(best[0]+best[1], s)
                new_wf[tuple(s_new.split())] = new_wf.get(tuple(s_new.split()), 0) + freq
            word_freq = new_wf

        # 3) Build final vocabulary of subwords
        subword_set = set()
        for symbols in word_freq:
            subword_set.update(symbols)
        subword_list = sorted(list(subword_set))

        # Ensure [UNK] is first token
        if UNK_TOKEN not in subword_list:
            subword_list.insert(0, UNK_TOKEN)
        else:
            # Move existing "[UNK]" to front
            subword_list.remove(UNK_TOKEN)
            subword_list.insert(0, UNK_TOKEN)

        # 4) Save vocab & merges to disk
        trained_name = f"{cls.tokenizer_name}-{dataset}-{max_size}"
        
        try:
            # Ensure base directories exist
            SettingX.ensure_dirs()
            
            # Create tokenizer directory with parents
            tokenizer_dir = TOKENIZER_PATH / trained_name
            tokenizer_dir.mkdir(parents=True, exist_ok=True)
            
            # Define paths
            vocab_path = tokenizer_dir / "vocabulary.json"
            merges_path = tokenizer_dir / "merges.json"
            cfg_file = SettingX.config_path(trained_name)
            
            # Save vocabulary
            try:
                with open(str(vocab_path), "w", encoding="utf-8") as vf:
                    json.dump(subword_list, vf, ensure_ascii=False, indent=2)
                logger.info(f"Saved vocabulary to {vocab_path}")
            except OSError as e:
                logger.error(f"Error saving vocabulary file: {e}")
                raise
                
            # Save merges
            try:
                with open(str(merges_path), "w", encoding="utf-8") as mf:
                    json.dump(merges, mf, ensure_ascii=False, indent=2)
                logger.info(f"Saved merges to {merges_path}")
            except OSError as e:
                logger.error(f"Error saving merges file: {e}")
                raise

            # Save config
            cfg_data = {
                "trained_tok_name": trained_name,
                "tokenizer_name": cls.tokenizer_name,
                "dataset_name": dataset,
                "max_size": max_size,
            }
            
            try:
                with open(str(cfg_file), "w", encoding="utf-8") as cf:
                    yaml.safe_dump(cfg_data, cf, default_flow_style=False)
                logger.info(f"Saved config to {cfg_file}")
            except OSError as e:
                logger.error(f"Error saving config file: {e}")
                raise

            logger.info(f"BPE tokenizer trained: vocab size={len(subword_list)}, merges={len(merges)}")
            
        except Exception as e:
            logger.error(f"Failed to train BPE tokenizer: {str(e)}")
            raise
        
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
            pairs = [(symbols[i], symbols[i+1]) for i in range(len(symbols)-1)]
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
                if i < len(symbols) - 1 and (symbols[i], symbols[i+1]) == best_pair:
                    new_symbols.append(symbols[i] + symbols[i+1])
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

    def __call__(self, text: str, add_special_tokens: bool = False) -> BatchEncoding:
        """Tokenize input string into BPE subword IDs + attention mask."""
        text_path = Path(text)
        if text_path.is_file():
            text = text_path.read_text(encoding="utf-8")

        subword_tokens = self._tokenize(text)
        if add_special_tokens:
            for special in [BOS_TOKEN, EOS_TOKEN]:
                if special not in self.token_to_id:
                    # Only add special tokens if they don't exist
                    # This is acceptable since special tokens are part of the standard interface
                    idx = len(self.token_to_id)
                    self.token_to_id[special] = idx
                    self.id_to_token[idx] = special
                    self.vocab.append(special)
            subword_tokens = [BOS_TOKEN] + subword_tokens + [EOS_TOKEN]

        # FIXED: Use [UNK] for unknown tokens instead of dynamic expansion
        # This maintains vocabulary stability which is critical for ML models
        ids = []
        for sw in subword_tokens:
            if sw in self.token_to_id:
                ids.append(self.token_to_id[sw])
            else:
                # Use [UNK] token for any unknown tokens
                ids.append(self.token_to_id[UNK_TOKEN])

        # Convert tokens → IDs
        input_ids = torch.tensor([ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

        return BatchEncoding({"input_ids": input_ids, "attention_mask": attention_mask})

    def decode(self, encoding: torch.Tensor) -> str:
        """
        Reconstruct a string from BPE IDs. 
        Joins subwords, removing the end-of-word token. 
        """
        if not isinstance(encoding, torch.Tensor):
            raise ValueError(f"Decode expects torch.Tensor, got {type(encoding)}")
    
        ids = encoding.tolist()
        subwords = [self.id_to_token.get(i, UNK_TOKEN) for i in ids]
        # Remove [START]/[END] if present
        subwords = [sw for sw in subwords if sw not in (BOS_TOKEN, EOS_TOKEN)]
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
        return " ".join(words)

    @classmethod
    def is_available(cls) -> bool:
        if not TOKENIZER_PATH.exists():
            return False
        prefix = f"{cls.tokenizer_name}-"
        return any(
            d.is_dir() and d.name.startswith(prefix)
            for d in TOKENIZER_PATH.iterdir()
        )


@click.group()
def cli():
    pass


@cli.command()
@click.option('--dataset', type=str, default='dev', help='The identifier of the dataset. Check `dataset.Dataset.available() to see which are available.`')
@click.option('--max-size', type=int, default=50000, help='The maximum size of the vocabulary')
@click.option("--min-freq", type=int, default=1, help="Keep tokens seen ≥ this many times")
@click.argument('name')  # Remove the help parameter as it's not supported for arguments
def train(dataset: str, max_size: int, min_freq: int, name: str):
    """ Train the tokenizer identified by `name`, 
    using the given dataset and the provided parameters 
    Example:
      python -m lm_system.tokenizer train whitespace --dataset harry-potter --max-size 200
    >>> tokenizer.py train [-- OPTIONS] name
    """
    tokenizer_cls = Tokenizer.get(name)
    # Pass through the pattern so we can save a dataset-specific config
    print(dataset, max_size, min_freq)
    if hasattr(tokenizer_cls, 'train'):
        tokenizer_cls.train(dataset, max_size)

@cli.command(name='build-vocab')
@click.argument('name', type=str)
@click.option('--dataset', '-d', type=str, default='dev', help='The identifier of the dataset. Check `dataset.Dataset.available() to see which are available.`')
@click.option('--max-size', '-m', type=int, default=50000, help='The maximum size of the vocabulary')
def build_vocab(name: str, dataset: str, max_size: int):
    """
    Build a static vocabulary for a rule-based tokenizer.

    Example:
      python -m lm_system.tokenizer build-vocab rulebased --dataset harry-potter --max-size 200
    """
    tokenizer_cls = Tokenizer.get(name)
    if not hasattr(tokenizer_cls, 'build_ptb_vocab'):
        raise click.UsageError(f"Tokenizer '{name}' does not support build-vocab")
    tokenizer_cls.build_ptb_vocab(dataset, max_size)

# For testing decode function
# Example:
#      python -m lm_system.tokenizer decode bpe-shakespeare-20000 "The quick brown fox"
@cli.command()
@click.argument("name", type=str, metavar="TOKENIZER")
@click.argument("text", type=str, metavar="TEXT")
def decode(name: str, text: str):
    """
    Decode a piece of text using a trained tokenizer.

    Example:
      python -m lm_system.tokenizer decode bpe-harry-potter-20000 "The quick brown fox"
    """
    tok = Tokenizer.from_pretrained(trained_tok_name=name)
    enc = tok(text)
    print(tok.decode(enc))


if __name__ == "__main__":
    logger.info(f"Available Tokenizers: {Tokenizer.available()}")
    cli()
