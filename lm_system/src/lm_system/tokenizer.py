""" Various tokenizer classes. 
Each tokenizer should inherit from `Tokenizer` and declare a `tokenizer_name`

Usage:
>>> from lm_system.tokenizer import Tokenizer
>>> tokenizer = Tokenizer.get(<tokenizer_name>)
>>> tokenized_string = tokenizer(<string>)
"""
import lm_system.settings as cfg
from abc import ABC
import re


class Tokenizer(ABC):
    """Tokenizer Baseclass 
    To add a new tokenizer, create a new class that inherits from `Tokenizers`, 
    set the `tokenizer_name` property, and overwrite the `__call__()` class. 

    TOKENIZER_BASE_PATH defines a path to store pre-training data, if neccessary. 
    """
    @classmethod
    def get(cls, tokenizer_name):
        """ Getter. Return a new instance of the `Tokenizer` subclass
        with the matching `tokenizer_name`
        """
        for tok in cls.__subclasses__():
            if tokenizer_name == tok.tokenizer_name: 
                return tok()
        raise ValueError(f"No registered tokenizer with the name {tokenizer_name}")


class WhitespaceTokenizer(Tokenizer):
    """ Simple whitespace tokenizer, split at the " " character."""
    tokenizer_name = "whitespace_tokenizer"
    re_whitespace = re.compile(r"\s+")

    def __init__(self):
        super().__init__()

    def __call__(self, text: str):
        split = re.split(self.re_whitespace, text)
        return split


if __name__ == "__main__":
    print('Available Tokenizers: ')
    print(Tokenizer.__subclasses__())
