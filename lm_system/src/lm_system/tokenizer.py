""" Various tokenizer classes. 
Each tokenizer should inherit from `Tokenizer` and declare a `tokenizer_name`

Get a tokenizer object to instantizate from TOKENIZERS given the name string. 
"""
import lm_system.settings as cfg
from abc import ABC
import re

class Tokenizer(ABC):
    """Tokenizer Baseclass 
    To add a new tokenizer, create a new class that inherits from `Tokenizers`, 
    set the `tokenizer_name` property, and overwrite the `__call__()` class. 

    TOKENIZER_BASE_PATH defines a path to store pre-training data, if neccessary. 

    Usage:
    >>> from lm_system.tokenizer import Tokenizer
        tokenizer = Tokenizer.get(<tokenizer_name>)
        tokenized_string = tokenizer(<string>)
    """
    def __init__(self):
        pass

    def __call__(self, text: str):
        return text 

    @classmethod
    def get(cls, tokenizer_name):
        for tok in cls.__subclasses__():
            if tokenizer_name == tok.tokenizer_name: 
                return tok()
        raise ValueError(f"No registered tokenizer with the name {tokenizer_name}")



class WhitespaceTokenizer(Tokenizer):
    """ Simple whitespace tokenizer, split at the " " character.

    :param Tokenizer: _description_
    :return: _description_
    """
    tokenizer_name = "whitespace_tokenizer"
    re_whitespace = re.compile(r"\s+")

    def __call__(self, text: str):
        split = re.split(self.re_whitespace, text)
        return split


def get_tokenizer(tokenizer_name: str):
    for tok in Tokenizer.__subclasses__():
        if tokenizer_name == tok.tokenizer_name: 
            return tok()


if __name__ == "__main__":
    print('Available Tokenizers: ')
    print(Tokenizer.__subclasses__())