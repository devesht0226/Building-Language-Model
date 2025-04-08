""" Various tokenizer classes. 
Each tokenizer should inherit from `Tokenizer` and declare a `tokenizer_name`

Get a tokenizer object to instantizate from TOKENIZERS given the name string. 
"""
from .settings import TOKENIZER_BASE_PATH
import re

class Tokenizer:
    def __init__():
        pass

    def __call__(self, text: str):
        self.tokenize(text)

    def tokenize(self, text: str): 
        return text 

TOKENIZERS = {
    tok.tokenizer_name: tok
    for tok in Tokenizer.__subclasses__()
}

class WhitespaceTokenizer(Tokenizer):
    """ Simple whitespace tokenizer, split at the " " character.

    :param Tokenizer: _description_
    :return: _description_
    """
    tokenizer_name = "whitespace_tokenizer"
    re_whitespace = re.compile(r"\s")

    def tokenize(self, text):
        return re.split(self.re_whitespace, text)