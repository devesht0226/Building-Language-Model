""" Various tokenizer classes. 
Each tokenizer should inherit from `Tokenizer` and declare a `tokenizer_name`

The interface should be similar to huggingface.

Usage:
>>> from lm_system.tokenizer import Tokenizer
>>> tokenizer = Tokenizer.get(<tokenizer_name>)
>>> tokenized_string = tokenizer(<string>)
"""
import lm_system.settings as cfg
import torch
from collections import UserDict
from typing import List, Optional, Dict, Any
from abc import ABC
import click
import re


class BatchEncoding(UserDict):
    """ Adapted from Huggingfacer to be compatible with their interface.
    This simply packages the tokenized texts in a dict.
    See: 
        https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/tokenization_utils_base.py#L193
    """

    def __init__(self, 
                 data: Optional[Dict[str, Any]]):
        if not ('input_id' in data and 
                'attention_mask' in data and
                isinstance(data['input_id'], torch.tensor) and
                isinstance(data['attention_mask'], torch.tensor)):
            raise ValueError('Malformed encoding. BatchEncoding data should contain' \
            '`input_id` and `attention_mask` as torch.tensor')
   
        super().__init__(data)


class Tokenizer(ABC):
    """Tokenizer Baseclass 
    To add a new tokenizer, create a new class that inherits from `Tokenizers`, 
    set the `tokenizer_name` property, and overwrite the `__call__()` class. 

    TOKENIZER_BASE_PATH defines a path to store pre-training data, if neccessary. 
    """
    @classmethod
    def get(cls, tokenizer_name) -> List[str]:
        """ Getter. Return a new instance of the `Tokenizer` subclass
        with the matching `tokenizer_name`
        """
        for tok in cls.__subclasses__():
            if tokenizer_name == tok.tokenizer_name: 
                return tok()
        raise ValueError(f"No registered tokenizer with the name {tokenizer_name}")
    

    @classmethod
    def get_class(cls, tokenizer_name) -> List[str]:
        """ Getter. Return the `Tokenizer` subclass with the matching `tokenizer_name`
        """
        for tok in cls.__subclasses__():
            if tokenizer_name == tok.tokenizer_name: 
                return tok
        raise ValueError(f"No registered tokenizer with the name {tokenizer_name}")


    @classmethod
    def available(cls) -> bool:
        """ TODO Right now this only returns the available subclasses, 
        that means we can only have one version of each tokenizer (some set of parameters/training data)

        Instead, it should look in the cache `cfg.TOKENIZER_PATH` which tokenizer configurations are prepared, and return the configuration/id of these. 
        :return: _description_
        """
        return [tokenizer.tokenizer_name 
                for tokenizer in cls.__subclasses__()
                if tokenizer.is_available()]


class WhitespaceTokenizer(Tokenizer):
    """ Simple whitespace tokenizer, split at the " " character."""
    tokenizer_name = "whitespace"
    re_whitespace = re.compile(r"\s+")

    def __init__(self):
        super().__init__()
        # TODO look for the vocabulary in `cfg.TOKENIZER_PATH` and load it

    def __call__(self, text: str) -> BatchEncoding:
        """ TODO 
        This should return a list of token indices?

        :param text: _description_
        :return: _description_
        """
        split = self._tokenize(text)
        # TODO: translate text to token_ids
        input_ids = torch.tensor([[]])
        return BatchEncoding({"input_ids": input_ids,
                              "attention_mask": torch.ones_like(input_ids)})
        
    
    def _tokenize(self, text: str) -> List[str]:
        """ Split the string by whitespace and return a List """
        split = re.split(self.re_whitespace, text)
        return split
    
    @classmethod
    def train(cls, dataset: str, max_size: int = 50000):
        """ Build the vocabulary and store it in `cfg.TOKENIZER_PATH`

        :param dataset: id of a `dataset.Dataset`
        :param max_size: prune the vocabulary to this value, defaults to 50000
        """
        vocabulary = {"[UNK]"}
        # TODO iterate dataset, `_tokenize`, count token occurrences, prune, 
        # add remainder to vocabulary, sort, save vocabulary, 
        # add the created configuration to the cache. 

    
    def decode(self, encoding: BatchEncoding) -> List[str]:
        """ Takes a `BatchEncoding`, decodes the token_ids, and returns a list of strings.  
        """
        pass

    @classmethod
    def is_available(cls):
        """ Check if the static/prepared resources to load this dataset are available 
        
        # TODO if the vocabulary in `cfg.TOKENIZER_PATH` does not exist, return False
        # TODO This check should not check the class, but return a list of all availabel configurations
        """        
        return True


@click.group()
def cli():
    pass

@cli.command()
@click.option('--dataset', type=str, default='dev', help='The identifier of the dataset. Check `dataset.Dataset.available() to see which are available.')
@click.option('--max-size', type=int, default=50000, help='The maximum size of the vocabulary')
# @click.argument('name', help="tokenizer_name, the identifier of the class to train")
@click.argument('name')
def train(dataset:str, max_size: int, name: str):
    """ Train the tokenizer identified by `name`, 
    using the given dataset and the provided parameters 
    """
    tokenizer = Tokenizer.get_class(name)
    tokenizer.train(dataset, max_size)


if __name__ == "__main__":
    print('Available Tokenizers: ')
    print(Tokenizer.available())
    cli()
