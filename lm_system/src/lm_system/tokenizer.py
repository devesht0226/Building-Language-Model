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
import os
import json


class BatchEncoding(UserDict):
    """ Adapted from Huggingface to be compatible with their interface.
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
    def get(cls, tokenizer_name) -> 'Tokenizer':
        """ Getter. Return a new instance of the `Tokenizer` subclass
        with the matching `tokenizer_name`
        """
        for tok in cls.__subclasses__():
            if tokenizer_name == tok.tokenizer_name: 
                return tok()
        raise ValueError(f"No registered tokenizer with the name {tokenizer_name}")
    

    @classmethod
    def get_class(cls, tokenizer_name) -> type:
        """ Getter. Return the `Tokenizer` subclass with the matching `tokenizer_name`
        """
        for tok in cls.__subclasses__():
            if tokenizer_name == tok.tokenizer_name: 
                return tok
        raise ValueError(f"No registered tokenizer with the name {tokenizer_name}")


    @classmethod
    def available(cls) -> List[str]:
        """ Returns a list of available tokenizer names that can be instantiated.
        If the tokenizer requires resources (vocabulary), checks if those resources exist.
        """
        return [tokenizer.tokenizer_name 
                for tokenizer in cls.__subclasses__()
                if tokenizer.is_available()]

    def token_to_id(self, token: str) -> int:
        """Convert a token string to its ID."""
        return self.token_to_id.get(token, self.token_to_id["[UNK]"])

    def id_to_token(self, token_id: int) -> str:
        """Convert a token ID to its string representation."""
        return self.id_to_token.get(token_id, "[UNK]")


class WhitespaceTokenizer(Tokenizer):
    """ Simple whitespace tokenizer, split at the " " character."""
    tokenizer_name = "whitespace"
    re_whitespace = re.compile(r"\s+")

    def __init__(self):
        super().__init__()
        # Load vocabulary if it exists
        vocab_path = os.path.join(cfg.TOKENIZER_PATH, self.tokenizer_name, 'vocab.json')
        if os.path.exists(vocab_path):
            with open(vocab_path, 'r') as f:
                self.token_to_id = json.load(f)
            self.id_to_token = {int(id): token for token, id in self.token_to_id.items()}
            self.vocab_size = len(self.token_to_id)
        else:
            # Default minimal vocabulary with special tokens
            self.token_to_id = {"[UNK]": 0, "[PAD]": 1, "[START]": 2, "[END]": 3}
            self.id_to_token = {0: "[UNK]", 1: "[PAD]", 2: "[START]", 3: "[END]"}
            self.vocab_size = len(self.token_to_id)

    def __call__(self, text: str) -> BatchEncoding:
        """Tokenize text and return token IDs in a BatchEncoding
        
        Args:
            text: Input text to tokenize
            
        Returns:
            BatchEncoding with input_ids and attention_mask
        """
        tokens = self._tokenize(text)
        
        # Convert tokens to IDs, using UNK for unknown tokens
        input_ids = [self.token_to_id.get(token, self.token_to_id["[UNK]"]) for token in tokens]
        
        # Convert to tensor with batch dimension
        input_ids_tensor = torch.tensor([input_ids])
        attention_mask = torch.ones_like(input_ids_tensor)
        
        return BatchEncoding({
            "input_ids": input_ids_tensor,
            "attention_mask": attention_mask
        })
        
    
    def _tokenize(self, text: str) -> List[str]:
        """ Split the string by whitespace and return a List """
        split = re.split(self.re_whitespace, text)
        # Filter out empty strings which can occur when there are multiple spaces
        return [s for s in split if s]
    
    @classmethod
    def train(cls, dataset: str, max_size: int = 50000):
        """ Build the vocabulary and store it in `cfg.TOKENIZER_PATH`

        Args:
            dataset: id of a `dataset.Dataset`
            max_size: prune the vocabulary to this value, defaults to 50000
        """
        from lm_system.dataset import Dataset
        
        # Initialize the vocabulary with special tokens
        special_tokens = ["[UNK]", "[PAD]", "[START]", "[END]"]
        vocabulary = set(special_tokens)
        token_counts = {}
        
        # Get the dataset
        try:
            data = Dataset.get(dataset)
        except ValueError:
            raise ValueError(f"Dataset '{dataset}' not found")
        
        print(f"Building vocabulary from dataset '{dataset}'")
        
        # Count token occurrences in the dataset
        tokenizer = cls()
        for i, document in enumerate(data):
            tokens = tokenizer._tokenize(document)
            for token in tokens:
                token_counts[token] = token_counts.get(token, 0) + 1
            
            if i % 1000 == 0 and i > 0:
                print(f"Processed {i} documents, found {len(token_counts)} unique tokens")
        
        print(f"Finished processing dataset. Found {len(token_counts)} unique tokens")
        
        # Sort tokens by frequency
        sorted_tokens = sorted(token_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Prune to max_size, keeping the most frequent tokens
        available_slots = max_size - len(vocabulary)
        if len(sorted_tokens) > available_slots:
            print(f"Pruning vocabulary from {len(sorted_tokens)} to {available_slots} tokens")
            sorted_tokens = sorted_tokens[:available_slots]
        
        # Add tokens to vocabulary
        vocabulary.update([token for token, _ in sorted_tokens])
        
        # Create token-to-id mapping, ensuring special tokens come first
        token_to_id = {token: idx for idx, token in enumerate(special_tokens)}
        next_idx = len(special_tokens)
        
        # Add the rest of the vocabulary, sorted alphabetically for determinism
        for token in sorted(vocabulary - set(special_tokens)):
            token_to_id[token] = next_idx
            next_idx += 1
        
        # Save vocabulary
        tokenizer_dir = os.path.join(cfg.TOKENIZER_PATH, cls.tokenizer_name)
        os.makedirs(tokenizer_dir, exist_ok=True)
        
        vocab_path = os.path.join(tokenizer_dir, 'vocab.json')
        with open(vocab_path, 'w') as f:
            json.dump(token_to_id, f, indent=2)
        
        # Save metadata
        metadata = {
            "vocab_size": len(token_to_id),
            "dataset": dataset,
            "special_tokens": special_tokens
        }
        
        metadata_path = os.path.join(tokenizer_dir, 'metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Tokenizer trained with vocabulary size: {len(token_to_id)}")
        print(f"Vocabulary saved to: {vocab_path}")
        
        return token_to_id

    
    def decode(self, encoding: BatchEncoding) -> List[str]:
        """Takes a `BatchEncoding`, decodes the token_ids, and returns a list of strings.
        
        Args:
            encoding: BatchEncoding containing input_ids to decode
            
        Returns:
            List of decoded tokens
        """
        input_ids = encoding["input_ids"][0].tolist()  # Take first batch element
        tokens = [self.id_to_token.get(id, "[UNK]") for id in input_ids]
        return tokens
    
    def decode_token(self, token_id: int) -> str:
        """Convert a single token ID to its string representation
        
        Args:
            token_id: The ID of the token to decode
            
        Returns:
            The string representation of the token
        """
        return self.id_to_token.get(token_id, "[UNK]")

    @classmethod
    def is_available(cls) -> bool:
        """Check if the vocabulary file exists"""
        vocab_path = os.path.join(cfg.TOKENIZER_PATH, cls.tokenizer_name, 'vocab.json')
        return os.path.exists(vocab_path) or True  # Always return True for the basic whitespace tokenizer


@click.group()
def cli():
    pass

@cli.command()
@click.option('--dataset', type=str, default='dev', help='The identifier of the dataset. Check `dataset.Dataset.available() to see which are available.')
@click.option('--max-size', type=int, default=50000, help='The maximum size of the vocabulary')
@click.argument('name')
def train(dataset:str, max_size: int, name: str):
    """ Train the tokenizer identified by `name`, 
    using the given dataset and the provided parameters 
    """
    tokenizer_cls = Tokenizer.get_class(name)
    tokenizer_cls.train(dataset, max_size)


if __name__ == "__main__":
    print('Available Tokenizers: ')
    print(Tokenizer.available())
    cli()
