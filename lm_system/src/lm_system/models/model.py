"""Various model classes for language modeling.
Each model should inherit from `Model` and declare a `model_name`

Usage:
>>> from lm_system.models.model import Model
>>> model = Model.get(<model_name>)
>>> logits = model(<input_ids>)
"""

import os
import pickle
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch
import lm_system.settings as cfg
from lm_system.dataset import Dataset
from lm_system.tokenizer import Tokenizer


class Model(ABC):
    """Model Base class
    To add a new model, create a new class that inherits from `Model`,
    set the `model_name` property, and implement the required methods.
    """
    
    @classmethod
    def get(cls, model_name: str):
        """Getter. Return a new instance of the `Model` subclass
        with the matching `model_name`
        """
        for model_cls in cls.__subclasses__():
            if model_name == model_cls.model_name:
                return model_cls()
        raise ValueError(f"No registered model with the name {model_name}")
    
    @classmethod
    def get_class(cls, model_name: str):
        """Getter. Return the `Model` subclass with the matching `model_name`
        """
        for model_cls in cls.__subclasses__():
            if model_name == model_cls.model_name:
                return model_cls
        raise ValueError(f"No registered model with the name {model_name}")
    
    @classmethod
    def available(cls):
        """Return a list of all available model names
        """
        return [model.model_name 
                for model in cls.__subclasses__()
                if model.is_available()]
    
    @abstractmethod
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        
        Args:
            input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
            
        Returns:
            logits: Tensor of shape (batch_size, sequence_length, vocab_size) containing token logits
        """
        pass
    
    @abstractmethod
    def train_model(self, dataset: str, tokenizer: Tokenizer):
        """Train the model on the provided dataset.

        Args:
            dataset: The identifier of the dataset
            tokenizer: An instance of the Tokenizer class to use for tokenization.
        """
        pass
    
    @abstractmethod
    def save_model(self, path: Optional[str] = None):
        """Save the model to the specified path or default location.
        
        Args:
            path: Path where to save the model, defaults to cfg.MODEL_PATH/{model_name}
        """
        pass
    
    @abstractmethod
    def load_model(self, path: Optional[str] = None):
        """Load the model from the specified path or default location.
        
        Args:
            path: Path from where to load the model, defaults to cfg.MODEL_PATH/{model_name}
        """
        pass
    
    @classmethod
    def is_available(cls) -> bool:
        """Check if the model is available (trained weights exist)
        
        Returns:
            bool: True if the model is available, False otherwise
        """
        model_path = os.path.join(cfg.MODEL_PATH, cls.model_name)
        model_file = os.path.join(model_path, 'bigram_model.pkl')
        return os.path.exists(model_file)


class BigramModel(Model):
    """A simple bigram language model that predicts the next word based on the current word."""
    
    model_name = "bigram"
    
    def __init__(self):
        """Initialize the bigram model."""
        self.bigram_counts = defaultdict(lambda: defaultdict(int))
        self.unigram_counts = defaultdict(int)
        self.vocab = set()
        
        # Try to load pretrained model
        try:
            self.load_model()
        except Exception as e:
            print(f"No pretrained model loaded: {str(e)}")
    
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model."""
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        # Create output tensor for logits
        logits = torch.zeros(batch_size, seq_length, len(self.vocab), device=device)

        # For each item in the batch
        for b in range(batch_size):
            for i in range(seq_length):
                current_token_id = input_ids[b, i].item()

                # Calculate probabilities for all possible next tokens
                for next_token_id in range(len(self.vocab)):
                    prob = self.get_probability(current_token_id, next_token_id)
                    logits[b, i, next_token_id] = np.log(prob + 1e-10)  # Add small epsilon to avoid log(0)

        return logits
    
    def train_model(self, dataset_name: str, tokenizer: Tokenizer):
        """Train the model on the provided dataset.

        Args:
            dataset_name: The identifier of the dataset.
            tokenizer: An instance of the Tokenizer class to use for tokenization.
        """
        dataset = Dataset.get(dataset_name)

        # Process each document
        for document in dataset:
            tokens = tokenizer.tokenize_with_markers(document)
            # Count bigrams
            for i in range(len(tokens) - 1):
                current_token_id = tokens[i]
                next_token_id = tokens[i + 1]
                self.bigram_counts[current_token_id][next_token_id] += 1
                self.unigram_counts[current_token_id] += 1

        print(f"Training completed. Vocabulary size: {len(self.vocab)}")
        self.save_model()
    
    def get_probability(self, token_id1, token_id2):
        """Calculate bigram probability with Laplace smoothing."""
        numerator = self.bigram_counts[token_id1][token_id2] + 1
        denominator = self.unigram_counts[token_id1] + len(self.vocab)
        return numerator / denominator
    
    def save_model(self, path: Optional[str] = None):
        """Save the model to disk."""
        if path is None:
            path = os.path.join(cfg.MODEL_PATH, self.model_name)

        Path(path).mkdir(parents=True, exist_ok=True)

        model_data = {
            'bigram_counts': dict(self.bigram_counts),
            'unigram_counts': dict(self.unigram_counts),
            'vocab': self.vocab
        }

        with open(os.path.join(path, 'bigram_model.pkl'), 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {path}")
    
    def load_model(self, path: Optional[str] = None):
        """Load the model from disk."""
        if path is None:
            path = os.path.join(cfg.MODEL_PATH, self.model_name)

        model_file = os.path.join(path, 'bigram_model.pkl')

        if not os.path.exists(model_file):
            raise FileNotFoundError(f"No model found at {model_file}")

        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)

        self.bigram_counts = defaultdict(lambda: defaultdict(int))
        self.bigram_counts.update(model_data['bigram_counts'])

        self.unigram_counts = defaultdict(int)
        self.unigram_counts.update(model_data['unigram_counts'])

        self.vocab = model_data['vocab']

        print(f"Model loaded from {path}")


if __name__ == "__main__":
    import click
    
    @click.group()
    def cli():
        pass
    
    @cli.command()
    @click.option('--dataset', default='dev', help='Dataset to use for training')
    @click.option('--tokenizer', default='whitespace', help='Tokenizer to use')
    def train(dataset, tokenizer):
        """Train the bigram model."""
        model = BigramModel()
        model.train_model(dataset_name=dataset, tokenizer=tokenizer)
    
    cli()