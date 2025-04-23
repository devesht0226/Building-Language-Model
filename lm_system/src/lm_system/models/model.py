"""Various model classes for language modeling.
Each model should inherit from `Model` and declare a `model_name`

Usage:
>>> from lm_system.models.model import Model
>>> model = Model.get(<model_name>)
>>> logits = model(<input_ids>)
"""
import lm_system.settings as cfg
import torch
import numpy as np
import pickle
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Any
from abc import ABC, abstractmethod
from ..tokenizer import Tokenizer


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
    def train_model(self, dataset: str, **kwargs):
        """Train the model on the provided dataset.
        
        Args:
            dataset: The identifier of the dataset
            **kwargs: Additional training parameters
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
        
        # Convert input_ids to tokens
        input_np = input_ids.cpu().numpy()
        
        # For each item in the batch
        for b in range(batch_size):
            for i in range(seq_length):
                current_token = self.decode_token(input_np[b, i])
                
                # Calculate probabilities for all possible next tokens
                for next_token in self.vocab:
                    next_id = self.get_token_id(next_token)
                    prob = self.get_probability(current_token, next_token)
                    logits[b, i, next_id] = np.log(prob + 1e-10)  # Add small epsilon to avoid log(0)
        
        return logits
    
    def train_model(self, dataset_name: str, **kwargs):
        """Train the model on the provided dataset."""
        # Get dataset and tokenizer
        from lm_system.dataset import Dataset
        from lm_system.tokenizer import Tokenizer
        
        dataset = Dataset.get(dataset_name)
        tokenizer = Tokenizer.get(kwargs.get('tokenizer', 'whitespace'))
        
        # Process each document
        for document in dataset:
            # Tokenize
            tokens = tokenizer(document)['input_ids'].flatten().tolist()
            # Convert to words
            words = [tokenizer.decode_token(id) for id in tokens]
            # Add to vocabulary
            self.vocab.update(words)
            
            # Add sentence markers
            words = ['<s>'] + words + ['</s>']
            
            # Count bigrams
            for i in range(len(words)-1):
                current_word = words[i]
                next_word = words[i+1]
                
                self.bigram_counts[current_word][next_word] += 1
                self.unigram_counts[current_word] += 1
        
        print(f"Training completed. Vocabulary size: {len(self.vocab)}")
        self.save_model()
    
    def get_probability(self, word1, word2):
        """Calculate bigram probability with Laplace smoothing."""
        numerator = self.bigram_counts[word1][word2] + 1
        denominator = self.unigram_counts[word1] + len(self.vocab)
        return numerator / denominator
    
    def decode_token(self, token_id):
        """Convert token ID to token string."""
        # Create list of vocab if not already sorted
        if not hasattr(self, '_vocab_list'):
            self._vocab_list = sorted(list(self.vocab))
        return self._vocab_list[token_id] if 0 <= token_id < len(self._vocab_list) else '<unk>'
    
    def get_token_id(self, token):
        """Convert token string to token ID."""
        if not hasattr(self, '_vocab_list'):
            self._vocab_list = sorted(list(self.vocab))
        try:
            return self._vocab_list.index(token)
        except ValueError:
            return self._vocab_list.index('<unk>') if '<unk>' in self._vocab_list else 0
    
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
    
    @cli.command()
    @click.option('--length', default=20, help='Maximum length of generated text')
    def generate(length):
        """Generate text using the trained model."""
        model = BigramModel()
        model.load_model()
        text = model.generate(length)
        print(f"Generated text: {text}")
    
    cli()