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
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import lm_system.settings as cfg
from lm_system.dataset import Dataset
from lm_system.tokenizer import Tokenizer

# Constants
LAPLACE_SMOOTHING = "laplace"
STUPID_BACKOFF = "stupid_backoff"
DEFAULT_LAPLACE_ALPHA = 1.0
DEFAULT_BACKOFF_LAMBDA = 0.4
EPSILON = 1e-10  # Small value to avoid log(0)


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
        model_file = os.path.join(model_path, f'{cls.model_name}_model.pkl')
        return os.path.exists(model_file)


"""
class BigramModel(Model):
    \"\"\"A simple bigram language model that predicts the next word based on the current word.\"\"\"
    
    model_name = "bigram"
    
    def __init__(self):
        \"\"\"Initialize the bigram model.\"\"\"
        self.bigram_counts = defaultdict(lambda: defaultdict(int))
        self.unigram_counts = defaultdict(int)
        self.vocab = set()
        
        # Try to load pretrained model
        try:
            self.load_model()
        except Exception as e:
            print(f"No pretrained model loaded: {str(e)}")
    
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        \"\"\"Forward pass of the model.\"\"\"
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
        \"\"\"Train the model on the provided dataset.

        Args:
            dataset_name: The identifier of the dataset.
            tokenizer: An instance of the Tokenizer class to use for tokenization.
        \"\"\"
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
        \"\"\"Calculate bigram probability with Laplace smoothing.\"\"\"
        numerator = self.bigram_counts[token_id1][token_id2] + 1
        denominator = self.unigram_counts[token_id1] + len(self.vocab)
        return numerator / denominator
    
    def save_model(self, path: Optional[str] = None):
        \"\"\"Save the model to disk.\"\"\"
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
        \"\"\"Load the model from disk.\"\"\"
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
"""


class NgramModel(Model):
    """An n-gram language model that predicts the next word based on the previous n-1 words."""
    
    model_name = "ngram"
    
    def __init__(self, n: int, tokenizer_type: str, smoothing_method: str):
        """Initialize the n-gram model with configurable parameters.
        
        Args:
            n: The n-gram size (n=2 for bigram, n=3 for trigram, etc.)
            tokenizer_type: The type of tokenizer to use
            smoothing_method: The smoothing method to use ('laplace' or 'stupid_backoff')
        """
        # Set configuration
        self.n = n
        self.tokenizer_type = tokenizer_type
        self.smoothing_method = smoothing_method
        
        # Set fixed smoothing parameters
        if smoothing_method == LAPLACE_SMOOTHING:
            self.smoothing_params = {"alpha": DEFAULT_LAPLACE_ALPHA}
        elif smoothing_method == STUPID_BACKOFF:
            self.smoothing_params = {"lambda": DEFAULT_BACKOFF_LAMBDA}
        else:
            raise ValueError(f"Unknown smoothing method: {smoothing_method}. "
                             f"Supported methods: {LAPLACE_SMOOTHING}, {STUPID_BACKOFF}")
        
        # Initialize data structures for counts
        # We'll store counts for all n-gram orders from 1 to n
        self.ngram_counts = [defaultdict(int) for _ in range(n)]
        
        # For easier access, store unigram counts separately
        self.unigram_counts = self.ngram_counts[0]
        
        # Store vocabulary
        self.vocab = set()
        
        # Try to load pretrained model
        try:
            self.load_model()
        except Exception as e:
            print(f"No pretrained model loaded: {str(e)}")
    
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        
        Compute the logits (log probabilities) for each possible next token
        given the context of previous tokens.
        
        Args:
            input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
            
        Returns:
            logits: Tensor of shape (batch_size, sequence_length, vocab_size) containing log probabilities
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        vocab_size = len(self.vocab)
        
        # Create a sorted list of vocabulary to ensure consistent ordering
        vocab_list = sorted(list(self.vocab))
        
        # Create a mapping from vocabulary item to index position
        # This is critical for correctly mapping probabilities to output tensor positions
        vocab_to_idx = {token: idx for idx, token in enumerate(vocab_list)}
        
        # Create output tensor for logits
        logits = torch.zeros(batch_size, seq_length, vocab_size, device=device)
        
        # Process each sequence in the batch
        for batch_idx in range(batch_size):
            sequence = input_ids[batch_idx]
            
            # Calculate logits for each position in the sequence
            for pos_idx in range(seq_length):
                # Extract context (previous n-1 tokens)
                context_start = max(0, pos_idx - (self.n - 1))
                context = tuple(sequence[context_start:pos_idx].tolist())
                
                # Calculate probabilities for all tokens in vocabulary
                for token_id in vocab_list:
                    # Calculate probability
                    prob = self.get_probability(context, token_id)
                    
                    # Map to the correct output position using vocab_to_idx
                    output_idx = vocab_to_idx[token_id]
                    
                    # Convert to log probability and store
                    logits[batch_idx, pos_idx, output_idx] = np.log(prob + EPSILON)
        
        return logits
    
    def get_probability(self, context: Tuple[int, ...], next_token_id: int) -> float:
        """Calculate the probability of a token given its context.
        
        Args:
            context: Tuple of previous token IDs (can be shorter than n-1)
            next_token_id: The token ID to calculate probability for
            
        Returns:
            float: Probability of the token given the context
        """
        if self.smoothing_method == LAPLACE_SMOOTHING:
            return self._laplace_smoothing(context, next_token_id)
        elif self.smoothing_method == STUPID_BACKOFF:
            return self._stupid_backoff(context, next_token_id)
        else:
            raise ValueError(f"Unknown smoothing method: {self.smoothing_method}")
    
    def _laplace_smoothing(self, context: Tuple[int, ...], next_token_id: int) -> float:
        """Implement Laplace (additive) smoothing.
        
        P(w_n|w_{1:n-1}) = (count(w_{1:n}) + α) / (count(w_{1:n-1}) + α|V|)
        
        Args:
            context: Tuple of previous token IDs
            next_token_id: The token ID to calculate probability for
            
        Returns:
            float: Smoothed probability
        """
        alpha = self.smoothing_params.get("alpha", DEFAULT_LAPLACE_ALPHA)
        
        # Get the ngram order (number of tokens in context + 1)
        order = len(context) + 1
        order = min(order, self.n)  # Cap at max n-gram size
        
        if order == 1:
            # Unigram case (no context)
            numerator = self.unigram_counts[next_token_id] + alpha
            denominator = sum(self.unigram_counts.values()) + alpha * len(self.vocab)
        else:
            # Use only the relevant part of the context (last n-2 tokens)
            context = context[-(order-1):]
            
            # Get counts
            ngram = context + (next_token_id,)
            ngram_count = self._get_ngram_count(ngram)
            context_count = self._get_ngram_count(context)
            
            # Calculate probability with Laplace smoothing
            numerator = ngram_count + alpha
            denominator = context_count + alpha * len(self.vocab)
        
        return numerator / max(denominator, EPSILON)
    
    def _stupid_backoff(self, context: Tuple[int, ...], next_token_id: int) -> float:
        """Implement Stupid Backoff smoothing.
        
        S(w_n|w_{1:n-1}) = count(w_{1:n})/count(w_{1:n-1})   if count(w_{1:n}) > 0
                          = λ * S(w_n|w_{2:n-1})              otherwise
        
        Args:
            context: Tuple of previous token IDs
            next_token_id: The token ID to calculate probability for
            
        Returns:
            float: Probability score (not normalized)
        """
        lambda_val = self.smoothing_params.get("lambda", DEFAULT_BACKOFF_LAMBDA)
        discount_factor = 1.0  # Start with no discount
        
        # Start with full context
        current_context = context
        
        while True:
            # Get the current n-gram order
            order = len(current_context) + 1
            
            if order == 1:
                # Reached unigram case
                unigram_prob = (self.unigram_counts[next_token_id] + EPSILON) / max(sum(self.unigram_counts.values()), 1)
                return discount_factor * unigram_prob
            
            # Get counts for current order
            ngram = current_context + (next_token_id,)
            ngram_count = self._get_ngram_count(ngram)
            context_count = self._get_ngram_count(current_context)
            
            # If we have a count, use it - but avoid division by zero
            if ngram_count > 0:
                return discount_factor * (ngram_count / max(context_count, EPSILON))
            
            # Otherwise, back off to lower order by discarding oldest token
            current_context = current_context[1:]
            
            # Apply discount factor (just once for each backoff level)
            discount_factor *= lambda_val
    
    def _get_ngram_count(self, ngram: Tuple[int, ...]) -> int:
        """Get the count for an n-gram.
        
        Args:
            ngram: Tuple of token IDs
            
        Returns:
            int: Count of the n-gram
        """
        order = len(ngram)
        
        if order == 0:
            return sum(self.unigram_counts.values())  # Total token count
        elif order == 1:
            return self.unigram_counts[ngram[0]]
        
        # For higher order n-grams, we need to navigate nested dictionaries
        current_dict = self.ngram_counts[order-1]
        
        # Convert from a tuple to a string key for the dictionary
        key = "_".join(map(str, ngram))
        return current_dict.get(key, 0)
    
    def _update_ngram_count(self, ngram: Tuple[int, ...], count: int = 1):
        """Update the count for an n-gram.
        
        Args:
            ngram: Tuple of token IDs
            count: Amount to increment by (default: 1)
        """
        order = len(ngram)
        
        if order == 0:
            return  # Nothing to update
        elif order == 1:
            self.unigram_counts[ngram[0]] += count
            return
        
        # For higher order n-grams, update the corresponding dictionary
        key = "_".join(map(str, ngram))
        self.ngram_counts[order-1][key] += count
    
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
            
            # Update vocabulary
            for token in tokens:
                self.vocab.add(token)
            
            # Count n-grams of all orders from 1 to n
            for i in range(len(tokens)):
                # Update unigram count
                self._update_ngram_count((tokens[i],))
                
                # Update higher-order n-gram counts
                for order in range(2, self.n + 1):
                    if i >= order - 1:
                        ngram = tuple(tokens[i-(order-1):i+1])
                        self._update_ngram_count(ngram)
        
        print(f"Training completed with {self.n}-gram model. Vocabulary size: {len(self.vocab)}")
        self.save_model()
    
    def save_model(self, path: Optional[str] = None):
        """Save the model to disk."""
        if path is None:
            path = os.path.join(cfg.MODEL_PATH, self.model_name)

        Path(path).mkdir(parents=True, exist_ok=True)
        
        # Convert defaultdicts to regular dicts for serialization
        ngram_counts_dict = []
        for counts in self.ngram_counts:
            if isinstance(counts, defaultdict):
                ngram_counts_dict.append(dict(counts))
            else:
                ngram_counts_dict.append(counts)
        
        model_data = {
            'n': self.n,
            'tokenizer_type': self.tokenizer_type,
            'smoothing_method': self.smoothing_method,
            'smoothing_params': self.smoothing_params,
            'ngram_counts': ngram_counts_dict,
            'vocab': list(self.vocab)
        }

        with open(os.path.join(path, f'{self.model_name}_model.pkl'), 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {path}")
    
    def load_model(self, path: Optional[str] = None):
        """Load the model from disk."""
        if path is None:
            path = os.path.join(cfg.MODEL_PATH, self.model_name)

        model_file = os.path.join(path, f'{self.model_name}_model.pkl')

        if not os.path.exists(model_file):
            raise FileNotFoundError(f"No model found at {model_file}")

        with open(model_file, 'rb') as f:
            model_data = pickle.load(f)

        # Load configuration
        self.n = model_data['n']
        self.tokenizer_type = model_data['tokenizer_type']
        self.smoothing_method = model_data['smoothing_method']
        self.smoothing_params = model_data['smoothing_params']
        
        # Reinitialize data structures
        self.ngram_counts = [defaultdict(int) for _ in range(self.n)]
        
        # Load counts
        for i, counts in enumerate(model_data['ngram_counts']):
            if i < len(self.ngram_counts):
                self.ngram_counts[i].update(counts)
        
        # Update reference to unigram counts
        self.unigram_counts = self.ngram_counts[0]
        
        # Load vocabulary
        self.vocab = set(model_data['vocab'])

        print(f"Model loaded from {path} (n={self.n}, smoothing={self.smoothing_method})")

    @classmethod
    def is_available(cls) -> bool:
        """Check if the model is available (trained weights exist)
        
        Returns:
            bool: True if the model is available, False otherwise
        """
        # Use the parent class implementation
        return super().is_available()

    def evaluate(self, dataset_name: str, tokenizer: Tokenizer) -> Dict[str, float]:
        """Evaluate the model on a dataset.
        
        Computes perplexity and other metrics to assess model performance.
        
        Args:
            dataset_name: The identifier of the dataset to evaluate on
            tokenizer: An instance of the Tokenizer class to use for tokenization
            
        Returns:
            metrics: Dictionary containing evaluation metrics (perplexity, etc.)
        """
        dataset = Dataset.get(dataset_name)
        total_log_likelihood = 0.0
        total_tokens = 0
        
        # Process each document
        for document in dataset:
            tokens = tokenizer.tokenize_with_markers(document)
            
            # Skip documents that are too short
            if len(tokens) < 2:
                continue
                
            # Calculate log-likelihood for each position in the document
            for i in range(1, len(tokens)):
                # Create context from previous tokens (up to n-1)
                context_start = max(0, i - (self.n - 1))
                context = tuple(tokens[context_start:i])
                
                # Get probability of the current token given its context
                next_token = tokens[i]
                prob = self.get_probability(context, next_token)
                
                # Accumulate log likelihood
                total_log_likelihood += np.log(prob + EPSILON)
                total_tokens += 1
        
        # Calculate metrics
        avg_log_likelihood = total_log_likelihood / max(total_tokens, 1)
        perplexity = np.exp(-avg_log_likelihood)
        
        metrics = {
            'perplexity': perplexity,
            'avg_log_likelihood': avg_log_likelihood,
            'total_tokens': total_tokens
        }
        
        print(f"Evaluation on {dataset_name}: Perplexity = {perplexity:.2f}")
        return metrics


if __name__ == "__main__":
    import click
    
    @click.group()
    def cli():
        """Command-line interface for language models."""
        pass
    
    """
    @cli.command()
    @click.option('--dataset', default='dev', help='Dataset to use for training')
    @click.option('--tokenizer', default='whitespace', help='Tokenizer to use')
    def train(dataset, tokenizer):
        \"\"\"Train the bigram model.\"\"\"
        model = BigramModel()
        model.train_model(dataset_name=dataset, tokenizer=tokenizer)
    """
    
    @cli.command()
    @click.option('--dataset', default='dev', help='Dataset to use for training')
    @click.option('--tokenizer', default='whitespace', help='Tokenizer to use')
    @click.option('--n', type=int, required=True, help='N-gram size (required)')
    @click.option('--smoothing', type=str, required=True, 
                  help=f'Smoothing method ({LAPLACE_SMOOTHING} or {STUPID_BACKOFF})')
    def train_ngram(dataset, tokenizer, n, smoothing):
        """Train the n-gram model with customized parameters."""
        # Get tokenizer first to ensure it exists
        tokenizer_obj = Tokenizer.get(tokenizer)
        
        # Create model with same tokenizer type
        model = NgramModel(n=n, tokenizer_type=tokenizer, smoothing_method=smoothing)
        
        # Train model
        model.train_model(dataset_name=dataset, tokenizer=tokenizer_obj)
    
    @cli.command()
    @click.option('--dataset', default='dev', help='Dataset to use for evaluation')
    @click.option('--tokenizer', default='whitespace', help='Tokenizer to use')
    @click.option('--n', type=int, required=True, help='N-gram size (required)')
    @click.option('--smoothing', type=str, required=True, 
                  help=f'Smoothing method ({LAPLACE_SMOOTHING} or {STUPID_BACKOFF})')
    def evaluate_ngram(dataset, tokenizer, n, smoothing):
        """Evaluate the n-gram model on a dataset."""
        # Get tokenizer
        tokenizer_obj = Tokenizer.get(tokenizer)
        
        # Create model with specified parameters
        model = NgramModel(n=n, tokenizer_type=tokenizer, smoothing_method=smoothing)
        
        # Evaluate model
        metrics = model.evaluate(dataset_name=dataset, tokenizer=tokenizer_obj)
        
        # Display detailed metrics
        print(f"Evaluation results on {dataset}:")
        for metric, value in metrics.items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.4f}")
            else:
                print(f"  {metric}: {value}")
    
    cli()