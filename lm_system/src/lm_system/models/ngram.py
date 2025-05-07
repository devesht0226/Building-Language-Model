"""N-gram language model implementation for the lm_system package.

This module provides the NgramModel class, which implements an n-gram language model
for predicting the next word based on the previous n-1 words. It supports various
smoothing methods to handle unseen n-grams.

The model can be used directly:
>>> from lm_system.models import NgramModel
>>> model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method="laplace")
>>> model.train_model(dataset_name="train", tokenizer=tokenizer)
>>> logits = model(input_ids)

Or loaded from a pre-trained model:
>>> from lm_system.models import AutoModel
>>> model = AutoModel.from_pretrained("path/to/model")
>>> logits = model(input_ids)
"""

import os
import pickle
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import click

import lm_system.settings as cfg
from lm_system.dataset import Dataset
from lm_system.tokenizer import Tokenizer
from lm_system.models.model import Model

# Constants
LAPLACE_SMOOTHING = "laplace"
STUPID_BACKOFF = "stupid_backoff"
DEFAULT_LAPLACE_ALPHA = 1.0
DEFAULT_BACKOFF_LAMBDA = 0.4
EPSILON = 1e-10  # Small value to avoid log(0)


class NgramModel(Model):
    """An n-gram language model that predicts the next word based on the previous n-1 words.
    
    This model implements a classic n-gram approach for language modeling. It counts
    occurrences of n-grams in the training data and uses these counts to estimate
    probabilities of words given their context.
    
    Key features:
    - Configurable n-gram size (2 for bigram, 3 for trigram, etc.)
    - Support for different smoothing methods (Laplace, Stupid Backoff)
    - Compatible with the AutoModel interface for loading from config
    
    Attributes:
        model_name: Name of the model ("ngram")
        n: Size of the n-grams (e.g., 2 for bigram, 3 for trigram)
        tokenizer_type: Type of tokenizer used
        smoothing_method: Method for smoothing probabilities ("laplace" or "stupid_backoff")
        ngram_counts: List of dictionaries storing counts for each n-gram order
        vocab: Set of all tokens in the vocabulary
    """
    model_name = "ngram"
    
    def __init__(self, n: int = 2, tokenizer_type: str = "whitespace", smoothing_method: str = "laplace"):
        """Initialize the n-gram model with configurable parameters.
        # TODO configuration. pass the __init__(self, train_model_name: str)
        -> look in config dir for parameters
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
            self.load()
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
        
        return logits  # return a tokenizer.BatchEncoding
    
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
    
    # TODO make classmethod, see tokenizer
    # TODO give trained_tokenizer_name and load here
    @classmethod
    def train(cls, dataset_name: str, tokenizer: Tokenizer):
        """Train the model on the provided dataset.

        Args:
            dataset_name: The identifier of the dataset.
            tokenizer: An instance of the Tokenizer class to use for tokenization.
        """
        dataset = Dataset.get(dataset_name)
        # TODO load trained tokenizer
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
        # TODO if this class method, there is no self -> pass all stuff that should be saved
        cls._save()
        # 
    
    @classmethod
    def _save(cls, path: Optional[str] = None):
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

        # Save model weights
        with open(os.path.join(path, f'{self.model_name}_model.pkl'), 'wb') as f:
            pickle.dump(model_data, f)

        # Save config
        # TODO do it like tokenizer (paths, yaml)
        # TODO dataset
        config = {
            "model_type": "ngram",
            "n": self.n,
            "tokenizer_type": self.tokenizer_type,  # save trained_tokenizer_name
            "smoothing_method": self.smoothing_method
        }
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

        print(f"Model saved to {path}")
    
    def load(self, path: Optional[str] = None):
        """Load the model from disk.
        # TODO make private, because only __init__ should call it
        """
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
    def is_available(cls, configuration) -> bool:
        """Check if the model is available (trained weights exist)
        
        Returns:
            bool: True if the model is available, False otherwise
        """
        # Use the parent class implementation
        # TODO: remove maybe? Make final checks in the __init__()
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
    # Add these instance methods to the NgramModel class

    def save(self, path: Optional[str] = None):
        """Save the model to the specified path or default location."""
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

        # Save model weights
        with open(os.path.join(path, f'{self.model_name}_model.pkl'), 'wb') as f:
            pickle.dump(model_data, f)

        # Save config
        config = {
            "model_type": "ngram",
            "n": self.n,
            "tokenizer_type": self.tokenizer_type,
            "smoothing_method": self.smoothing_method
        }
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(config, f, indent=2)

        print(f"Model saved to {path}")

    def train(self, dataset_name: str, tokenizer: Tokenizer):
        """Train the model on the provided dataset."""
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
        self.save()


@click.group()
def cli():
    """Command-line interface for n-gram language models."""
    pass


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
    model.train(dataset_name=dataset, tokenizer=tokenizer_obj)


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
            

# CLI commands for the NgramModel
if __name__ == "__main__":
    cli() 