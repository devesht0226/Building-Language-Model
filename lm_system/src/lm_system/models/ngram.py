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
>>> from lm_system.models import Model
>>> model = Model.from_pretrained("path/to/model")
>>> logits = model(input_ids)

Features:
- Implements n-gram language modeling with various smoothing methods
- Supports saving and loading of trained models
- Compatible with the Model interface for loading from config
"""

import pickle
import json
import yaml
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List, Union
import numpy as np
import torch
import click

import lm_system.settings as cfg
from lm_system.dataset import Dataset
from lm_system.tokenizer import Tokenizer
from lm_system.models.model import Model, ModelSettings
from lm_system.settings import get_logger

# Use centralized logging
logger = get_logger(__name__)

# Constants
LAPLACE_SMOOTHING = "laplace"
STUPID_BACKOFF = "stupid_backoff"
DEFAULT_LAPLACE_ALPHA = 1.0
DEFAULT_BACKOFF_LAMBDA = 0.4
EPSILON = 1e-10  # Small value to avoid log(0)
DEFAULT_MAX_VOCAB_SIZE = 50000  # Default maximum vocabulary size


@Model.register("ngram")
class NgramModel(Model):
    """An n-gram language model that predicts the next word based on the previous n-1 words.
    
    This model implements a classic n-gram approach for language modeling. It counts
    occurrences of n-grams in the training data and uses these counts to estimate
    probabilities of words given their context.
    
    Key features:
    - Configurable n-gram size (2 for bigram, 3 for trigram, etc.)
    - Support for different smoothing methods (Laplace, Stupid Backoff)
    - Compatible with the AutoModel interface for loading from config
    - Integrated tokenizer support for direct text processing
    
    Attributes:
        model_name: Name of the model ("ngram")
        n: Size of the n-grams (e.g., 2 for bigram, 3 for trigram)
        tokenizer_type: Type of tokenizer used
        smoothing_method: Method for smoothing probabilities ("laplace" or "stupid_backoff")
        ngram_counts: List of dictionaries storing counts for each n-gram order
        vocab: Set of all tokens in the vocabulary
        tokenizer: The tokenizer instance associated with this model
    """
    model_name = "ngram"
    
    def __init__(
        self,
        n: int = 2,
        tokenizer: Optional[Tokenizer] = None,
        tokenizer_type: Optional[str] = None,
        trained_tokenizer_name: Optional[str] = None,
        smoothing_method: str = "laplace",
        trained_model_name: Optional[str] = None
    ):
        if tokenizer is None:
            if tokenizer_type is not None:
                tokenizer = Tokenizer.get(tokenizer_type, trained_tok_name=trained_tokenizer_name)
            else:
                raise ValueError("A tokenizer or tokenizer_type must be provided!")
        self.n = n
        self.tokenizer = tokenizer
        self.tokenizer_type = tokenizer.tokenizer_name
        self.smoothing_method = smoothing_method
        self.trained_model_name = trained_model_name
        # Set fixed smoothing parameters
        if smoothing_method == LAPLACE_SMOOTHING:
            self.smoothing_params = {"alpha": DEFAULT_LAPLACE_ALPHA}
        elif smoothing_method == STUPID_BACKOFF:
            self.smoothing_params = {"lambda": DEFAULT_BACKOFF_LAMBDA}
        else:
            raise ValueError(f"Unknown smoothing method: {smoothing_method}. "
                                f"Supported methods: {LAPLACE_SMOOTHING}, {STUPID_BACKOFF}")
        # Initialize data structures for counts
        self.ngram_counts = [defaultdict(int) for _ in range(n)]
        self.unigram_counts = self.ngram_counts[0]
        self.vocab = set()
        self.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
    
    def __call__(self, input_data: Union[str, torch.Tensor, List[int], dict]) -> torch.Tensor:
        if isinstance(input_data, dict) and 'input_ids' in input_data:
            input_ids = input_data['input_ids']
        elif isinstance(input_data, str):
            encoding = self.tokenizer(input_data)
            input_ids = encoding['input_ids']
        elif isinstance(input_data, list):
            input_ids = torch.tensor([input_data])
        else:
            input_ids = input_data
        return self._forward(input_ids)
    
    def _forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Internal forward pass implementation.
        
        :param input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
        :type input_ids: torch.Tensor
        :return: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        :rtype: torch.Tensor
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
    
    def tokenize(self, text: str) -> List[int]:
        return self.tokenizer.tokenize(text)
    
    def decode(self, token_ids: List[int]) -> str:
        return self.tokenizer.decode(token_ids)
    
    def get_probability(self, context: Tuple[int, ...], next_token_id: int) -> float:
        """Calculate the probability of a token given its context.
        
        :param context: Tuple of previous token IDs (can be shorter than n-1)
        :type context: Tuple[int, ...]
        :param next_token_id: The token ID to calculate probability for
        :type next_token_id: int
        :return: Probability of the token given the context
        :rtype: float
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
        
        :param context: Tuple of previous token IDs
        :type context: Tuple[int, ...]
        :param next_token_id: The token ID to calculate probability for
        :type next_token_id: int
        :return: Smoothed probability
        :rtype: float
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
        
        :param context: Tuple of previous token IDs
        :type context: Tuple[int, ...]
        :param next_token_id: The token ID to calculate probability for
        :type next_token_id: int
        :return: Probability score (not normalized)
        :rtype: float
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
        
        :param ngram: Tuple of token IDs
        :type ngram: Tuple[int, ...]
        :return: Count of the n-gram
        :rtype: int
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
        
        :param ngram: Tuple of token IDs
        :type ngram: Tuple[int, ...]
        :param count: Amount to increment by, defaults to 1
        :type count: int, optional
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
    
    def _save(self):
        """Save the model to disk."""
        if not self.trained_model_name:
            raise ValueError("Cannot save model without a trained_model_name")

        # Save model state
        model_path = ModelSettings.model_path(self.model_name, self.trained_model_name)
        
        with open(model_path, 'wb') as f:
            pickle.dump({
                'ngram_counts': self.ngram_counts,
                'vocab': self.vocab,
                'n': self.n,
                'smoothing_method': self.smoothing_method,
                'smoothing_params': self.smoothing_params,
                'trained_tokenizer_name': self.trained_tokenizer_name
            }, f)

        # Save configuration
        config = {
            'model_type': self.model_name,  # Changed from model_name to model_type for consistency
            'trained_model_name': self.trained_model_name,
            'n': self.n,
            'smoothing_method': self.smoothing_method,
            'tokenizer_type': self.tokenizer_type,
            'trained_tokenizer_name': self.trained_tokenizer_name,
            'vocab_size': len(self.vocab)
        }
        
        config_path = ModelSettings.config_path(self.trained_model_name)
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Model saved to {model_path}")
        logger.info(f"Config saved to {config_path}")

    def _load(self):
        """Load the model from disk."""
        if not self.trained_model_name:
            raise ValueError("Cannot load model without a trained_model_name")

        model_path = ModelSettings.model_path(self.model_name, self.trained_model_name)
        if not model_path.exists():
            raise FileNotFoundError(f"No model file found at {model_path}")

        with open(model_path, 'rb') as f:
            state = pickle.load(f)
            self.ngram_counts = state['ngram_counts']
            self.vocab = state['vocab']
            self.n = state['n']
            self.smoothing_method = state['smoothing_method']
            self.smoothing_params = state['smoothing_params']
            self.trained_tokenizer_name = state['trained_tokenizer_name']

        logger.info(f"Model loaded from {model_path}")

    @classmethod
    def is_available(cls, trained_model_name: Optional[str] = None) -> bool:
        """Check if the model is available with the given configuration.
        
        :param trained_model_name: Name of a trained model configuration to check for
        :type trained_model_name: str, optional
        :return: True if the model is available, False otherwise
        :rtype: bool
        """
        if trained_model_name:
            config_path = ModelSettings.config_path(trained_model_name)
            model_path = ModelSettings.model_path(cls.model_name, trained_model_name)
            return config_path.exists() and model_path.exists()
        else:
            # Check for any model files in the default location
            model_dir = Path(cfg.MODEL_PATH) / cls.model_name
            return model_dir.exists() and any(model_dir.glob('*_model.pkl'))

    def evaluate(self, dataset_name: str, tokenizer: Tokenizer) -> Dict[str, float]:
        """Evaluate the model on a dataset.
        
        Computes perplexity and other metrics to assess model performance.
        
        :param dataset_name: The identifier of the dataset to evaluate on
        :type dataset_name: str
        :param tokenizer: An instance of the Tokenizer class to use for tokenization
        :type tokenizer: Tokenizer
        :return: Dictionary containing evaluation metrics (perplexity, etc.)
        :rtype: Dict[str, float]
        """
        dataset = Dataset.get(dataset_name)
        total_log_likelihood = 0.0
        total_tokens = 0
        
        logger.info(f"Evaluating model on dataset '{dataset_name}'...")
        
        # Process each document
        for document in dataset:
            encoding = tokenizer(document)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            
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
        
        logger.info(f"Evaluation on {dataset_name}: Perplexity = {perplexity:.2f}")
        return metrics

    @classmethod
    def train(cls, dataset_name: str, tokenizer: Tokenizer, n: int, smoothing_method: str = "laplace", max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE):
        """Train the model on the provided dataset.
        
        :param dataset_name: The identifier of the dataset to train on 
        :type dataset_name: str
        :param tokenizer: An instance of the Tokenizer class to use for tokenization
        :type tokenizer: Tokenizer
        :param n: N-gram size (e.g. 2 for bigram, 3 for trigram)
        :type n: int
        :param smoothing_method: Method for smoothing probabilities
        :type smoothing_method: str
        :param max_vocab_size: Maximum vocabulary size to keep
        :type max_vocab_size: int, optional
        :return: Trained model instance
        :rtype: NgramModel
        """
        # Create a new instance of the model
        model = cls(n=n, tokenizer=tokenizer, smoothing_method=smoothing_method)
        
        dataset = Dataset.get(dataset_name)
        
        logger.info(f"Training {model.n}-gram model on dataset '{dataset_name}'...")
        
        # Store the trained tokenizer name if available
        model.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        # Process each document
        token_freq = defaultdict(int)
        for document in dataset:
            encoding = tokenizer(document)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            
            # Count token frequencies and update vocabulary
            for token in tokens:
                token_freq[token] += 1
                model.vocab.add(token)
            
            # Count n-grams of all orders from 1 to n
            for i in range(len(tokens)):
                # Update unigram count
                model._update_ngram_count((tokens[i],))
                
                # Update higher-order n-gram counts
                for order in range(2, model.n + 1):
                    if i >= order - 1:
                        ngram = tuple(tokens[i-(order-1):i+1])
                        model._update_ngram_count(ngram)
        
        # Prune vocabulary if needed
        final_vocab_size = len(model.vocab)
        if max_vocab_size > 0 and len(model.vocab) > max_vocab_size:
            logger.info(f"Pruning vocabulary from {len(model.vocab)} to {max_vocab_size} tokens")
            # Sort tokens by frequency and keep only the top max_vocab_size
            sorted_tokens = sorted(token_freq.items(), key=lambda x: x[1], reverse=True)
            keep_tokens = {tok for tok, _ in sorted_tokens[:max_vocab_size]}
            model.vocab = keep_tokens
            final_vocab_size = len(model.vocab)
        
        # Generate a trained model name with the requested format
        model.trained_model_name = f"{model.model_name}-{model.n}-{dataset_name}-{model.tokenizer_type}-{model.smoothing_method}-{final_vocab_size}"
        
        logger.info(f"Training completed with {model.n}-gram model. Vocabulary size: {final_vocab_size}")
        model._save()
        
        return model

    def save(self, path: Optional[str] = None):
        """Public method to save the model, as required by the Model base class."""
        # Optionally, allow saving to a custom path in the future
        self._save()

    def load(self, path: Optional[str] = None):
        """Public method to load the model, as required by the Model base class."""
        # Optionally, allow loading from a custom path in the future
        self._load()

    def _load_tokenizer(self):
        """Load the tokenizer using tokenizer_type and trained_tokenizer_name if not already set."""
        if self.tokenizer is None:
            self.tokenizer = Tokenizer.get(self.tokenizer_type, trained_tok_name=self.trained_tokenizer_name)

    @classmethod
    def from_config(cls, config):
        return cls(
            n=config["n"],
            tokenizer_type=config["tokenizer_type"],
            trained_tokenizer_name=config.get("trained_tokenizer_name"),
            smoothing_method=config["smoothing_method"],
            trained_model_name=config.get("trained_model_name")
        )


@click.group()
def cli():
    """Command-line interface for n-gram language models."""
    pass


@cli.command()
@click.option('--dataset', default='dev', help='Dataset to use for training')
@click.option('--tokenizer', help='Tokenizer to use (can be tokenizer type or trained tokenizer name)')
@click.option('--n', type=int, required=True, help='N-gram size (required)')
@click.option('--smoothing', type=str, required=True, 
                help=f'Smoothing method ({LAPLACE_SMOOTHING} or {STUPID_BACKOFF})')
def train_ngram(dataset, tokenizer, n, smoothing):
    """Train the n-gram model with customized parameters."""
    # Parse the tokenizer parameter to separate tokenizer_type and trained_tok_name
    if '-' in tokenizer:
        # Format is likely "tokenizer_type-dataset-size"
        tokenizer_type = tokenizer.split('-')[0]
        trained_tok_name = tokenizer
    else:
        # Just a tokenizer type was provided
        tokenizer_type = tokenizer
        trained_tok_name = None
    
    # Get tokenizer instance
    try:
        tokenizer_obj = Tokenizer.get(tokenizer_type, trained_tok_name=trained_tok_name)
    except ValueError as e:
        logger.error(f"Failed to get tokenizer: {e}")
        logger.info(f"Available tokenizer types: {Tokenizer.available()}")
        raise
    
    # Create model with the tokenizer type
    model = NgramModel(n=n, tokenizer=tokenizer_obj, smoothing_method=smoothing)
    
    # Train model
    model.train(dataset_name=dataset, tokenizer=tokenizer_obj)


@cli.command()
@click.option('--dataset', default='dev', help='Dataset to use for evaluation')
@click.option('--tokenizer', help='Tokenizer to use (can be tokenizer type or trained tokenizer name)')
@click.option('--n', type=int, required=True, help='N-gram size (required)')
@click.option('--smoothing', type=str, required=True, 
                help=f'Smoothing method ({LAPLACE_SMOOTHING} or {STUPID_BACKOFF})')
def evaluate_ngram(dataset, tokenizer, n, smoothing):
    """Evaluate the n-gram model on a dataset."""
    # Parse the tokenizer parameter to separate tokenizer_type and trained_tok_name
    if '-' in tokenizer:
        # Format is likely "tokenizer_type-dataset-size"
        tokenizer_type = tokenizer.split('-')[0]
        trained_tok_name = tokenizer
    else:
        # Just a tokenizer type was provided
        tokenizer_type = tokenizer
        trained_tok_name = None
    
    # Get tokenizer instance
    try:
        tokenizer_obj = Tokenizer.get(tokenizer_type, trained_tok_name=trained_tok_name)
    except ValueError as e:
        logger.error(f"Failed to get tokenizer: {e}")
        logger.info(f"Available tokenizer types: {Tokenizer.available()}")
        raise
    
    # Create model with the tokenizer type
    model = NgramModel(n=n, tokenizer=tokenizer_obj, smoothing_method=smoothing)
    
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