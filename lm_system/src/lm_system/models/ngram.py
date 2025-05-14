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
>>> logits = model("This is some input text")  # Direct text processing
"""

import pickle
import json
import yaml
import logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List, Union
import numpy as np
import torch
import click

import lm_system.settings as cfg
from lm_system.dataset import Dataset
from lm_system.tokenizer import Tokenizer
from lm_system.models.model import Model

# Set up module-level logger
logger = logging.getLogger(__name__)

# Constants
LAPLACE_SMOOTHING = "laplace"
STUPID_BACKOFF = "stupid_backoff"
DEFAULT_LAPLACE_ALPHA = 1.0
DEFAULT_BACKOFF_LAMBDA = 0.4
EPSILON = 1e-10  # Small value to avoid log(0)
DEFAULT_MAX_VOCAB_SIZE = 50000  # Default maximum vocabulary size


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
    # Define the template for configuration files similar to tokenizer
    config_filename_tmpl = cfg.MODEL_PATH / 'config' / '{trained_model_name}.yaml'
    model_file_tmpl = cfg.MODEL_PATH / model_name / '{trained_model_name}_model.pkl'
    
    def __init__(self, trained_model_name: Optional[str] = None, n: int = 2, 
                tokenizer_type: str = "whitespace", smoothing_method: str = "laplace"):
        """Initialize the n-gram language model with configurable parameters.
        
        :param trained_model_name: Name of a pre-trained model configuration to load
        :type trained_model_name: str, optional
        :param n: The n-gram size (n=2 for bigram, n=3 for trigram, etc.)
        :type n: int, optional
        :param tokenizer_type: The type of tokenizer to use
        :type tokenizer_type: str, optional
        :param smoothing_method: The smoothing method to use ('laplace' or 'stupid_backoff')
        :type smoothing_method: str, optional
        """
        # Load configuration from config directory if trained_model_name is provided
        if trained_model_name is not None:
            config_path = self.config_filename_tmpl.format(trained_model_name=trained_model_name)
            if config_path.exists():
                with open(config_path, "r") as f:
                    config = yaml.safe_load(f)
                    n = config.get("n", n)
                    tokenizer_type = config.get("tokenizer_type", tokenizer_type)
                    smoothing_method = config.get("smoothing_method", smoothing_method)
                
                # Save the trained model name for loading the model data
                self.trained_model_name = trained_model_name
            else:
                logger.warning(f"Configuration '{trained_model_name}' not found, using defaults.")
                self.trained_model_name = None
        else:
            self.trained_model_name = None
        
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
        
        # Initialize tokenizer
        self.tokenizer = None
        
        # Try to load pretrained model
        try:
            self._load()
            # Load associated tokenizer
            self._load_tokenizer()
        except Exception as e:
            logger.info(f"No pretrained model loaded: {str(e)}")
    
    def _load_tokenizer(self):
        """Load the tokenizer associated with this model.
        
        :raises ImportError: If the tokenizer module is not available
        :raises ValueError: If the specified tokenizer type is not found
        """
        if not self.tokenizer_type:
            logger.warning("No tokenizer type specified, skipping tokenizer loading")
            return
        
        try:
            self.tokenizer = Tokenizer.get(self.tokenizer_type)
            logger.info(f"Loaded tokenizer '{self.tokenizer_type}' for model")
        except ImportError:
            logger.error("Could not import tokenizer module")
            raise
        except ValueError:
            logger.error(f"Tokenizer type '{self.tokenizer_type}' not found")
            raise
    
    def __call__(self, input_data: Union[str, torch.Tensor, List[int]]) -> torch.Tensor:
        """Forward pass of the model to compute log probabilities (logits).
        
        Accepts either raw text or tokenized inputs.
        
        :param input_data: Either a string of text to process or token IDs as tensor/list
        :type input_data: Union[str, torch.Tensor, List[int]]
        :return: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        :rtype: torch.Tensor
        """
        # Handle different input types
        if isinstance(input_data, str):
            # If input is raw text, tokenize it first
            if self.tokenizer is None:
                self._load_tokenizer()
            
            if self.tokenizer is None:
                raise ValueError("No tokenizer available to process text input")
                
            token_ids = self.tokenizer.tokenize(input_data)
            input_ids = torch.tensor([token_ids])  # Add batch dimension
        elif isinstance(input_data, list):
            # If input is a list of token IDs
            input_ids = torch.tensor([input_data])  # Add batch dimension
        else:
            # Assume input is already a tensor of token IDs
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
        """Tokenize text using the model's tokenizer.
        
        :param text: The text to tokenize
        :type text: str
        :return: List of token IDs
        :rtype: List[int]
        :raises ValueError: If no tokenizer is available
        """
        if self.tokenizer is None:
            self._load_tokenizer()
            
        if self.tokenizer is None:
            raise ValueError("No tokenizer available")
            
        return self.tokenizer.tokenize(text)
    
    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text.
        
        :param token_ids: List of token IDs to decode
        :type token_ids: List[int]
        :return: The decoded text
        :rtype: str
        :raises ValueError: If no tokenizer is available
        """
        if self.tokenizer is None:
            self._load_tokenizer()
            
        if self.tokenizer is None:
            raise ValueError("No tokenizer available")
            
        return self.tokenizer.decode(token_ids)
    
    def predict_next_token(self, context: Union[str, List[int]]) -> int:
        """Predict the most likely next token given a context.
        
        :param context: Either a text string or list of token IDs
        :type context: Union[str, List[int]]
        :return: The ID of the most likely next token
        :rtype: int
        """
        if isinstance(context, str):
            # Tokenize the context text
            context_ids = self.tokenize(context)
        else:
            # Use provided token IDs
            context_ids = context
            
        # Get logits for all possible next tokens
        input_tensor = torch.tensor([context_ids])
        logits = self._forward(input_tensor)
        
        # Get the most likely token ID
        next_token_id = torch.argmax(logits[0, -1]).item()
        return next_token_id
    
    def predict_next_word(self, context: Union[str, List[int]]) -> str:
        """Predict the most likely next word given a context.
        
        :param context: Either a text string or list of token IDs
        :type context: Union[str, List[int]]
        :return: The most likely next word as text
        :rtype: str
        """
        next_token_id = self.predict_next_token(context)
        return self.decode([next_token_id])
    
    def generate(self, prompt: str, max_length: int = 20, temperature: float = 1.0) -> str:
        """Generate text continuing from the given prompt.
        
        :param prompt: The starting text to continue from
        :type prompt: str
        :param max_length: Maximum number of tokens to generate
        :type max_length: int
        :param temperature: Controls randomness in generation (1.0 = normal, <1.0 = more deterministic)
        :type temperature: float
        :return: The generated text including the prompt
        :rtype: str
        """
        if self.tokenizer is None:
            self._load_tokenizer()
            
        # Tokenize the prompt
        tokens = self.tokenize(prompt)
        
        # Generate new tokens
        for _ in range(max_length):
            # Get logits for next token prediction
            input_tensor = torch.tensor([tokens])
            logits = self._forward(input_tensor)
            next_token_logits = logits[0, -1]
            
            # Apply temperature
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
                
            # Convert to probabilities
            probs = torch.softmax(next_token_logits, dim=0)
            
            # Sample from the distribution
            next_token_id = torch.multinomial(probs, 1).item()
            
            # Add to generated sequence
            tokens.append(next_token_id)
            
            # Check for EOS token or other stopping criteria if needed
        
        # Decode the full sequence
        return self.decode(tokens)
    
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
    
    @classmethod
    def train(cls, dataset_name: str, tokenizer: Tokenizer, n: int = 2, 
              smoothing_method: str = "laplace", max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE):
        """Train the model on the provided dataset.

        :param dataset_name: The identifier of the dataset
        :type dataset_name: str
        :param tokenizer: An instance of the Tokenizer class to use for tokenization
        :type tokenizer: Tokenizer
        :param n: The n-gram size (n=2 for bigram, n=3 for trigram, etc.)
        :type n: int, optional
        :param smoothing_method: The smoothing method to use ('laplace' or 'stupid_backoff')
        :type smoothing_method: str, optional
        :param max_vocab_size: Maximum vocabulary size to keep
        :type max_vocab_size: int, optional
        """
        dataset = Dataset.get(dataset_name)
        
        # Initialize class-level data
        cls.n = n
        cls.tokenizer_type = tokenizer.tokenizer_name
        cls.smoothing_method = smoothing_method
        cls.max_vocab_size = max_vocab_size
        cls.ngram_counts = [defaultdict(int) for _ in range(cls.n)]
        cls.vocab = set()
        
        # Process each document
        token_freq = defaultdict(int)
        logger.info(f"Processing dataset '{dataset_name}' to build {n}-gram model...")
        
        for document in dataset:
            tokens = tokenizer.tokenize_with_markers(document)
            
            # Count token frequencies for vocabulary pruning
            for token in tokens:
                token_freq[token] += 1
                cls.vocab.add(token)
            
            # Count n-grams of all orders from 1 to n
            for i in range(len(tokens)):
                # Update unigram count
                cls._update_ngram_count(cls, (tokens[i],))
                
                # Update higher-order n-gram counts
                for order in range(2, cls.n + 1):
                    if i >= order - 1:
                        ngram = tuple(tokens[i-(order-1):i+1])
                        cls._update_ngram_count(cls, ngram)
        
        # Prune vocabulary if needed
        final_vocab_size = len(cls.vocab)
        if max_vocab_size > 0 and len(cls.vocab) > max_vocab_size:
            logger.info(f"Pruning vocabulary from {len(cls.vocab)} to {max_vocab_size} tokens")
            # Sort tokens by frequency and keep only the top max_vocab_size
            sorted_tokens = sorted(token_freq.items(), key=lambda x: x[1], reverse=True)
            keep_tokens = {tok for tok, _ in sorted_tokens[:max_vocab_size]}
            cls.vocab = keep_tokens
            final_vocab_size = len(cls.vocab)
            # Note: We don't prune the n-gram counts as that would require more complex logic
        
        # Define a unique trained model name with the requested format:
        # modelname-modelsize-dataset-tokenizer-smoothingmethod-vocabsize
        cls.trained_model_name = f"{cls.model_name}-{n}-{dataset_name}-{cls.tokenizer_type}-{smoothing_method}-{final_vocab_size}"
        
        logger.info(f"Training completed with {cls.n}-gram model. Vocabulary size: {final_vocab_size}")
        # Save the model using the trained_model_name
        cls._save()
    
    @classmethod
    def _save(cls, path: Optional[str] = None):
        """Save the model to disk.
        
        :param path: Path where to save the model, defaults to cfg.MODEL_PATH/{model_name}
        :type path: str, optional
        """
        if not hasattr(cls, 'trained_model_name'):
            # If no trained_model_name set, generate one with a default vocab size
            vocab_size = len(getattr(cls, 'vocab', set()))
            cls.trained_model_name = f"{cls.model_name}-{cls.n}-unknown-{cls.tokenizer_type}-{cls.smoothing_method}-{vocab_size}"
        
        # Ensure model directory exists
        model_dir = Path(cfg.MODEL_PATH) / cls.model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Convert defaultdicts to regular dicts for serialization
        ngram_counts_dict = []
        for counts in cls.ngram_counts:
            if isinstance(counts, defaultdict):
                ngram_counts_dict.append(dict(counts))
            else:
                ngram_counts_dict.append(counts)
        
        # Get actual vocabulary size
        vocab_size = len(cls.vocab)
        
        model_data = {
            'n': cls.n,
            'tokenizer_type': cls.tokenizer_type,
            'smoothing_method': cls.smoothing_method,
            'smoothing_params': cls.smoothing_params,
            'ngram_counts': ngram_counts_dict,
            'vocab': list(cls.vocab),
            'vocab_size': vocab_size
        }

        # Save model weights using the template
        model_file = cls.model_file_tmpl.format(trained_model_name=cls.trained_model_name)
        with open(model_file, 'wb') as f:
            pickle.dump(model_data, f)

        # Save config in YAML format
        config = {
            "model_type": "ngram",
            "n": cls.n,
            "tokenizer_type": cls.tokenizer_type,
            "smoothing_method": cls.smoothing_method,
            "trained_model_name": cls.trained_model_name,
            "vocab_size": vocab_size
        }
        
        # Create config directory if it doesn't exist
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config file using the template
        config_file = cls.config_filename_tmpl.format(trained_model_name=cls.trained_model_name)
        with open(config_file, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Model saved to {model_file}")
        logger.info(f"Model configuration saved to {config_file}")
    
    def _load(self, path: Optional[str] = None):
        """Load the model from disk.
        
        Private method, only called from __init__.
        
        :param path: Path from where to load the model, defaults to cfg.MODEL_PATH/{model_name}
        :type path: str, optional
        :raises FileNotFoundError: If the model file is not found
        """
        if self.trained_model_name:
            # If we have a trained model name, use that to load the specific model
            model_file = self.model_file_tmpl.format(trained_model_name=self.trained_model_name)
        else:
            # Otherwise fall back to the default location
            if path is None:
                path = Path(cfg.MODEL_PATH) / self.model_name
            model_file = path / f'{self.model_name}_model.pkl'

        if not model_file.exists():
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

        logger.info(f"Model loaded from {model_file} (n={self.n}, smoothing={self.smoothing_method})")

    @classmethod
    def is_available(cls, trained_model_name: Optional[str] = None) -> bool:
        """Check if the model is available with the given configuration.
        
        :param trained_model_name: Name of a trained model configuration to check for
        :type trained_model_name: str, optional
        :return: True if the model is available, False otherwise
        :rtype: bool
        """
        if trained_model_name:
            config_path = cls.config_filename_tmpl.format(trained_model_name=trained_model_name)
            model_file = cls.model_file_tmpl.format(trained_model_name=trained_model_name)
            return config_path.exists() and model_file.exists()
        else:
            # Check for any model files in the default location
            model_path = Path(cfg.MODEL_PATH) / cls.model_name
            return model_path.exists() and any(model_path.glob('*_model.pkl'))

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
        
        logger.info(f"Evaluation on {dataset_name}: Perplexity = {perplexity:.2f}")
        return metrics

    def save(self, path: Optional[str] = None):
        """Save the model to the specified path or default location.
        
        :param path: Path where to save the model, defaults to cfg.MODEL_PATH/{model_name}
        :type path: str, optional
        """
        # Generate a trained_model_name if not already set
        if not hasattr(self, 'trained_model_name'):
            self.trained_model_name = f"{self.model_name}-{self.n}-unknown-{self.tokenizer_type}-{self.smoothing_method}-{len(self.vocab)}"
        
        # Ensure model directory exists
        model_dir = Path(cfg.MODEL_PATH) / self.model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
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
            'vocab': list(self.vocab),
            'vocab_size': len(self.vocab)
        }

        # Save model weights using the template
        model_file = self.model_file_tmpl.format(trained_model_name=self.trained_model_name)
        with open(model_file, 'wb') as f:
            pickle.dump(model_data, f)

        # Save config in YAML format
        config = {
            "model_type": "ngram",
            "n": self.n,
            "tokenizer_type": self.tokenizer_type,
            "smoothing_method": self.smoothing_method,
            "trained_model_name": self.trained_model_name,
            "vocab_size": len(self.vocab)
        }
        
        # Create config directory if it doesn't exist
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        
        # Save config file using the template
        config_file = self.config_filename_tmpl.format(trained_model_name=self.trained_model_name)
        with open(config_file, "w") as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Model saved to {model_file}")
        logger.info(f"Model configuration saved to {config_file}")

    def train(self, dataset_name: str, tokenizer: Tokenizer, max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE):
        """Train the model on the provided dataset.
        
        :param dataset_name: The identifier of the dataset to train on 
        :type dataset_name: str
        :param tokenizer: An instance of the Tokenizer class to use for tokenization
        :type tokenizer: Tokenizer
        :param max_vocab_size: Maximum vocabulary size to keep
        :type max_vocab_size: int, optional
        """
        dataset = Dataset.get(dataset_name)
        
        logger.info(f"Training {self.n}-gram model on dataset '{dataset_name}'...")
        
        # Process each document
        token_freq = defaultdict(int)
        for document in dataset:
            tokens = tokenizer.tokenize_with_markers(document)
            
            # Count token frequencies and update vocabulary
            for token in tokens:
                token_freq[token] += 1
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
        
        # Prune vocabulary if needed
        final_vocab_size = len(self.vocab)
        if max_vocab_size > 0 and len(self.vocab) > max_vocab_size:
            logger.info(f"Pruning vocabulary from {len(self.vocab)} to {max_vocab_size} tokens")
            # Sort tokens by frequency and keep only the top max_vocab_size
            sorted_tokens = sorted(token_freq.items(), key=lambda x: x[1], reverse=True)
            keep_tokens = {tok for tok, _ in sorted_tokens[:max_vocab_size]}
            self.vocab = keep_tokens
            final_vocab_size = len(self.vocab)
        
        # Generate a trained model name with the requested format
        self.trained_model_name = f"{self.model_name}-{self.n}-{dataset_name}-{self.tokenizer_type}-{self.smoothing_method}-{final_vocab_size}"
        
        logger.info(f"Training completed with {self.n}-gram model. Vocabulary size: {final_vocab_size}")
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