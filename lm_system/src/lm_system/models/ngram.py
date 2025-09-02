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
>>> model = Model.from_pretrained("ngram-2-scientific")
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
from typing import Dict, Optional, Tuple, Any, List
import numpy as np
import torch
import lm_system.settings as cfg
from lm_system.dataset import Dataset, data_preparation
from lm_system.tokenizer import Tokenizer
from lm_system.models.model import Model
from lm_system.settings import get_logger

# Use centralized logging
logger = get_logger(__name__)

# Constants
LAPLACE_SMOOTHING = "laplace"
STUPID_BACKOFF = "stupid_backoff"
DEFAULT_LAPLACE_ALPHA = 0.1
DEFAULT_BACKOFF_LAMBDA = 0.4
EPSILON = 1e-10  # Small value to avoid log(0)
DEFAULT_MAX_VOCAB_SIZE = 50000  # Default maximum vocabulary size
DEFAULT_SMOOTHING_METHOD = None  # Default smoothing method if not specified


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
        # smoothing_method: str = "laplace",
        smoothing_method: Optional[str] = None,  # Changed to optional
        trained_model_name: Optional[str] = None,
        dataset_name: Optional[str] = None
    ):
        if tokenizer is None:
            if tokenizer_type is not None and trained_tokenizer_name is not None:
                tokenizer = Tokenizer.from_pretrained(trained_tokenizer_name)
            elif tokenizer_type is not None:
                tokenizer_class = Tokenizer.get(tokenizer_type)
                tokenizer = tokenizer_class()
            else:
                raise ValueError("A tokenizer or tokenizer_type must be provided!")
        self.n = n
        self.tokenizer = tokenizer
        self.tokenizer_type = tokenizer.tokenizer_name
        self.smoothing_method = smoothing_method
        self.trained_model_name = trained_model_name
        self.dataset_name = dataset_name
        # Set fixed smoothing parameters
        # if smoothing_method == LAPLACE_SMOOTHING:
        #     self.smoothing_params = {"alpha": DEFAULT_LAPLACE_ALPHA}
        # elif smoothing_method == STUPID_BACKOFF:
        #     self.smoothing_params = {"lambda": DEFAULT_BACKOFF_LAMBDA}
        # else:
        #     raise ValueError(f"Unknown smoothing method: {smoothing_method}. "
        #                         f"Supported methods: {LAPLACE_SMOOTHING}, {STUPID_BACKOFF}")
        
        # Initialize data structures for counts
        self.ngram_counts = [defaultdict(int) for _ in range(n)]
        self.unigram_counts = self.ngram_counts[0]
        self.vocab = set()
        self.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        # If trained_model_name is provided, load the trained model data
        if self.trained_model_name is not None:
            self._load()
    
    def __call__(self, inputs,
                smoothing_method: Optional[str] = None,
                smoothing_params: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        """Forward pass of the model.
        
        :param inputs: Input can be:
            - str: Text to be tokenized (e.g., "Hello world")
            - torch.Tensor: Token IDs, shape (batch_size, seq_length) or (seq_length,)
        :param smoothing_method: Optional smoothing method to override the default
        :param smoothing_params: Optional smoothing parameters to override the default
        :return: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        :rtype: torch.Tensor
        """
        if isinstance(inputs, str):
            # Handle string input by tokenizing
            tokenized = self.tokenizer(inputs)
            input_ids = tokenized["input_ids"][0]  # Remove batch dimension from tokenizer
        elif isinstance(inputs, torch.Tensor):
            # Handle tensor input
            input_ids = inputs
        else:
            raise TypeError(f"Expected str or torch.Tensor, got {type(inputs)}")
        
        # Ensure proper shape: convert 1D to 2D if needed
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)  # [seq_length] -> [1, seq_length]
        elif input_ids.dim() != 2:
            raise ValueError(f"Expected 1D or 2D tensor, got {input_ids.dim()}D")
        
        return self.forward(input_ids, smoothing_method, smoothing_params)
    
    def forward(self, input_ids: torch.Tensor,
            smoothing_method: Optional[str] = None,
            smoothing_params: Optional[Dict[str, Any]] = None) -> torch.Tensor:
        """
        Main forward pass implementation.
        For text generation, we only calculate probabilities for the last position.
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device

        # Decide method/params for this call
        method = smoothing_method or self.smoothing_method
        params = smoothing_params or {}

        # Build vocab helpers
        vocab_list = sorted(list(self.vocab))
        vocab_size = len(vocab_list)
        vocab_to_idx = {tok_id: i for i, tok_id in enumerate(vocab_list)}

        logits = torch.zeros(batch_size, seq_length, vocab_size, device=device)

        # We only fill the last position (what generation actually uses)
        for batch_idx in range(batch_size):
            sequence = input_ids[batch_idx]
            pos_idx = seq_length - 1

            context_start = max(0, pos_idx - (self.n - 1))
            context = tuple(sequence[context_start:pos_idx].tolist())

            if method == LAPLACE_SMOOTHING:
                # Vectorized Laplace (fast path), alpha from params
                alpha = float(params.get("alpha", DEFAULT_LAPLACE_ALPHA))
                # counts for all candidate next tokens
                ngram_counts = torch.tensor(
                    [self._get_ngram_count(context + (tok_id,)) for tok_id in vocab_list],
                    dtype=torch.float32,
                    device=device
                )
                context_count = float(self._get_ngram_count(context))
                denom = context_count + alpha * vocab_size
                probs = (ngram_counts + alpha) / (denom if denom > 0 else EPSILON)
                logits[batch_idx, pos_idx, :] = torch.log(probs + EPSILON)

            elif method == STUPID_BACKOFF:
                # Backoff path (loop)
                lambda_val = float(params.get("lambda", DEFAULT_BACKOFF_LAMBDA))
                prob_arr = np.empty(vocab_size, dtype=np.float32)
                for i, tok_id in enumerate(vocab_list):
                    prob_arr[i] = self._stupid_backoff(context, tok_id, {"lambda": lambda_val})
                logits[batch_idx, pos_idx, :] = torch.from_numpy(np.log(prob_arr + EPSILON)).to(device)

            elif method is None:
                # No smoothing: raw probabilities (loop)
                prob_arr = np.empty(vocab_size, dtype=np.float32)
                for i, tok_id in enumerate(vocab_list):
                    prob_arr[i] = self.raw_probability(context, tok_id)
                logits[batch_idx, pos_idx, :] = torch.from_numpy(np.log(prob_arr + EPSILON)).to(device)

            else:
                raise ValueError(f"Unknown smoothing method: {method}")

        return logits
    
    def get_probability(self, context: Tuple[int, ...], next_token_id: int, 
                    smoothing_method: Optional[str] = None,
                    smoothing_params: Optional[Dict[str, Any]] = None) -> float:
        """Calculate the probability of a token given its context.
        
        :param context: Tuple of previous token IDs (can be shorter than n-1)
        :type context: Tuple[int, ...]
        :param next_token_id: The token ID to calculate probability for
        :type next_token_id: int
        :return: Probability of the token given the context
        :rtype: float
        """
        method = smoothing_method or self.smoothing_method
        params = smoothing_params or {}

        # if self.smoothing_method == LAPLACE_SMOOTHING:
        #     return self._laplace_smoothing(context, next_token_id)
        # elif self.smoothing_method == STUPID_BACKOFF:
        #     return self._stupid_backoff(context, next_token_id)
        # else:
        #     raise ValueError(f"Unknown smoothing method: {self.smoothing_method}")
        if method == LAPLACE_SMOOTHING:
            return self._laplace_smoothing(context, next_token_id, params)
        elif method == STUPID_BACKOFF:
            return self._stupid_backoff(context, next_token_id, params)
        elif method is None:
            # If no smoothing method is specified, return raw probability
            return self.raw_probability(context, next_token_id)
        else:
            raise ValueError(f"Unknown smoothing method: {method}")
        
    def raw_probability(self, context: Tuple[int, ...], next_token_id: int) -> float:
        """Calculate the raw probability of a token given its context without smoothing.
        This method returns the raw count-based probability without any smoothing applied.
        
        :param context: Tuple of previous token IDs (can be shorter than n-1)
        :type context: Tuple[int, ...]
        :param next_token_id: The token ID to calculate probability for
        :type next_token_id: int
        :return: Raw probability of the token given the context
        :rtype: float
        """
        order = len(context) + 1
        order = min(order, self.n)  # Cap at max n-gram size

        if order == 1:
            numerator = self.unigram_counts.get(next_token_id, 0)
            denominator = sum(self.unigram_counts.values())
        else:
            relevant_context = context[-(order-1):]
            ngram = relevant_context + (next_token_id,)
            ngram_count = self._get_ngram_count(ngram)
            context_count = self._get_ngram_count(relevant_context)
            
            numerator = ngram_count
            denominator = context_count
        
        return numerator / max(denominator, EPSILON) if denominator > 0 else 0.0
    
    def _laplace_smoothing(self, context: Tuple[int, ...], next_token_id: int, params: Dict[str, Any]) -> float:
        """Implement Laplace (additive) smoothing --> implemented with configurable alpha
        
        P(w_n|w_{1:n-1}) = (count(w_{1:n}) + α) / (count(w_{1:n-1}) + α|V|)
        
        :param context: Tuple of previous token IDs
        :type context: Tuple[int, ...]
        :param next_token_id: The token ID to calculate probability for
        :type next_token_id: int
        :return: Smoothed probability
        :rtype: float
        """
        # alpha = self.smoothing_params.get("alpha", DEFAULT_LAPLACE_ALPHA)
        alpha = params.get("alpha", DEFAULT_LAPLACE_ALPHA)
        
        # Get the ngram order (number of tokens in context + 1)
        order = len(context) + 1
        order = min(order, self.n)  # Cap at max n-gram size
        
        if order == 1:
            # Unigram case (no context)
            numerator = self.unigram_counts.get(next_token_id, 0) + alpha
            denominator = sum(self.unigram_counts.values()) + alpha * len(self.vocab)
        else:
            # Use only the relevant part of the context (last n-2 tokens)
            # Create a new context tuple instead of modifying the original
            relevant_context = context[-(order-1):]
            
            # Get counts
            ngram = relevant_context + (next_token_id,)
            ngram_count = self._get_ngram_count(ngram)
            context_count = self._get_ngram_count(relevant_context)
            
            # Calculate probability with Laplace smoothing
            numerator = ngram_count + alpha
            denominator = context_count + alpha * len(self.vocab)
        
        return numerator / max(denominator, EPSILON)
    
    def _stupid_backoff(self, context: Tuple[int, ...], next_token_id: int, params: Dict[str, Any]) -> float:
        """Implement Stupid Backoff smoothing -> implemented with configurable alpha
        
        S(w_n|w_{1:n-1}) = count(w_{1:n})/count(w_{1:n-1})   if count(w_{1:n}) > 0
                          = λ * S(w_n|w_{2:n-1})              otherwise
        
        :param context: Tuple of previous token IDs
        :type context: Tuple[int, ...]
        :param next_token_id: The token ID to calculate probability for
        :type next_token_id: int
        :return: Probability score (not normalized)
        :rtype: float
        """
        # lambda_val = self.smoothing_params.get("lambda", DEFAULT_BACKOFF_LAMBDA)
        lambda_val = params.get("lambda", DEFAULT_BACKOFF_LAMBDA)
        discount_factor = 1.0  # Start with no discount
        
        # Start with full context
        current_context = context
        
        while True:
            # Get the current n-gram order
            order = len(current_context) + 1
            
            if order == 1:
                # Reached unigram case
                unigram_prob = (self.unigram_counts.get(next_token_id, 0) + EPSILON) / max(sum(self.unigram_counts.values()), 1)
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
        elif order > self.n:
            logger.warning(f"Requested n-gram order {order} exceeds model order {self.n}")
            return 0
        
        # For higher order n-grams, use tuple as dictionary key
        current_dict = self.ngram_counts[order-1]
        return current_dict.get(ngram, 0)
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
        elif order > self.n:
            logger.warning(f"Attempted to update n-gram order {order} exceeds model order {self.n}")
            return
        
        # For higher order n-grams, update the corresponding dictionary
        self.ngram_counts[order-1][ngram] += count
    
    def _save(self):
        """Save the model to disk."""
        if not self.trained_model_name:
            raise ValueError("Cannot save model without a trained_model_name")

        # Save model state
        model_dir = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / "ngram_counts.pkl"
        
        with open(model_path, 'wb') as f:
            pickle.dump({
                'ngram_counts': self.ngram_counts,
                'vocab': self.vocab,
                'n': self.n,
                'smoothing_method': self.smoothing_method, # save default smoothing method
                # 'smoothing_params': self.smoothing_params, --> no need to save params, use defaults
                'trained_tokenizer_name': self.trained_tokenizer_name,
                'dataset_name': self.dataset_name
            }, f)

        # Save configuration
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.trained_model_name}.yaml"
        
        config = {
            'model_type': self.model_name,  # Changed from model_name to model_type for consistency
            'trained_model_name': self.trained_model_name,
            'dataset_name': self.dataset_name,  # Use the stored dataset_name
            'n': self.n,
            'smoothing_method': self.smoothing_method,
            'tokenizer_type': self.tokenizer_type,
            'trained_tokenizer_name': self.trained_tokenizer_name,
            'vocab_size': len(self.vocab)
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Model saved to {model_path}")
        logger.info(f"Config saved to {config_path}")

    def _load(self):
        """Load the model from disk."""
        if not self.trained_model_name:
            raise ValueError("Cannot load model without a trained_model_name")

        model_path = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name / "ngram_counts.pkl"
        if not model_path.exists():
            raise FileNotFoundError(f"No model file found at {model_path}")

        with open(model_path, 'rb') as f:
            state = pickle.load(f)
            self.ngram_counts = state['ngram_counts']
            self.vocab = state['vocab']
            self.n = state['n']
            self.smoothing_method = state['smoothing_method']
            # self.smoothing_params = state['smoothing_params'] --> no need to load params, use defaults
            self.trained_tokenizer_name = state['trained_tokenizer_name']
            self.dataset_name = state['dataset_name']

        logger.info(f"Model loaded from {model_path}")

    @classmethod
    def is_available(cls) -> bool:
        """Check if this model class is available.
        
        
        :return: True if the model class is available, False otherwise
        :rtype: bool
        """
        return True

    def get_token_probabilities_for_document(self, tokens: list,
                                            smoothing_method: Optional[str] = None,
                                            smoothing_params: Optional[Dict[str, Any]] = None) -> list:
        """Return a list of probabilities for each token position in the document (ngram logic)."""
        probs = []
        for position in range(1, len(tokens)):
            context_start = max(0, position - (self.n - 1))
            context = tuple(tokens[context_start:position])
            target = tokens[position]
            prob = self.get_probability(context, target, smoothing_method, smoothing_params)
            probs.append(prob)
        return probs

    def score_sentence(self, input_ids: torch.Tensor,
                      smoothing_method: Optional[str] = None,
                      smoothing_params: Optional[Dict[str, Any]] = None) -> float:
        """Score a complete sentence or document.
        
        :param input_ids: Tensor of token IDs
        :type input_ids: torch.Tensor
        :param smoothing_method: Optional smoothing method to override the default
        :param smoothing_params: Optional smoothing parameters to override the default
        :return: Score (negative log likelihood) of the sentence
        :rtype: float
        """
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
            
        if len(input_ids) < self.n:
            return float('inf')  # Not enough context to score
        
        probs = self.get_token_probabilities_for_document(input_ids, smoothing_method, smoothing_params)
        log_probs = np.asarray([np.log(prob + EPSILON) for prob in probs])
        return -np.sum(log_probs)

    @classmethod
    def train(cls, dataset_name: str, tokenizer: Tokenizer, n: int, smoothing_method: Optional[str] = None, max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE):
        """Train the model on the provided dataset.
        
        :param dataset_name: The identifier of the dataset to train on 
        :type dataset_name: str
        :param tokenizer: An instance of the Tokenizer class to use for tokenization
        :type tokenizer: Tokenizer
        :param n: N-gram size (e.g. 2 for bigram, 3 for trigram)
        :type n: int
        :param smoothing_method: Optional method for smoothing probabilities
        :type smoothing_method: Optional[str]
        :param max_vocab_size: Maximum vocabulary size to keep
        :type max_vocab_size: int, optional
        :return: Trained model instance
        :rtype: NgramModel
        """
        # Create a new instance of the model
        model = cls(n=n, tokenizer=tokenizer, smoothing_method=smoothing_method, dataset_name=dataset_name)
        
        logger.info(f"Training {model.n}-gram model on dataset '{dataset_name}'...")
        
        # Store the trained tokenizer name if available
        model.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        # Use the centralized data preparation function
        all_token_ids, vocab_size, vocab = data_preparation(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            model_type="ngram",
            max_vocab_size=max_vocab_size
        )
        
        # Use the tokenizer's vocabulary
        model.vocab = vocab
        
        # Count n-grams using the processed tokens
        for i, token_id in enumerate(all_token_ids):
            # Update unigram count
            model._update_ngram_count((token_id,))
            
            # Update higher-order n-gram counts
            for order in range(2, model.n + 1):
                if i >= order - 1:
                    ngram = tuple(all_token_ids[i-(order-1):i+1])
                    model._update_ngram_count(ngram)
        
        # Generate a trained model name with the requested format
        model.trained_model_name = f"{model.model_name}-{model.n}-{dataset_name}-{model.tokenizer_type}-{len(model.vocab)}"
        
        logger.info(f"Training completed with {model.n}-gram model. Vocabulary size: {len(model.vocab)}")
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
            self.tokenizer = Tokenizer.from_pretrained(self.trained_tokenizer_name)

    def evaluate(self, dataset_name: str, tokenizer: Tokenizer, 
               split: str = 'test', train_ratio: float = 0.8, 
               val_ratio: float = 0.1, seed: int = 42,
               smoothing_method: Optional[str] = None,
               smoothing_params: Optional[Dict[str, Any]] = None) -> Dict[str, float]:
        """Evaluate the n-gram model on a dataset split with optional smoothing parameters.
        
        This overrides the base class method to support optional smoothing parameters.
        """
        from lm_system.dataset import Dataset, get_document_split
        
        dataset = Dataset.get(dataset_name)
        total_log_likelihood = 0.0
        total_tokens = 0
        doc_count = 0
        split_doc_count = 0
        
        logger.info(f"Evaluating {self.model_name} model on dataset '{dataset_name}' (split: {split})...")
        
        for doc_id, document in enumerate(dataset):
            # Check if document belongs to requested split
            doc_split = get_document_split(doc_id, train_ratio, val_ratio, seed)
            
            if doc_split == split:
                split_doc_count += 1
                encoding = tokenizer(document)
                ids = encoding['input_ids'].tolist()
                tokens = ids[0] if isinstance(ids[0], list) else ids
                if len(tokens) < 2:
                    continue
                # Get a list of probabilities for each token position in the document
                probs = self.get_token_probabilities_for_document(tokens, smoothing_method, smoothing_params)
                for prob in probs:
                    if prob > 0:
                        total_log_likelihood += np.log(prob + EPSILON)
                        total_tokens += 1
            
            doc_count += 1
            if doc_count % 1000 == 0:
                logger.info(f"Processed {doc_count} documents, found {split_doc_count} for '{split}' split")
        
        if total_tokens == 0:
            logger.warning(f"No valid tokens found for evaluation in '{split}' split")
            return {"perplexity": float('inf'), "avg_log_likelihood": 0.0, "total_tokens": 0}
            
        avg_log_likelihood = total_log_likelihood / total_tokens
        perplexity = np.exp(-avg_log_likelihood)
        metrics = {
            'perplexity': perplexity,
            'avg_log_likelihood': avg_log_likelihood,
            'total_tokens': total_tokens,
            'documents': split_doc_count
        }
        logger.info(f"Evaluation on {dataset_name} ({split} split): Perplexity = {perplexity:.2f}, Documents = {split_doc_count}")
        return metrics

    @classmethod
    def from_config(cls, config):
        return cls(
            n=config["n"],
            tokenizer_type=config["tokenizer_type"],
            trained_tokenizer_name=config.get("trained_tokenizer_name"),
            smoothing_method=config["smoothing_method"],
            trained_model_name=config.get("trained_model_name"),
            dataset_name=config.get("dataset_name")
        )


 