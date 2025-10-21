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
import time
import psutil
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List
import numpy as np
import torch
import time
import psutil
import os
import lm_system.settings as cfg
from lm_system.processing.dataset import Dataset, data_preparation
from lm_system.processing.tokenizer import Tokenizer
from lm_system.models.model import Model
from lm_system.settings import get_logger
from lm_system.models.ngram_mmap import MemoryMappedNgramStorage

# Use centralized logging
logger = get_logger(__name__)

# Constants
LAPLACE_SMOOTHING = "laplace"
STUPID_BACKOFF = "stupid_backoff"
GOOD_TURING = "good_turing"
NO_SMOOTHING = "none"
DEFAULT_LAPLACE_ALPHA = 0.1
DEFAULT_BACKOFF_LAMBDA = 0.4
DEFAULT_GOOD_TURING_THRESHOLD = 5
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
    
    def __init__(
        self,
        n: int = 2,
        tokenizer: Optional[Tokenizer] = None,
        tokenizer_type: Optional[str] = None,
        trained_tokenizer_name: Optional[str] = None,
        smoothing_method: Optional[str] = None,
        trained_model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        storage_type: str = "mmap"  # "mmap" for memory-mapped, "memory" for in-memory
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
        self.storage_type = storage_type 
        
        # Default smoothing params (can be overridden at call time)
        self.smoothing_params: Dict[str, Any] = {}
        if smoothing_method == LAPLACE_SMOOTHING:
            self.smoothing_params = {"alpha": DEFAULT_LAPLACE_ALPHA}
        elif smoothing_method == STUPID_BACKOFF:
            self.smoothing_params = {"lambda": DEFAULT_BACKOFF_LAMBDA}
        elif smoothing_method in (NO_SMOOTHING, None):
            self.smoothing_params = {}
        elif smoothing_method == GOOD_TURING:
            # Good-Turing: uses frequency-of-frequencies up to a threshold
            self.smoothing_params = {"threshold": DEFAULT_GOOD_TURING_THRESHOLD}
        else:
            raise ValueError(f"Unknown smoothing method: {smoothing_method}. "
                                f"Supported methods: {LAPLACE_SMOOTHING}, {STUPID_BACKOFF}, {GOOD_TURING}")
        
        # Initialize storage based on type
        self.vocab = set()
        
        if storage_type == "memory":
            # In-memory storage (traditional dictionaries)
            self.ngram_counts = [defaultdict(int) for _ in range(n)]
            self.unigram_counts = self.ngram_counts[0]
            self.storage = None
        else:
            # Memory-mapped storage
            if self.trained_model_name is not None:
                storage_path = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name / "ngrams.mmap"
                # Use larger default capacity for loading existing models
                self.storage = MemoryMappedNgramStorage(storage_path, max_entries=50_000_000)
            else:
                self.storage = None
            self.ngram_counts = None

        self.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)

        # If trained_model_name is provided, load the trained model data
        if self.trained_model_name is not None:
            try:
                self._load()
            except FileNotFoundError:
                logger.info(f"Model {self.trained_model_name} not found - will be created during training/saving")
    
    def __call__(self, inputs, **forward_kwargs) -> torch.Tensor:
        """Forward pass of the model.
        
        :param inputs: Input can be:
            - str: Text to be tokenized (e.g., "Hello world")
            - torch.Tensor: Token IDs, shape (batch_size, seq_length) or (seq_length,)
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
        
        return self.forward(input_ids, **forward_kwargs)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        smoothing_method: Optional[str] = None,
        smoothing_params: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        effective_method = smoothing_method if smoothing_method is not None else self.smoothing_method
        effective_method_params = dict(self.smoothing_params)
        if smoothing_params:
            effective_method_params.update(smoothing_params)

        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        vocab_list = sorted(list(self.vocab))
        vocab_size = len(vocab_list)
        logits = torch.zeros(batch_size, seq_length, vocab_size, device=device)

        # Compute only the last-step distribution per sequence
        for batch_idx in range(batch_size):
            sequence = input_ids[batch_idx]
            pos_idx = seq_length - 1
            context_start = max(0, pos_idx - (self.n - 1))
            context = tuple(sequence[context_start:pos_idx].tolist())

            if effective_method == LAPLACE_SMOOTHING:
                alpha = effective_method_params.get("alpha", DEFAULT_LAPLACE_ALPHA)
                ngram_counts = torch.tensor(
                    [self._get_ngram_count(context + (token_id,)) for token_id in vocab_list],
                    dtype=torch.float32, device=device
                )
                context_count = float(self._get_ngram_count(context))
                denom = context_count + alpha * vocab_size
                probs = (ngram_counts + alpha) / (denom if denom > 0 else EPSILON)
                logits[batch_idx, pos_idx, :] = torch.log(probs + EPSILON)

            elif effective_method == STUPID_BACKOFF:
                probs = [self._stupid_backoff(context, token_id, params=effective_method_params)
                        for token_id in vocab_list]
                probs = np.array(probs, dtype=np.float32)
                logits[batch_idx, pos_idx, :] = torch.from_numpy(np.log(probs + EPSILON)).to(device)

            elif effective_method == GOOD_TURING:
                threshold = max(1, int(effective_method_params.get("threshold", DEFAULT_GOOD_TURING_THRESHOLD)))
                probs = self._good_turing_probs(context, threshold, vocab_list)
                logits[batch_idx, pos_idx, :] = torch.from_numpy(np.log(probs + EPSILON)).to(device)

            elif effective_method in (NO_SMOOTHING, None):
                ngram_counts = torch.tensor(
                    [self._get_ngram_count(context + (token_id,)) for token_id in vocab_list],
                    dtype=torch.float32, device=device
                )
                context_count = float(self._get_ngram_count(context))
                probs = ngram_counts / (context_count if context_count > 0 else EPSILON)
                logits[batch_idx, pos_idx, :] = torch.log(probs + EPSILON)

            else:
                raise ValueError(f"Unknown smoothing method: {effective_method}")

        return logits
    
    def get_probability(
        self,
        context: Tuple[int, ...],
        next_token_id: int,
        *,
        smoothing_method: Optional[str] = None,
        smoothing_params: Optional[Dict[str, Any]] = None
    ) -> float:
        effective_method = smoothing_method if smoothing_method is not None else self.smoothing_method
        effective_params = dict(self.smoothing_params)
        if smoothing_params:
            effective_params.update(smoothing_params)

        if effective_method == LAPLACE_SMOOTHING:
            return self._laplace_smoothing(context, next_token_id, params=effective_params)
        elif effective_method == STUPID_BACKOFF:
            return self._stupid_backoff(context, next_token_id, params=effective_params)
        elif effective_method == GOOD_TURING:
            threshold = int(effective_params.get("threshold", DEFAULT_GOOD_TURING_THRESHOLD))
            vocab_list = sorted(list(self.vocab))
            probs = self._good_turing_probs(context, threshold, vocab_list)
            try:
                idx = vocab_list.index(next_token_id)
            except ValueError:
                # if token somehow not in vocab, give it the minimum prob
                return float(probs.min())
            return float(probs[idx])
        elif effective_method in (NO_SMOOTHING, None):
            ngram_count = self._get_ngram_count(tuple(context) + (next_token_id,))
            context_count = self._get_ngram_count(tuple(context))
            return ngram_count / max(context_count, EPSILON)
        else:
            raise ValueError(f"Unknown smoothing method: {effective_method}")
    
    def _laplace_smoothing(self, context: Tuple[int, ...], next_token_id: int, *, params: Optional[Dict[str, Any]] = None) -> float:
        """Implement Laplace (additive) smoothing.
        
        P(w_n|w_{1:n-1}) = (count(w_{1:n}) + α) / (count(w_{1:n-1}) + α|V|)
        
        :param context: Tuple of previous token IDs
        :type context: Tuple[int, ...]
        :param next_token_id: The token ID to calculate probability for
        :type next_token_id: int
        :return: Smoothed probability
        :rtype: float
        """
        alpha = (params or {}).get("alpha", DEFAULT_LAPLACE_ALPHA)
        
        # Get the ngram order (number of tokens in context + 1)
        order = len(context) + 1
        order = min(order, self.n) 
        
        if order == 1:
            # Unigram case (no context)
            if self.storage_type == "memory":
                numerator = self.unigram_counts.get(next_token_id, 0) + alpha
                denominator = sum(self.unigram_counts.values()) + alpha * len(self.vocab)
            else:
                # For memory-mapped storage
                numerator = self._get_ngram_count((next_token_id,)) + alpha
                total_unigrams = sum(self._get_ngram_count((token_id,)) for token_id in self.vocab)
                denominator = total_unigrams + alpha * len(self.vocab)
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
    
    def _stupid_backoff(self, context: Tuple[int, ...], next_token_id: int, *, params: Optional[Dict[str, Any]] = None) -> float:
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
        lambda_val = (params or {}).get("lambda", DEFAULT_BACKOFF_LAMBDA)
        discount_factor = 1.0  # Start with no discount
        
        # Start with full context
        current_context = context
        
        while True:
            # Get the current n-gram order
            order = len(current_context) + 1
            
            if order == 1:
                # Reached unigram case
                if self.storage_type == "memory":
                    unigram_prob = (self.unigram_counts.get(next_token_id, 0) + EPSILON) / max(sum(self.unigram_counts.values()), 1)
                else:
                    # For memory-mapped storage
                    unigram_count = self._get_ngram_count((next_token_id,))
                    total_unigrams = sum(self._get_ngram_count((token_id,)) for token_id in self.vocab)
                    unigram_prob = (unigram_count + EPSILON) / max(total_unigrams, 1)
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

    def _good_turing_probs(self, context: Tuple[int, ...], threshold: int, vocab_list: List[int]) -> np.ndarray:
        """
        Compute Good-Turing P(next_token | context) over the whole vocabulary.

        c* = (c+1) * N_{c+1} / N_c, for 1 <= c < threshold (when N_c and N_{c+1} > 0)
        For c >= threshold, use MLE (c/N).
        For c == 0, assign total unseen mass N1/N uniformly across unseen types.
        """
        counts = np.array([self._get_ngram_count(context + (tid,)) for tid in vocab_list], dtype=np.int64)
        N = counts.sum()
        V = len(vocab_list)

        # If context unseen, fall back to uniform
        if N == 0:
            return (np.ones(V, dtype=np.float32) / float(V))

        uniq, freq = np.unique(counts, return_counts=True)  # includes 0
        Nc = {int(c): int(n) for c, n in zip(uniq.tolist(), freq.tolist())}
        N0 = Nc.get(0, 0)
        N1 = Nc.get(1, 0)

        p0_total = (N1 / N) if N > 0 else 0.0
        p_unseen_each = (p0_total / N0) if N0 > 0 else 0.0

        probs = np.empty(V, dtype=np.float64)
        for i, c in enumerate(counts):
            if c == 0:
                probs[i] = p_unseen_each
            elif c < threshold:
                Nc_c = Nc.get(int(c), 0)
                Nc_cp1 = Nc.get(int(c + 1), 0)
                if Nc_c > 0 and Nc_cp1 > 0:
                    c_star = (c + 1.0) * (Nc_cp1 / Nc_c)
                    probs[i] = c_star / N
                else:
                    probs[i] = c / N
            else:
                probs[i] = c / N

        s = probs.sum()
        if s > 0:
            probs /= s
        else:
            probs[:] = 1.0 / V
        return probs.astype(np.float32)
        
    def _get_ngram_count(self, ngram: Tuple[int, ...]) -> int:
        """Get the count for an n-gram with optimized batch handling."""
        order = len(ngram)
        
        if order == 0:
            if self.storage_type == "memory":
                return sum(self.unigram_counts.values())
            else:
                # For memory-mapped, sum all unigrams (with batch consideration)
                total_count = 0
                for token_id in self.vocab:
                    total_count += self.storage.get_ngram_count((token_id,))
                return total_count
        elif order > self.n:
            logger.warning(f"Requested n-gram order {order} exceeds model order {self.n}")
            return 0
        
        if self.storage_type == "memory":
            # Use in-memory dictionaries
            if order == 1:
                return self.unigram_counts.get(ngram[0], 0)
            else:
                return self.ngram_counts[order-1].get(ngram, 0)
        else:
            # Use memory-mapped storage (includes batch checking)
            return self.storage.get_ngram_count(ngram)
    
    def _update_ngram_count(self, ngram: Tuple[int, ...], count: int = 1):
        """Update the count for an n-gram with optimized batch processing."""
        order = len(ngram)
        
        if order == 0:
            return
        elif order > self.n:
            logger.warning(f"Attempted to update n-gram order {order} exceeds model order {self.n}")
            return
        
        if self.storage_type == "memory":
            # Update in-memory dictionaries
            if order == 1:
                self.unigram_counts[ngram[0]] += count
            else:
                self.ngram_counts[order-1][ngram] += count
        else:
            # Update memory-mapped storage (uses batching internally)
            self.storage.store_ngram_count(ngram, count)
    
    def _save(self):
        """Save model metadata to disk with optimized flushing."""
        if not self.trained_model_name:
            raise ValueError("Cannot save model without a trained_model_name")

        # Ensure all batched operations are flushed before saving metadata
        if self.storage:
            self.storage.flush()

        # Save metadata (not n-gram counts - those are already in memory-mapped file)
        model_dir = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        metadata_path = model_dir / "metadata.pkl"
        with open(metadata_path, 'wb') as f:
            pickle.dump({
                'vocab': self.vocab,
                'n': self.n,
                'smoothing_method': self.smoothing_method,
                'smoothing_params': self.smoothing_params,
                'trained_tokenizer_name': self.trained_tokenizer_name,
                'dataset_name': self.dataset_name,
                'storage_type': self.storage_type
            }, f)

        # Save configuration
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.trained_model_name}.yaml"
        
        config = {
            'model_type': self.model_name,
            'trained_model_name': self.trained_model_name,
            'dataset_name': self.dataset_name,
            'n': self.n,
            'smoothing_method': self.smoothing_method,
            'tokenizer_type': self.tokenizer_type,
            'trained_tokenizer_name': self.trained_tokenizer_name,
            'vocab_size': len(self.vocab),
            'storage_type': self.storage_type
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Model metadata saved to {metadata_path}")
        logger.info(f"Config saved to {config_path}")
        
        # Get final storage statistics
        if self.storage:
            stats = self.storage.get_stats()
            logger.info(f"Final storage utilization: {stats['utilization']*100:.1f}%")
            logger.info(f"Total n-grams stored: {stats['total_entries']:,}")
        
    def _load(self):
        """Load model metadata from disk."""
        if not self.trained_model_name:
            raise ValueError("Cannot load model without a trained_model_name")

        # First try to load metadata.pkl (new format)
        model_path = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name / "metadata.pkl"
        
        if model_path.exists():
            # Load from new metadata file
            with open(model_path, 'rb') as f:
                state = pickle.load(f)
                self.vocab = state['vocab']
                self.n = state['n']
                self.smoothing_method = state.get('smoothing_method')  # may be None
                self.smoothing_params = state.get('smoothing_params', {})
                self.trained_tokenizer_name = state['trained_tokenizer_name']
                self.dataset_name = state['dataset_name']
            logger.info(f"Model metadata loaded from {model_path}")
        else:
            # Try to load from old pickle format for in-memory models
            old_model_path = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name / "ngram_counts.pkl"
            if old_model_path.exists():
                logger.info("Loading from in-memory pickle format...")
                with open(old_model_path, 'rb') as f:
                    state = pickle.load(f)
                    self.vocab = state['vocab']
                    self.n = state['n']
                    self.smoothing_method = state['smoothing_method']
                    self.smoothing_params = state['smoothing_params']
                    self.trained_tokenizer_name = state['trained_tokenizer_name']
                    self.dataset_name = state['dataset_name']
                    
                    # Load the n-gram counts for in-memory models
                    if self.storage_type == "memory":
                        self.ngram_counts = state['ngram_counts']
                        self.unigram_counts = self.ngram_counts[0]
            else:
                raise FileNotFoundError(f"No model file found at {model_path} or {old_model_path}")

            
    def _save_memory_format(self):
        """Save in-memory model using pickle format."""
        if not self.trained_model_name:
            raise ValueError("Cannot save model without a trained_model_name")

        model_dir = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save as pickle (like old format)
        model_path = model_dir / "ngram_counts.pkl"
        with open(model_path, 'wb') as f:
            pickle.dump({
                'ngram_counts': self.ngram_counts,
                'vocab': self.vocab,
                'n': self.n,
                'smoothing_method': self.smoothing_method,
                'smoothing_params': self.smoothing_params,
                'trained_tokenizer_name': self.trained_tokenizer_name,
                'dataset_name': self.dataset_name,
                'storage_type': self.storage_type
            }, f)

        # Save configuration
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.trained_model_name}.yaml"
        
        config = {
            'model_type': self.model_name,
            'trained_model_name': self.trained_model_name,
            'dataset_name': self.dataset_name,
            'n': self.n,
            'smoothing_method': self.smoothing_method,
            'tokenizer_type': self.tokenizer_type,
            'trained_tokenizer_name': self.trained_tokenizer_name,
            'vocab_size': len(self.vocab),
            'storage_type': self.storage_type
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"In-memory model saved to {model_path}")
        logger.info(f"Config saved to {config_path}")

    def set_smoothing(self, method: Optional[str], **params: Any) -> None:
        """Set the smoothing method and parameters for the model.
        
        :param method: Smoothing method ("laplace", "stupid_backoff", "none", or "good_turing")
        :type method: Optional[str]
        :param params: Additional parameters for the smoothing method
        :type params: Any
        """
        if method in (NO_SMOOTHING, None):
            self.smoothing_method = None
            self.smoothing_params = {}
            return
        if method == LAPLACE_SMOOTHING:
            self.smoothing_method = method
            self.smoothing_params = {"alpha": params.get("alpha", DEFAULT_LAPLACE_ALPHA)}
            return
        if method == STUPID_BACKOFF:
            self.smoothing_method = method
            self.smoothing_params = {"lambda": params.get("lambda", DEFAULT_BACKOFF_LAMBDA)}
            return
        if method == GOOD_TURING:
            self.smoothing_method = method
            self.smoothing_params = {"threshold": params.get("threshold", DEFAULT_GOOD_TURING_THRESHOLD)}
            return
        raise ValueError(f"Unknown smoothing method: {method}. Supported methods: {LAPLACE_SMOOTHING}, {STUPID_BACKOFF}, {GOOD_TURING}")
    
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
            prob = self.get_probability(context, target, 
                                      smoothing_method=smoothing_method,
                                      smoothing_params=smoothing_params)
            probs.append(prob)
        return probs

    def score_sentence(self, input_ids: torch.Tensor, 
                      smoothing_method: Optional[str] = None,
                      smoothing_params: Optional[Dict[str, Any]] = None) -> float:
        """Score a complete sentence or document.
        
        :param input_ids: Tensor of token IDs
        :type input_ids: torch.Tensor
        :param smoothing_method: Optional smoothing method to use
        :type smoothing_method: Optional[str]
        :param smoothing_params: Optional smoothing parameters
        :type smoothing_params: Optional[Dict[str, Any]]
        :return: Score (negative log likelihood) of the sentence
        :rtype: float
        """
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
            
        if len(input_ids) < self.n:
            return float('inf')  # Not enough context to score
        
        # Use provided smoothing parameters or fall back to model defaults
        effective_method = smoothing_method if smoothing_method is not None else self.smoothing_method
        effective_params = dict(self.smoothing_params)
        if smoothing_params:
            effective_params.update(smoothing_params)
        
        probs = self.get_token_probabilities_for_document(input_ids, 
                                                        smoothing_method=effective_method,
                                                        smoothing_params=effective_params)
        log_probs = np.asarray([np.log(prob + EPSILON) for prob in probs])
        return -np.sum(log_probs)

    
    
    @classmethod
    def train(cls, dataset_name: str, tokenizer: Tokenizer, n: int, smoothing_method: Optional[str] = None, 
          max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE, storage_type: str = "mmap"):
        """Optimized training method with improved performance for large datasets.
        
        :param storage_type: "mmap" for memory-mapped storage, "memory" for in-memory storage
        """
        
        # Get process for memory monitoring
        process = psutil.Process(os.getpid())
        
        # Overall training start time
        training_start_time = time.time()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        logger.info(f"OPTIMIZED TRAINING BENCHMARK STARTED")
        logger.info(f"Dataset: {dataset_name}, N-gram: {n}, Storage: {storage_type}")
        logger.info(f"Initial memory usage: {initial_memory:.1f} MB")
        
        # Create model instance
        model = cls(n=n, tokenizer=tokenizer, smoothing_method=smoothing_method, 
                    dataset_name=dataset_name, storage_type=storage_type)
        model.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        # DATA PREPARATION PHASE
        data_prep_start = time.time()
        logger.info(f"Starting data preparation...")
        
        all_token_ids, vocab_size, vocab = data_preparation(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            model_type="ngram",
            max_vocab_size=max_vocab_size
        )
        
        data_prep_time = time.time() - data_prep_start
        data_prep_memory = process.memory_info().rss / 1024 / 1024
        logger.info(f"Data preparation completed in {data_prep_time:.2f} seconds")
        logger.info(f"Memory after data prep: {data_prep_memory:.1f} MB (+{data_prep_memory-initial_memory:.1f} MB)")
        logger.info(f"Total tokens: {len(all_token_ids):,}, Vocabulary size: {len(vocab):,}")
        
        model.vocab = vocab
        
        # STORAGE INITIALIZATION PHASE
        storage_init_start = time.time()
        sm_name = smoothing_method if smoothing_method is not None else NO_SMOOTHING
        model.trained_model_name = f"{model.model_name}-{model.n}-{dataset_name}-{model.tokenizer_type}-{sm_name}-{len(model.vocab)}-{storage_type}"
        
        if storage_type == "mmap":
            # Optimized memory-mapped storage with dynamic capacity
            storage_path = Path(cfg.MODEL_PATH) / model.model_name / model.trained_model_name / "ngrams.mmap"
            
            # Calculate optimal capacity based on dataset size and n-gram order
            estimated_ngrams = len(all_token_ids) * model.n  # Rough estimate
            
            # Dataset-specific optimizations
            if dataset_name == "gutenberg":
                capacity = 200_000_000  # 200M entries for gutenberg
            elif len(all_token_ids) > 100_000_000:  # >100M tokens
                capacity = max(50_000_000, estimated_ngrams // 3)  # Conservative load factor
            elif len(all_token_ids) > 10_000_000:   # >10M tokens
                capacity = max(10_000_000, estimated_ngrams // 2)  # 50% load factor
            else:
                capacity = max(1_000_000, estimated_ngrams)        # 100% load factor for small datasets
            
            logger.info(f"Initializing storage with capacity: {capacity:,} entries")
            logger.info(f"Expected load factor: ~{(estimated_ngrams / capacity * 100):.1f}%")
            
            model.storage = MemoryMappedNgramStorage(
                storage_path, 
                max_entries=capacity,
                dataset_size_hint=len(all_token_ids)
            )
            model.ngram_counts = None
        else:
            # In-memory storage (traditional dictionaries)
            model.ngram_counts = [defaultdict(int) for _ in range(n)]
            model.unigram_counts = model.ngram_counts[0]
            model.storage = None
        
        storage_init_time = time.time() - storage_init_start
        storage_init_memory = process.memory_info().rss / 1024 / 1024
        logger.info(f"Storage initialization completed in {storage_init_time:.2f} seconds")
        logger.info(f"Memory after storage init: {storage_init_memory:.1f} MB")
        
        # OPTIMIZED N-GRAM COUNTING PHASE
        counting_start = time.time()
        logger.info(f"Starting optimized n-gram counting for {len(all_token_ids):,} tokens...")
        
        # Progress tracking with reduced frequency for large datasets
        if len(all_token_ids) > 50_000_000:  # >50M tokens
            progress_interval = 1_000_000    # Report every 1M tokens
        elif len(all_token_ids) > 5_000_000:  # >5M tokens  
            progress_interval = 500_000      # Report every 500K tokens
        else:
            progress_interval = 100_000      # Report every 100K tokens
        
        # Batch processing for memory-mapped storage
        if storage_type == "mmap":
            # Process in chunks for better cache locality and reduced overhead
            chunk_size = 1_000_000  # Process 1M tokens at a time
            
            for chunk_start in range(0, len(all_token_ids), chunk_size):
                chunk_end = min(chunk_start + chunk_size, len(all_token_ids))
                chunk_tokens = all_token_ids[chunk_start:chunk_end]
                
                # Collect all n-grams for this chunk
                chunk_ngrams = defaultdict(int)
                
                for i, token_id in enumerate(chunk_tokens):
                    absolute_pos = chunk_start + i
                    
                    # Progress logging with reduced frequency
                    if absolute_pos % progress_interval == 0 and absolute_pos > 0:
                        current_memory = process.memory_info().rss / 1024 / 1024
                        elapsed = time.time() - counting_start
                        rate = absolute_pos / elapsed if elapsed > 0 else 0
                        logger.info(f"Processed {absolute_pos:,}/{len(all_token_ids):,} tokens ({rate:.0f} tok/sec), Memory: {current_memory:.1f} MB")
                    
                    # Collect unigram
                    chunk_ngrams[(token_id,)] += 1
                    
                    # Collect higher-order n-grams
                    for order in range(2, model.n + 1):
                        if absolute_pos >= order - 1:
                            ngram = tuple(all_token_ids[absolute_pos-(order-1):absolute_pos+1])
                            chunk_ngrams[ngram] += 1
                
                # Batch store this chunk's n-grams
                model.storage.store_ngram_count_batch(chunk_ngrams)
                
                # Periodic flush to avoid memory buildup
                if (chunk_start // chunk_size) % 10 == 0:  # Flush every 10 chunks
                    model.storage.flush_batch()
            
            # Final flush
            model.storage.flush_batch()
            
        else:
            # Original in-memory processing (already optimized)
            for i, token_id in enumerate(all_token_ids):
                # Progress logging with reduced frequency
                if i % progress_interval == 0 and i > 0:
                    current_memory = process.memory_info().rss / 1024 / 1024
                    elapsed = time.time() - counting_start
                    rate = i / elapsed if elapsed > 0 else 0
                    logger.info(f"Processed {i:,}/{len(all_token_ids):,} tokens ({rate:.0f} tok/sec), Memory: {current_memory:.1f} MB")
                
                # Update unigram count
                model._update_ngram_count((token_id,))
                
                # Update higher-order n-gram counts
                for order in range(2, model.n + 1):
                    if i >= order - 1:
                        ngram = tuple(all_token_ids[i-(order-1):i+1])
                        model._update_ngram_count(ngram)
        
        counting_time = time.time() - counting_start
        counting_memory = process.memory_info().rss / 1024 / 1024
        logger.info(f"N-gram counting completed in {counting_time:.2f} seconds")
        logger.info(f"Memory after counting: {counting_memory:.1f} MB")
        
        # Get final statistics
        if storage_type == "mmap":
            stats = model.storage.get_stats()
            logger.info(f"Storage statistics:")
            logger.info(f"  - Total entries: {stats['total_entries']:,}")
            logger.info(f"  - Storage utilization: {stats['utilization']*100:.1f}%")
            logger.info(f"  - File size: {stats['file_size_mb']:.1f} MB")
        
        # MODEL SAVING PHASE
        saving_start = time.time()
        if storage_type == "mmap":
            model._save()
        else:
            model._save_memory_format()
        
        saving_time = time.time() - saving_start
        final_memory = process.memory_info().rss / 1024 / 1024
        
        # FINAL TIMING REPORT
        total_time = time.time() - training_start_time
        logger.info(f"Model saving completed in {saving_time:.2f} seconds")
        logger.info(f"OPTIMIZED TRAINING BENCHMARK COMPLETE")
        logger.info(f"Total training time: {total_time:.2f} seconds")
        logger.info(f"  - Data preparation: {data_prep_time:.2f}s ({data_prep_time/total_time*100:.1f}%)")
        logger.info(f"  - Storage init: {storage_init_time:.2f}s ({storage_init_time/total_time*100:.1f}%)")
        logger.info(f"  - N-gram counting: {counting_time:.2f}s ({counting_time/total_time*100:.1f}%)")
        logger.info(f"  - Model saving: {saving_time:.2f}s ({saving_time/total_time*100:.1f}%)")
        logger.info(f"Peak memory usage: {final_memory:.1f} MB (+{final_memory-initial_memory:.1f} MB from start)")
        
        # Calculate processing rate
        final_rate = len(all_token_ids) / counting_time if counting_time > 0 else 0
        logger.info(f"Final processing rate: {final_rate:.0f} tokens/second")
        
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

    @classmethod
    def from_config(cls, config):
        return cls(
            n=config["n"],
            tokenizer_type=config["tokenizer_type"],
            trained_tokenizer_name=config.get("trained_tokenizer_name"),
            smoothing_method=config.get("smoothing_method"),  # may be None
            trained_model_name=config.get("trained_model_name"),
            dataset_name=config.get("dataset_name"),
            storage_type=config.get("storage_type", "mmap")  # Default to mmap if not specified
        )
 