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
import yaml
from pathlib import Path
from collections import defaultdict
from typing import Dict, Optional, Tuple, Any, List, Iterable
import numpy as np
import torch
import lm_system.settings as cfg
from lm_system.processing.dataset import StreamingDataset
from lm_system.processing.tokenizer import Tokenizer
from lm_system.models.model import Model
from lm_system.models.ngram_mmap import MemoryMappedNgramStorage

# Use centralized logging
logger = cfg.MODULE_LOG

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
        model_type: Name of the model ("ngram")
        n: Size of the n-grams (e.g., 2 for bigram, 3 for trigram)
        tokenizer_name: Name of tokenizer used
    """
    model_type = "ngram"
    capacity_modifier = {
        "n": 110,
        "3": 80,
        "2": 30
    } 
    
    def __init__(
        self,
<<<<<<< HEAD
        model_name: str = None,
        tokenizer_name: str = None,
        n: int = 2,
        storage_type: str = "mmap",  # "mmap" for memory-mapped, "memory" for in-memory
        tokenizer: Optional[Tokenizer] = None,
        smoothing_method: Optional[str] = None,
        smoothing_params: Optional[Dict[str, Any]] = None,
        **kwargs
    ):
        # Handle parameter mismatch from config loading
        if tokenizer_name is None:
            tokenizer_name = kwargs.get("trained_tokenizer_name")

        if tokenizer is not None:
            self.tokenizer = tokenizer
        elif tokenizer_name is not None:
            try:
                self.tokenizer = Tokenizer.from_pretrained(tokenizer_name)
            except (ValueError, FileNotFoundError):
                # For models loaded from path, tokenizer may not exist yet
                # It will be handled in load() or can be set manually
                self.tokenizer = None
        else:
            # Allow tokenizer to be None if model_name is provided (will be loaded from saved model)
            if model_name is None:
                raise ValueError("Either tokenizer or tokenizer_name must be provided")
            else:
                self.tokenizer = None  # Will be loaded in load() or set manually

        self.n = n
        self.model_name = model_name or kwargs.get("trained_model_name")
        self.trained_model_name = self.model_name
        self.storage_type = storage_type
        self.smoothing_method = smoothing_method or kwargs.get("smoothing_method")
        self.smoothing_params = smoothing_params or kwargs.get("smoothing_params", {}) 
        self.storage = None
        
        logger.debug(f"loading n-gram model {self.model_name} with {storage_type} storage")
        
        if self.model_name:
            storage_path = cfg.MODEL_PATH / self.model_type / self.model_name
            if storage_path.exists():
                with open(storage_path / "vocabulary.pkl", 'rb') as f:
                    self.vocab = list(pickle.load(f))
            
                # Initialize storage based on type
                if storage_type == "mmap":
                    capacity = open(storage_path / "capacity.txt").read().strip()
                    self.storage = MemoryMappedNgramStorage(storage_path / "ngrams.mmap", capacity=int(capacity))
                else:  # Load ngrams from pickle format for in-memory models            
                    with open(storage_path / "ngrams.pkl", 'rb') as f:
                        self.ngram_counts = pickle.load(f)
                logger.info(f"Loaded n-gram model {self.model_name}")
            else:
                 # New model initialization (no storage yet)
                 logger.info(f"Initializing new n-gram model {self.model_name}")
                 self.vocab = list(self.tokenizer.vocab) if hasattr(self.tokenizer, 'vocab') else []
                 if storage_type == "memory":
                     self.ngram_counts = [defaultdict(int) for _ in range(n)]
        else:
             # New model initialization (no storage yet)
             logger.info(f"Initializing new n-gram model (unnamed)")
             self.vocab = list(self.tokenizer.vocab) if hasattr(self.tokenizer, 'vocab') else []
             if storage_type == "memory":
                 self.ngram_counts = [defaultdict(int) for _ in range(n)]

    def save(self, path=None):
        """Save the model to disk."""
        if self.model_name is None:
             raise ValueError("Cannot save model without a model_name")

        if path is not None:
            storage_path = Path(path) / self.model_type / self.model_name
        else:
            storage_path = cfg.MODEL_PATH / self.model_type / self.model_name
        
        storage_path.mkdir(parents=True, exist_ok=True)
        
        # Save vocabulary
        with open(storage_path / "vocabulary.pkl", 'wb') as f:
            pickle.dump(list(self.vocab), f)

        # Save storage
        if self.storage_type == "memory":
            with open(storage_path / "ngrams.pkl", 'wb') as f:
                pickle.dump(self.ngram_counts, f)
            logger.info(f"In-memory n-gram model saved to {storage_path}")
        else:
            # MemoryMappedNgramStorage writes to disk automatically, but we might want to copy/flush or save capacity
            if self.storage:
                self.storage.flush()
                with open(storage_path / "capacity.txt", 'w') as f:
                    f.write(str(self.storage.max_entries))
        
        # Save config
        config_path = cfg.MODEL_CONFIG_PATH / f"{self.model_name}.yaml"
        # If saving to custom path, maybe don't save to global config dir? 
        # But existing logic usually saves metadata to the artifact location. 
        # For simplicity, we also ensure config exists in the model dir for portability if needed.
        
        config = {
            'model_type': self.model_type,
            'model_name': self.model_name,
            'trained_model_name': self.model_name,
            'tokenizer_name': self.tokenizer.tokenizer_name if hasattr(self.tokenizer, 'tokenizer_name') else None,
            'n': self.n,
            'storage_type': self.storage_type,
            'smoothing_method': self.smoothing_method,
            'smoothing_params': self.smoothing_params
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)
            
        logger.info(f"Model saved to {storage_path}")

=======
        n: int = 2,
        tokenizer: Optional[Tokenizer] = None,
        tokenizer_type: Optional[str] = None,
        trained_tokenizer_name: Optional[str] = None,
        trained_model_name: Optional[str] = None,
        dataset_name: Optional[str] = None,
        storage_type: str = "mmap",  # "mmap" for memory-mapped, "memory" for in-memory
        smoothing_method: str = "laplace",
        smoothing_params: Optional[Dict[str, Any]] = None
    ):
        # Call parent class __init__ to initialize timer
        super().__init__()
        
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
        self.trained_model_name = trained_model_name
        self.model_name = getattr(tokenizer, 'tokenizer_name', None) or trained_model_name or "ngram"
        self.dataset_name = dataset_name
        self.storage_type = storage_type
        self.smoothing_method = smoothing_method
        self.smoothing_params = smoothing_params or {}

        # Load from disk when loading a pretrained model; otherwise leave ready for training
        storage_path = cfg.MODEL_PATH / self.model_type / self.model_name
        vocab_file = storage_path / "vocabulary.pkl"
        if vocab_file.exists():
            logger.debug(f"loading n-gram model with {storage_type} storage")
            with open(vocab_file, 'rb') as f:
                self.vocab = list(pickle.load(f))
            if storage_type == "mmap":
                capacity = open(storage_path / "capacity.txt").read().strip()
                self.storage = MemoryMappedNgramStorage(storage_path / "ngrams.mmap", capacity=capacity)
            else:
                with open(storage_path / "ngrams.pkl", 'rb') as f:
                    self.ngram_counts = pickle.load(f)
            logger.info(f"Loaded n-gram model {self.model_name}")
        else:
            self.vocab = []
            self.ngram_counts = {} if storage_type != "mmap" else None
            self.storage = None
                        
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        smoothing_method: Optional[str] = None,
        smoothing_params: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        # Handle string input
        if isinstance(input_ids, str):
             if not hasattr(self, 'tokenizer'):
                 raise ValueError("Model has no tokenizer to process string input")
             encoding = self.tokenizer(input_ids)
             # Tokenizer returns dict with 'input_ids', we need the tensor
             # and we want it to be a batch of 1
             ids = encoding['input_ids']
             if isinstance(ids, list):
                 input_ids = torch.tensor([ids])  # Add batch dim
             elif isinstance(ids, torch.Tensor):
                 if ids.ndim == 1:
                    input_ids = ids.unsqueeze(0)
                 else:
                    input_ids = ids
        
        # Handle tensor inputs of various shapes
        if isinstance(input_ids, torch.Tensor):
            if input_ids.ndim == 1:
                input_ids = input_ids.unsqueeze(0)
            elif input_ids.ndim == 3 and input_ids.shape[1] == 1:
                input_ids = input_ids.squeeze(1)
            
        batch_size, seq_length = input_ids.shape
        vocab_size = len(self.vocab)
        # Output shape: (batch_size, seq_length, vocab_size)
        logits = torch.zeros(batch_size, seq_length, vocab_size)

        for batch_idx in range(batch_size):
            sequence = input_ids[batch_idx]
            
            # For each position in the sequence, predict the NEXT token (or current position distribution)
            # Typically forward returns distribution for each position t based on context 0..t-1
            # Or effectively scoring the sequence?
            # If input is [the, quick], output should be dist for pos 0 (given BOS?), dist for pos 1 (given 'the')?
            # Assuming standard causal LM: output[t] is prob of token t+1 given input[...t] 
            # OR output[t] is prob of input[t] given context.
            # Let's assume we want distribution for every position based on available context.
            
            for t in range(seq_length):
                # Context is everything before t.
                # If t=0, context is empty (or implicit BOS if we handled it, but here just empty)
                
                # Limit context to n-1
                context_end = t
                context_start = max(0, context_end - (self.n - 1))
                context = tuple(sequence[context_start:context_end].tolist())
                
                # Calculate probs for ALL vocab words at this position
                # This is super slow for large vocab, but correct for N-gram forward simulation
                
                if smoothing_method == GOOD_TURING:
                    threshold = max(1, int(smoothing_params.get("threshold", DEFAULT_GOOD_TURING_THRESHOLD)))
                    probs = self._good_turing_probs(context, threshold, self.vocab)
                    logits[batch_idx, t, :] = torch.from_numpy(np.log(probs + EPSILON))
                    continue
                
                if smoothing_method == STUPID_BACKOFF:
                    probs = [self._stupid_backoff(context, token_id, params=smoothing_params)
                             for token_id in self.vocab]
                    probs = np.array(probs, dtype=np.float32)
                    logits[batch_idx, t, :] = torch.from_numpy(np.log(probs + EPSILON))
                    continue

                # Use model's default smoothing if not specified
                if smoothing_method is None:
                    smoothing_method = self.smoothing_method or LAPLACE_SMOOTHING
                if smoothing_params is None:
                    smoothing_params = self.smoothing_params or {}
                
                # Laplace / Standard
                alpha = smoothing_params.get("alpha", DEFAULT_LAPLACE_ALPHA) \
                    if smoothing_method == LAPLACE_SMOOTHING else 0
                
                # Vectorized count retrieval would be better but requires storage support
                # Fallback to loop
                ngram_counts = torch.tensor(
                    [self._get_ngram_count(context + (token_id,)) for token_id in self.vocab],
                    dtype=torch.float32
                )
                context_count = float(self._get_ngram_count(context))
                denominator = context_count + alpha * vocab_size
                # Avoid division by zero
                if denominator < EPSILON:
                    # Uniform distribution if context not found
                    probs = torch.ones(vocab_size, dtype=torch.float32) / vocab_size
                else:
                    probs = (ngram_counts + alpha) / denominator + EPSILON
                    # Normalize to avoid inf
                    probs = probs / probs.sum()
                logits[batch_idx, t, :] = torch.log(probs + EPSILON)

        return logits
    
    def get_probability(
        self,
        context: Tuple[int, ...],
        next_token_id: int,
        *,
        smoothing_method: Optional[str] = None,
        smoothing_params: Optional[Dict[str, Any]] = None
    ) -> float:

        if smoothing_method == LAPLACE_SMOOTHING:
            return self._laplace_smoothing(context, next_token_id, params=smoothing_params)
        elif smoothing_method == STUPID_BACKOFF:
            return self._stupid_backoff(context, next_token_id, params=smoothing_params)
        elif smoothing_method == GOOD_TURING:
            threshold = int(smoothing_params.get("threshold", DEFAULT_GOOD_TURING_THRESHOLD))
            vocab_list = sorted(list(self.vocab))
            probs = self._good_turing_probs(context, threshold, vocab_list)
            try:
                idx = vocab_list.index(next_token_id)
            except ValueError:
                # if token somehow not in vocab, give it the minimum prob
                return float(probs.min())
            return float(probs[idx])
        else:
            ngram_count = self._get_ngram_count(tuple(context) + (next_token_id,))
            context_count = self._get_ngram_count(tuple(context))
            return ngram_count / max(context_count, EPSILON)
    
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
        
        if self.storage_type == "memory":
            # Use in-memory dictionaries
            counts = self.ngram_counts[order - 1].get(ngram, 0)
            return counts 
        else:
            # Use memory-mapped storage (includes batch checking)
            return self.storage.get_ngram_count(ngram)

    def _update_ngram_count(self, ngram: Tuple[int, ...], count_change: int = 1):
        """Update the count for an n-gram (used for testing)."""
        if self.storage_type == "memory":
             order = len(ngram)
             self.ngram_counts[order - 1][ngram] += count_change
        else:
             current = self.storage.get_ngram_count(ngram)
             self.storage.store_ngram_count(ngram, current + count_change)

    def set_smoothing(self, method: str, **params):
        """Set the smoothing method and parameters."""
        self.smoothing_method = method
        self.smoothing_params = params

    def get_token_probabilities_for_document(self, tokens: List[int]) -> List[float]:
        """Return a list of probabilities for each token position in the document."""
        probs = []
        for i in range(1, len(tokens)):
             context_start = max(0, i - (self.n - 1))
             context = tuple(tokens[context_start:i])
             token = tokens[i]
             prob = self.get_probability(context, token, smoothing_method=self.smoothing_method, smoothing_params=self.smoothing_params)
             probs.append(prob)
        return probs

    @classmethod
    def from_config(cls, config):
        """Instantiate the model from a config dictionary.
        
        Args:
            config: Configuration dictionary containing model parameters
            
        Returns:
            Ngram model instance created from the configuration
        """
        return cls(
            n=config.get("n", 2),
            tokenizer_name=config.get("trained_tokenizer_name") or config.get("tokenizer_name"),
            storage_type=config.get("storage_type", "mmap"),
            smoothing_method=config.get("smoothing_method"),
            smoothing_params=config.get("smoothing_params", {}),
            model_name=config.get("trained_model_name") or config.get("model_name"),
            **{k: v for k, v in config.items() if k not in ["n", "tokenizer_name", "trained_tokenizer_name", 
                                                             "storage_type", "smoothing_method", "smoothing_params",
                                                             "trained_model_name", "model_name", "model_type"]}
        )

    @classmethod
    def is_available(cls) -> bool:
        """Check if this model class is available.
        
        
        :return: True if the model class is available, False otherwise
        :rtype: bool
        """
        return True

    def score_sentence(self, 
                       input_ids: torch.Tensor, 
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
        
        probs = []
        for position in range(1, len(input_ids)):
            context_start = max(0, position - (self.n - 1))
            context = tuple(input_ids[context_start:position])
            target = input_ids[position]
            prob = self.get_probability(
                context, 
                target, 
                smoothing_method=smoothing_method,
                smoothing_params=smoothing_params)
            probs.append(prob)
        log_probs = np.asarray([np.log(prob + EPSILON) for prob in probs])
        return -np.sum(log_probs)

    @classmethod
    def train(
        cls, 
        dataset_name: str, 
        tokenizer_name: str, 
        n: int,
        storage_type: str = "mmap",
        **kwargs):
        """Train an n-gram model using the streaming dataset pipeline.
        
        Uses StreamingDataset to iterate over token-id sequences per document,
        avoiding any dependency on the old data_preparation helper.
        Truncation and padding are applied to each token sequence before n-gram extraction,
        using n as both truncation and padding length.
        
        :param storage_type: "mmap" for memory-mapped storage, "memory" for in-memory storage
        """
<<<<<<< HEAD
        # Handle tokenizer argument (can be name str or instance)
        if isinstance(tokenizer_name, Tokenizer):
            tokenizer = tokenizer_name
            tokenizer_name = tokenizer.tokenizer_name
        else:
            # Load tokenizer
            tokenizer = Tokenizer.from_pretrained(tokenizer_name)
        
        logger.info(
            f"Training ngram model with\n"
            f"Dataset: {dataset_name}\n"
            f"Tokenizer: {tokenizer_name}\n"
            f"N-gram: {n}\n"
            f"Storage: {storage_type}"
        )

        # Build vocabulary directly from tokenizer (same logic as the former data_preparation helper)
        vocab = tuple(tokenizer.id_to_token.keys())
        vocab_size = len(vocab)
        logger.info(f"Using vocabulary of size {vocab_size}")

        # StreamingDataset yields token-id sequences; padding=n for short docs, no truncation
        token_stream = StreamingDataset(
=======
        # Get process for memory monitoring
        process = psutil.Process(os.getpid())
        
        # Overall training start time
        training_start_time = time.time()
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        logger.info(f"OPTIMIZED TRAINING BENCHMARK STARTED")
        logger.info(f"Dataset: {dataset_name}, N-gram: {n}, Storage: {storage_type}")
        logger.info(f"Initial memory usage: {initial_memory:.1f} MB")
        
        # Create model instance
        model = cls(n=n, tokenizer=tokenizer, dataset_name=dataset_name, storage_type=storage_type,
                   smoothing_method=smoothing_method or "laplace", smoothing_params={})
        model.trained_tokenizer_name = getattr(tokenizer, 'tokenizer_name', None)
        
        # DATA PREPARATION PHASE
        data_prep_start = time.time()
        logger.info(f"Starting data preparation...")
        
        all_token_ids, vocab_size, vocab = data_preparation(
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            split="train",
            truncation=None,
            padding=n,
        )
<<<<<<< HEAD

        # Prepare storage path and model name
        model_name = f"{cls.model_type}-{n}-{dataset_name}-{tokenizer.tokenizer_type}"
        storage_path = cfg.MODEL_PATH / cls.model_type / model_name
        storage_path.mkdir(parents=True, exist_ok=True)

        # Train with selected storage backend
        if storage_type == "mmap":
            cls._train_mmap(cls, n, storage_path, token_stream, vocab_size, tokenizer)
        else:
            cls._train_in_memory(cls, n, storage_path, token_stream, tokenizer)

        # Save vocabulary
        data_path = storage_path / "vocabulary.pkl"
        with open(data_path, 'wb') as f:
            pickle.dump(vocab, f)

        # Save configuration
        config_path = cfg.MODEL_CONFIG_PATH / f"{model_name}.yaml"
        config = {
            'model_type': cls.model_type,
            'model_name': model_name,
            'tokenizer_name': tokenizer_name,
            'dataset_name': dataset_name,
            'n': n,
            'storage_type': storage_type,
        }

        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Model training completed. Model data saved to {data_path}")
        
        # Return a model instance
        return cls(
            model_name=model_name,
            tokenizer_name=tokenizer_name,
            n=n,
            storage_type=storage_type,
            tokenizer=tokenizer,
            **kwargs
        )
 
    def _train_mmap(cls, n, storage_path, token_stream, vocab_size, tokenizer):
=======
        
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
        
        # Avoid division by zero for very fast training
        if total_time > 0:
            logger.info(f"  - Data preparation: {data_prep_time:.2f}s ({data_prep_time/total_time*100:.1f}%)")
            logger.info(f"  - Storage init: {storage_init_time:.2f}s ({storage_init_time/total_time*100:.1f}%)")
            logger.info(f"  - N-gram counting: {counting_time:.2f}s ({counting_time/total_time*100:.1f}%)")
            logger.info(f"  - Model saving: {saving_time:.2f}s ({saving_time/total_time*100:.1f}%)")
        else:
            logger.info(f"  - Data preparation: {data_prep_time:.2f}s")
            logger.info(f"  - Storage init: {storage_init_time:.2f}s")
            logger.info(f"  - N-gram counting: {counting_time:.2f}s")
            logger.info(f"  - Model saving: {saving_time:.2f}s")
        
        logger.info(f"Peak memory usage: {final_memory:.1f} MB (+{final_memory-initial_memory:.1f} MB from start)")
        
        # Calculate processing rate
        final_rate = len(all_token_ids) / counting_time if counting_time > 0 else 0
        logger.info(f"Final processing rate: {final_rate:.0f} tokens/second")
        
        return model

    def _train_mmap(cls, n, storage_path, token_stream, vocab_size):
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
        """ Memory-mapped storage with dynamic capacity"""
        mmap_storage = storage_path / "ngrams.mmap"
        # chunk_size = 1_000_000           # Process 1M tokens at a time

        # Capacity estimation based on google-ngram counts https://research.google/blog/all-our-n-gram-are-belong-to-you/
        capacity = 0
        for i in range(1, int(n + 1)):
            capacity += (vocab_size * cls.capacity_modifier.get(str(n), cls.capacity_modifier["n"]))
        
        logger.info(f"Initializing storage with capacity: {capacity:,} entries")
        logger.info(f"Expected load factor: ~{(vocab_size / capacity * 100):.1f}%")
        
        storage = MemoryMappedNgramStorage(
            mmap_storage,
            capacity=capacity
        )
        
        for tokens in token_stream:
            # Tokens already have truncation and padding applied by StreamingDataset
            text = tokens
            chunk_ngrams = defaultdict(int)

            last_ind = len(text)
            for ind in range(0, last_ind):
                # _update_ngram_count((text[ind],)) # unigram
                for order in range(1, n + 1):
                    if ind + order > last_ind:
                        continue
                    ngram = tuple(text[ind:ind + order])
                    chunk_ngrams[ngram] += 1
         
            # Batch store this chunk's n-grams
            storage.store_ngram_count_batch(chunk_ngrams)
            storage.flush_batch()

        stats = storage.get_stats()
        logger.info(f"Storage statistics:")
        logger.info(f"  - Total entries: {stats['total_entries']:,}")
        logger.info(f"  - Storage utilization: {stats['utilization']*100:.1f}%")
        logger.info(f"  - File size: {stats['file_size_mb']:.1f} MB")
        
        open(storage_path / "capacity.txt", 'w').write(f"{storage.max_entries}")
        
    def _train_in_memory(cls, n: int, storage_path: Path, token_stream: Iterable, tokenizer):
        """ Train the n-gram with in-memory backend (i.e. using dictionaries) 
        TODO: for efficiency, implement with sparse matrix (makes frequencies faster to compute)
        https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_array.html#scipy.sparse.csr_array
        """
        ngram_counts = [defaultdict(int) for _ in range(n)]

        def _update_ngram_count(ngram: Tuple[int, ...]):
            """Update the count for an n-gram with optimized batch processing."""           
            # Update in-memory dictionaries
            order = len(ngram)
            ngram_counts[order - 1][ngram] += 1
        
        # in-memory processing
        for tokens in token_stream:
            # Tokens already have truncation and padding applied by StreamingDataset
            text = tokens
            last_ind = len(text)
            for ind in range(0, last_ind):
                # _update_ngram_count((text[ind],)) # unigram
                for order in range(1, n + 1):
                    if ind + order > last_ind:
                        continue
                    ngram = tuple(text[ind:ind + order])
                    _update_ngram_count(ngram)
                    
        # MODEL SAVING
        ngrams_path = storage_path / "ngrams.pkl"

        with open(ngrams_path, 'wb') as f:
            pickle.dump(ngram_counts, f)

        logger.info(f"In-memory n-gram model saved to {storage_path}")

    @classmethod
    def from_config(cls, config):
        return cls(
            n=config["n"],
            tokenizer_type=config["tokenizer_type"],
            trained_tokenizer_name=config.get("trained_tokenizer_name"),
            smoothing_method=config.get("smoothing_method", "laplace"),
            smoothing_params=config.get("smoothing_params", {}),
            trained_model_name=config.get("trained_model_name"),
            dataset_name=config.get("dataset_name"),
            storage_type=config.get("storage_type", "mmap")
        )


if __name__ == "__main__":
    model = Model.from_pretrained("ngram-2-loremipsum-whitespace")
    input_ids = model.tokenizer("[BOS] Lorem ipsum dolor sit amet, consectetur")['input_ids']
    print(model.forward(input_ids))
