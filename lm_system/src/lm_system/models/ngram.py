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
import time
import psutil
import os
import lm_system.settings as cfg
from lm_system.dataset import Dataset, data_preparation
from lm_system.tokenizer import Tokenizer
from lm_system.models.model import Model
from lm_system.settings import get_logger
from lm_system.memory_mapped_ngram_storage import MemoryMappedNgramStorage

# Use centralized logging
logger = get_logger(__name__)

# Constants
LAPLACE_SMOOTHING = "laplace"
STUPID_BACKOFF = "stupid_backoff"
DEFAULT_LAPLACE_ALPHA = 0.1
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
    
    def __init__(
        self,
        n: int = 2,
        tokenizer: Optional[Tokenizer] = None,
        tokenizer_type: Optional[str] = None,
        trained_tokenizer_name: Optional[str] = None,
        smoothing_method: str = "laplace",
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
        if smoothing_method == LAPLACE_SMOOTHING:
            self.smoothing_params = {"alpha": DEFAULT_LAPLACE_ALPHA}
        elif smoothing_method == STUPID_BACKOFF:
            self.smoothing_params = {"lambda": DEFAULT_BACKOFF_LAMBDA}
        else:
            raise ValueError(f"Unknown smoothing method: {smoothing_method}. "
                                f"Supported methods: {LAPLACE_SMOOTHING}, {STUPID_BACKOFF}")
        # Initialize data structures for counts
        # self.ngram_counts = [defaultdict(int) for _ in range(n)]
        # self.unigram_counts = self.ngram_counts[0]
        # self.vocab = set()
        # Initialize data structures for counts
        self.vocab = set()

        # Initialize memory-mapped storage if we have a trained model name
        if self.trained_model_name is not None:
            storage_path = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name / "ngrams.mmap"
            self.storage = MemoryMappedNgramStorage(storage_path, max_entries=10_000_000)
        else:
            # For models being created fresh, we'll initialize storage later during training
            self.storage = None
        self.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)

        # If trained_model_name is provided, load the trained model data
        if self.trained_model_name is not None:
            try:
                self._load()
            except FileNotFoundError:
                # Model doesn't exist yet - this is fine for new models being trained
                logger.info(f"Model {self.trained_model_name} not found - will be created during training/saving")
    
    def __call__(self, inputs) -> torch.Tensor:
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
        
        return self.forward(input_ids)
    
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Main forward pass implementation (vectorized for Laplace, loop for Stupid Backoff).
        For text generation, we only calculate probabilities for the last position.
        :param input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
        :type input_ids: torch.Tensor
        :return: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        :rtype: torch.Tensor
        """
        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        vocab_list = sorted(list(self.vocab))
        vocab_size = len(vocab_list)
        logits = torch.zeros(batch_size, seq_length, vocab_size, device=device)

        if self.smoothing_method == LAPLACE_SMOOTHING:
            alpha = self.smoothing_params.get("alpha", DEFAULT_LAPLACE_ALPHA)
            for batch_idx in range(batch_size):
                sequence = input_ids[batch_idx]
                pos_idx = seq_length - 1
                context_start = max(0, pos_idx - (self.n - 1))
                context = tuple(sequence[context_start:pos_idx].tolist())
                ngram_counts = torch.tensor([
                    self._get_ngram_count(context + (token_id,))
                    for token_id in vocab_list
                ], dtype=torch.float32, device=device)
                context_count = float(self._get_ngram_count(context))
                denom = context_count + alpha * vocab_size
                probs = (ngram_counts + alpha) / (denom if denom > 0 else EPSILON)
                logits[batch_idx, pos_idx, :] = torch.log(probs + EPSILON)
        elif self.smoothing_method == STUPID_BACKOFF:
            for batch_idx in range(batch_size):
                sequence = input_ids[batch_idx]
                pos_idx = seq_length - 1
                context_start = max(0, pos_idx - (self.n - 1))
                context = tuple(sequence[context_start:pos_idx].tolist())
                probs = [self._stupid_backoff(context, token_id) for token_id in vocab_list]
                probs = np.array(probs, dtype=np.float32)
                logits[batch_idx, pos_idx, :] = torch.from_numpy(np.log(probs + EPSILON)).to(device)
        else:
            raise ValueError(f"Unknown smoothing method: {self.smoothing_method}")

        return logits
    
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
        """Get the count for an n-gram."""
        order = len(ngram)
        
        if order == 0:
            # For total token count, we need to sum all unigrams
            # This is expensive, so we might want to store this separately
            total_count = 0
            for token_id in self.vocab:
                total_count += self.storage.get_ngram_count((token_id,))
            return total_count
        elif order > self.n:
            logger.warning(f"Requested n-gram order {order} exceeds model order {self.n}")
            return 0
        
        # Get count from memory-mapped storage
        return self.storage.get_ngram_count(ngram)
    
    def _update_ngram_count(self, ngram: Tuple[int, ...], count: int = 1):
        """Update the count for an n-gram."""
        order = len(ngram)
        
        if order == 0:
            return  # Nothing to update
        elif order > self.n:
            logger.warning(f"Attempted to update n-gram order {order} exceeds model order {self.n}")
            return
        
        # Get current count from memory-mapped storage and add to it
        current_count = self.storage.get_ngram_count(ngram)
        new_count = current_count + count
        self.storage.store_ngram_count(ngram, new_count)
    
    def _save(self):
        """Save model metadata to disk. N-gram counts are automatically saved via memory mapping."""
        if not self.trained_model_name:
            raise ValueError("Cannot save model without a trained_model_name")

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
                'dataset_name': self.dataset_name
            }, f)

        # Ensure memory-mapped data is flushed to disk
        if self.storage:
            self.storage.flush()

        # Save configuration (keep existing config saving code)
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
            'vocab_size': len(self.vocab)
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Model metadata saved to {metadata_path}")
        logger.info(f"Config saved to {config_path}")
        
    def _load(self):
        """Load model metadata from disk. N-gram counts are already loaded via memory mapping."""
        if not self.trained_model_name:
            raise ValueError("Cannot load model without a trained_model_name")

        # Load metadata from pickle (we still need vocab, smoothing_params, etc.)
        model_path = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name / "metadata.pkl"
        
        if model_path.exists():
            # Load from new metadata file
            with open(model_path, 'rb') as f:
                state = pickle.load(f)
                self.vocab = state['vocab']
                self.n = state['n']
                self.smoothing_method = state['smoothing_method']
                self.smoothing_params = state['smoothing_params']
                self.trained_tokenizer_name = state['trained_tokenizer_name']
                self.dataset_name = state['dataset_name']
            logger.info(f"Model metadata loaded from {model_path}")
        else:
            # Try to load from old pickle format for backward compatibility
            old_model_path = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name / "ngram_counts.pkl"
            if old_model_path.exists():
                logger.info("Loading from legacy pickle format...")
                self._load_from_legacy_format(old_model_path)
            else:
                raise FileNotFoundError(f"No model file found at {model_path} or {old_model_path}")

    @classmethod
    def is_available(cls) -> bool:
        """Check if this model class is available.
        
        
        :return: True if the model class is available, False otherwise
        :rtype: bool
        """
        return True

    def get_token_probabilities_for_document(self, tokens: list) -> list:
        """Return a list of probabilities for each token position in the document (ngram logic)."""
        probs = []
        for position in range(1, len(tokens)):
            context_start = max(0, position - (self.n - 1))
            context = tuple(tokens[context_start:position])
            target = tokens[position]
            prob = self.get_probability(context, target)
            probs.append(prob)
        return probs

    def score_sentence(self, input_ids: torch.Tensor) -> float:
        """Score a complete sentence or document.
        
        :param input_ids: Tensor of token IDs
        :type input_ids: torch.Tensor
        :return: Score (negative log likelihood) of the sentence
        :rtype: float
        """
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
            
        if len(input_ids) < self.n:
            return float('inf')  # Not enough context to score
        
        probs = self.get_token_probabilities_for_document(input_ids)
        log_probs = np.asarray([np.log(prob + EPSILON) for prob in probs])
        return -np.sum(log_probs)

    # @classmethod
    # def train(cls, dataset_name: str, tokenizer: Tokenizer, n: int, smoothing_method: str = "laplace", max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE):
    #     """Train the model on the provided dataset.
        
    #     :param dataset_name: The identifier of the dataset to train on 
    #     :type dataset_name: str
    #     :param tokenizer: An instance of the Tokenizer class to use for tokenization
    #     :type tokenizer: Tokenizer
    #     :param n: N-gram size (e.g. 2 for bigram, 3 for trigram)
    #     :type n: int
    #     :param smoothing_method: Method for smoothing probabilities
    #     :type smoothing_method: str
    #     :param max_vocab_size: Maximum vocabulary size to keep
    #     :type max_vocab_size: int, optional
    #     :return: Trained model instance
    #     :rtype: NgramModel
    #     """
    #     # Create a new instance of the model
    #     model = cls(n=n, tokenizer=tokenizer, smoothing_method=smoothing_method, dataset_name=dataset_name)
        
    #     logger.info(f"Training {model.n}-gram model on dataset '{dataset_name}'...")
        
    #     # Store the trained tokenizer name if available
    #     model.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
    #     # Use the centralized data preparation function
    #     all_token_ids, vocab_size, vocab = data_preparation(
    #         dataset_name=dataset_name,
    #         tokenizer=tokenizer,
    #         model_type="ngram",
    #         max_vocab_size=max_vocab_size
    #     )
        
    #     # Use the tokenizer's vocabulary
    #     model.vocab = vocab
    #     # Initialize storage for training
    #     storage_path = Path(cfg.MODEL_PATH) / model.model_name / f"{model.model_name}-{model.n}-{dataset_name}-{model.tokenizer_type}-{model.smoothing_method}-{len(model.vocab)}" / "ngrams.mmap"
    #     model.storage = MemoryMappedNgramStorage(storage_path, max_entries=1_000_000)
    #     # Count n-grams using the processed tokens
    #     for i, token_id in enumerate(all_token_ids):
    #         # Update unigram count
    #         model._update_ngram_count((token_id,))
            
    #         # Update higher-order n-gram counts
    #         for order in range(2, model.n + 1):
    #             if i >= order - 1:
    #                 ngram = tuple(all_token_ids[i-(order-1):i+1])
    #                 model._update_ngram_count(ngram)
        
    #     # Generate a trained model name with the requested format
    #     model.trained_model_name = f"{model.model_name}-{model.n}-{dataset_name}-{model.tokenizer_type}-{model.smoothing_method}-{len(model.vocab)}"
        
    #     logger.info(f"Training completed with {model.n}-gram model. Vocabulary size: {len(model.vocab)}")
    #     model._save()
        
    #     return model
    
    
@classmethod
def train(cls, dataset_name: str, tokenizer: Tokenizer, n: int, smoothing_method: str = "laplace", 
          max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE, storage_type: str = "mmap"):
    """Train the model on the provided dataset with timing instrumentation.
    
    :param storage_type: "mmap" for memory-mapped storage, "memory" for in-memory storage
    """
    
    # Get process for memory monitoring
    process = psutil.Process(os.getpid())
    
    # Overall training start time
    training_start_time = time.time()
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB
    
    logger.info(f"=== TRAINING BENCHMARK START ===")
    logger.info(f"Dataset: {dataset_name}, N-gram: {n}, Storage: {storage_type}")
    logger.info(f"Initial memory usage: {initial_memory:.1f} MB")
    
    # Create model instance
    model = cls(n=n, tokenizer=tokenizer, smoothing_method=smoothing_method, dataset_name=dataset_name)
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
    
    model.vocab = vocab
    
    # STORAGE INITIALIZATION PHASE
    storage_init_start = time.time()
    model.trained_model_name = f"{model.model_name}-{model.n}-{dataset_name}-{model.tokenizer_type}-{model.smoothing_method}-{len(model.vocab)}"
    
    if storage_type == "mmap":
        # Memory-mapped storage
        storage_path = Path(cfg.MODEL_PATH) / model.model_name / model.trained_model_name / "ngrams.mmap"
        # Dynamic capacity based on dataset size
        capacity = max(1_000_000, len(all_token_ids) // 10)  # Rough heuristic
        model.storage = MemoryMappedNgramStorage(storage_path, max_entries=capacity)
    else:
        # In-memory storage (traditional dictionaries)
        model.ngram_counts = [defaultdict(int) for _ in range(n)]
        model.storage = None
    
    storage_init_time = time.time() - storage_init_start
    storage_init_memory = process.memory_info().rss / 1024 / 1024
    logger.info(f"Storage initialization completed in {storage_init_time:.2f} seconds")
    logger.info(f"Memory after storage init: {storage_init_memory:.1f} MB")
    
    # N-GRAM COUNTING PHASE
    counting_start = time.time()
    logger.info(f"Starting n-gram counting for {len(all_token_ids):,} tokens...")
    
    for i, token_id in enumerate(all_token_ids):
        # Progress logging every 100k tokens
        if i % 100000 == 0 and i > 0:
            current_memory = process.memory_info().rss / 1024 / 1024
            elapsed = time.time() - counting_start
            rate = i / elapsed if elapsed > 0 else 0
            logger.info(f"Processed {i:,}/{len(all_token_ids):,} tokens ({rate:.0f} tok/sec), Memory: {current_memory:.1f} MB")
        
        # Update counts based on storage type
        if storage_type == "mmap":
            # Update unigram count
            model._update_ngram_count((token_id,))
            # Update higher-order n-gram counts
            for order in range(2, model.n + 1):
                if i >= order - 1:
                    ngram = tuple(all_token_ids[i-(order-1):i+1])
                    model._update_ngram_count(ngram)
        else:
            # In-memory counting
            model.ngram_counts[0][token_id] += 1  # Unigrams
            for order in range(2, model.n + 1):
                if i >= order - 1:
                    ngram = tuple(all_token_ids[i-(order-1):i+1])
                    model.ngram_counts[order-1][ngram] += 1
    
    counting_time = time.time() - counting_start
    counting_memory = process.memory_info().rss / 1024 / 1024
    logger.info(f"N-gram counting completed in {counting_time:.2f} seconds")
    logger.info(f"Memory after counting: {counting_memory:.1f} MB")
    
    # MODEL SAVING PHASE
    saving_start = time.time()
    if storage_type == "mmap":
        model._save()
    else:
        model._save_memory_format()  # You'd need to implement this
    
    saving_time = time.time() - saving_start
    final_memory = process.memory_info().rss / 1024 / 1024
    
    # FINAL TIMING REPORT
    total_time = time.time() - training_start_time
    logger.info(f"Model saving completed in {saving_time:.2f} seconds")
    logger.info(f"=== TRAINING BENCHMARK COMPLETE ===")
    logger.info(f"Total training time: {total_time:.2f} seconds")
    logger.info(f"  - Data preparation: {data_prep_time:.2f}s ({data_prep_time/total_time*100:.1f}%)")
    logger.info(f"  - Storage init: {storage_init_time:.2f}s ({storage_init_time/total_time*100:.1f}%)")
    logger.info(f"  - N-gram counting: {counting_time:.2f}s ({counting_time/total_time*100:.1f}%)")
    logger.info(f"  - Model saving: {saving_time:.2f}s ({saving_time/total_time*100:.1f}%)")
    logger.info(f"Peak memory usage: {final_memory:.1f} MB (+{final_memory-initial_memory:.1f} MB from start)")
    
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
            smoothing_method=config["smoothing_method"],
            trained_model_name=config.get("trained_model_name"),
            dataset_name=config.get("dataset_name")
        )
        
    # Backward compatibility: load from old pickle format
    def _load_from_legacy_format(self, legacy_path):
        """Load from old pickle format and convert to memory-mapped storage."""
        logger.info(f"Converting legacy model from {legacy_path}")
        
        with open(legacy_path, 'rb') as f:
            state = pickle.load(f)
            self.vocab = state['vocab']
            self.n = state['n']
            self.smoothing_method = state['smoothing_method']
            self.smoothing_params = state['smoothing_params']
            self.trained_tokenizer_name = state['trained_tokenizer_name']
            self.dataset_name = state['dataset_name']
            
            # Convert old n-gram counts to memory-mapped storage
            old_ngram_counts = state['ngram_counts']
            
            # Initialize storage if not already done
            if not self.storage:
                storage_path = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name / "ngrams.mmap"
                self.storage = MemoryMappedNgramStorage(storage_path, max_entries=1_000_000)
            
            # Convert all n-gram counts
            for order_idx, counts_dict in enumerate(old_ngram_counts):
                for ngram, count in counts_dict.items():
                    if isinstance(ngram, int):
                        # Unigram case
                        self.storage.store_ngram_count((ngram,), count)
                    else:
                        # Higher-order n-gram
                        self.storage.store_ngram_count(ngram, count)
            
            logger.info(f"Converted {len(self.vocab)} vocabulary items to memory-mapped format")


 