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
from lm_system.processing.dataset import data_preparation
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
        model_name: str,
        tokenizer_name: str,
        n: int,
        storage_type: str = "mmap",  # "mmap" for memory-mapped, "memory" for in-memory # TODO use enum instead? TODO fixed during training
        **kwargs
    ):
        self.tokenizer = Tokenizer.from_pretrained(tokenizer_name)
        self.n = n
        self.model_name = model_name
        # self.dataset_name = dataset_name
        self.storage_type = storage_type 
        
        logger.debug(f"loading n-gram model {model_name} with {storage_type} storage")

        storage_path = cfg.MODEL_PATH / self.model_type / self.model_name
        with open(storage_path / "vocabulary.pkl", 'rb') as f:
            self.vocab = list(pickle.load(f))
        
        # Initialize storage based on type
        if storage_type == "mmap":
            capacity = open(storage_path / "capacity.txt").read().strip()
            self.storage = MemoryMappedNgramStorage(storage_path / "ngrams.mmap", capacity=capacity)
        else:  # Load ngrams from pickle format for in-memory models            
            with open(storage_path / "ngrams.pkl", 'rb') as f:
                self.ngram_counts = pickle.load(f)
        logger.info(f"Loaded n-gram model {model_name}")
                        
    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        smoothing_method: Optional[str] = None,
        smoothing_params: Optional[Dict[str, Any]] = None,
    ) -> torch.Tensor:
        batch_size, seq_length = input_ids.shape
        vocab_size = len(self.vocab)
        logits = torch.zeros(batch_size, vocab_size)

        # Compute only the last-step distribution per sequence
        for batch_idx in range(batch_size):
            sequence = input_ids[batch_idx]
            context_start = max(0, seq_length - (self.n - 1))
            context = tuple(sequence[context_start:].tolist())
            
            if smoothing_method == GOOD_TURING:
                threshold = max(1, int(smoothing_params.get("threshold", DEFAULT_GOOD_TURING_THRESHOLD)))
                probs = self._good_turing_probs(context, threshold, self.vocab)
                logits[batch_idx, :] = torch.from_numpy(np.log(probs + EPSILON))
                continue
            
            if smoothing_method == STUPID_BACKOFF:
                probs = [self._stupid_backoff(context, token_id, params=smoothing_params)
                         for token_id in self.vocab]
                probs = np.array(probs, dtype=np.float32)
                logits[batch_idx, :] = torch.from_numpy(np.log(probs + EPSILON))
                continue

            # If we do laplace smoothing, we set an alpha to add here. If not, alpha=0 will do nothing
            alpha = smoothing_params.get("alpha", DEFAULT_LAPLACE_ALPHA) \
                if smoothing_method == LAPLACE_SMOOTHING else 0

            ngram_counts = torch.tensor(
                [self._get_ngram_count(context + (token_id,)) for token_id in self.vocab],
                dtype=torch.float32
            )
            context_count = float(self._get_ngram_count(context))
            probs = (ngram_counts + alpha) / (context_count + alpha * vocab_size) + EPSILON
            logits[batch_idx, :] = torch.log(probs)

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
        """Optimized training method with improved performance for large datasets.
        
        :param storage_type: "mmap" for memory-mapped storage, "memory" for in-memory storage
        # TODO get dataset size from Dataset. If > 1 GB, use mmap, otherwise use in_memory
        """
        logger.info(f"Training ngram model with\nDataset: {dataset_name}\nTokenizer: {tokenizer_name}\nN-gram: {n}\nStorage: {storage_type}")

        tokenizer = Tokenizer.from_pretrained(tokenizer_name)
                
        token_stream, vocab_size, vocab = data_preparation(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            model_type="ngram"
        )
        
        model_name = f"{cls.model_type}-{n}-{dataset_name}-{tokenizer.tokenizer_type}"
        storage_path = cfg.MODEL_PATH / cls.model_type / model_name
        storage_path.mkdir(parents=True, exist_ok=True)

        if storage_type == "mmap":
            cls._train_mmap(cls, n, storage_path, token_stream, vocab_size)
        else:
            cls._train_in_memory(cls, n, storage_path, token_stream)
        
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
            'storage_type': storage_type
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Model training completed. Model data saved to {data_path}")
 
    def _train_mmap(cls, n, storage_path, token_stream, vocab_size):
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
        
        for text in token_stream:
            chunk_ngrams = defaultdict(int)

            last_ind = len(text)
            for ind in range(0, last_ind):
                # _update_ngram_count((text[ind],)) # unigram
                for order in range(0, n + 1):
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
        
    def _train_in_memory(cls, n: int, storage_path: Path, token_stream: Iterable):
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
        for text in token_stream:
            last_ind = len(text)
            for ind in range(0, last_ind):
                # _update_ngram_count((text[ind],)) # unigram
                for order in range(0, n + 1):
                    if ind + order > last_ind:
                        continue
                    ngram = tuple(text[ind:ind + order])
                    _update_ngram_count(ngram)
                    
        # MODEL SAVING
        ngrams_path = storage_path / "ngrams.pkl"

        with open(ngrams_path, 'wb') as f:
            pickle.dump(ngram_counts, f)

        logger.info(f"In-memory n-gram model saved to {storage_path}")


if __name__ == "__main__":
    model = Model.from_pretrained("ngram-2-loremipsum-whitespace")
    input_ids = model.tokenizer("[BOS] Lorem ipsum dolor sit amet, consectetur")['input_ids']
    print(model.forward(input_ids))
