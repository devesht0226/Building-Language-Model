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
import sqlite3
import pickle
import json
import yaml
from collections import defaultdict
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List
import numpy as np
import torch
import hashlib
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



class ExternalNgramStorage:
    """External N-gram Storage Implementation for Large N-gram Models.
    Disk-based storage for N-gram counts with memory caching.
    """
    
    def __init__(self, storage_path: Path, cache_size: int = 10000):
        """Initialize external storage with SQLite backend.
        
        Args:
            storage_path: Path to SQLite database file
            cache_size: Maximum number of N-grams to keep in memory cache
        """
        self.storage_path = storage_path
        self.cache_size = cache_size
        self.memory_cache = {}  # Hot N-grams in memory
        self.access_count = {}  # Track access frequency for cache eviction
        
        # Ensure directory exists
        storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize SQLite connection
        self.conn = sqlite3.connect(str(storage_path))
        self._create_tables()
        
        logger.info(f"Initialized external N-gram storage at {storage_path} with cache size {cache_size}")
    
    def _create_tables(self):
        """Create tables for storing N-gram counts by order."""
        cursor = self.conn.cursor()
        
        # Create tables for each N-gram order (1 through 6)
        for order in range(1, 7):  # Support up to 6-grams
            table_name = f"ngram_order_{order}"
            cursor.execute(f'''
                CREATE TABLE IF NOT EXISTS {table_name} (
                    ngram_hash TEXT PRIMARY KEY,
                    ngram_tuple BLOB,
                    count INTEGER
                )
            ''')
            
            # Create index for faster lookups
            cursor.execute(f'''
                CREATE INDEX IF NOT EXISTS idx_{table_name}_hash 
                ON {table_name}(ngram_hash)
            ''')
        
        self.conn.commit()
        logger.debug("Created N-gram storage tables")
    
    def _ngram_to_hash(self, ngram: Tuple[int, ...]) -> str:
        """Convert N-gram tuple to a hash string for storage key."""
        # Convert tuple to bytes and hash it
        ngram_bytes = pickle.dumps(ngram)
        return hashlib.md5(ngram_bytes).hexdigest()
    
    def store_ngram_count(self, ngram: Tuple[int, ...], count: int):
        """Store an N-gram count to disk."""
        order = len(ngram)
        if order == 0 or order > 6:
            return
        
        table_name = f"ngram_order_{order}"
        ngram_hash = self._ngram_to_hash(ngram)
        ngram_blob = pickle.dumps(ngram)
        
        cursor = self.conn.cursor()
        cursor.execute(f'''
            INSERT OR REPLACE INTO {table_name} 
            (ngram_hash, ngram_tuple, count) VALUES (?, ?, ?)
        ''', (ngram_hash, ngram_blob, count))
        
        # Also store in memory cache if there's space
        if len(self.memory_cache) < self.cache_size:
            self.memory_cache[ngram] = count
    
    def get_ngram_count(self, ngram: Tuple[int, ...]) -> int:
        """Get N-gram count with caching."""
        # Check memory cache first
        if ngram in self.memory_cache:
            self.access_count[ngram] = self.access_count.get(ngram, 0) + 1
            return self.memory_cache[ngram]
        
        # Not in cache, query disk
        order = len(ngram)
        if order == 0 or order > 6:
            return 0
        
        table_name = f"ngram_order_{order}"
        ngram_hash = self._ngram_to_hash(ngram)
        
        cursor = self.conn.cursor()
        cursor.execute(f'''
            SELECT count FROM {table_name} WHERE ngram_hash = ?
        ''', (ngram_hash,))
        
        result = cursor.fetchone()
        count = result[0] if result else 0
        
        # Add to cache (with eviction if needed)
        self._add_to_cache(ngram, count)
        
        return count
    
    def _add_to_cache(self, ngram: Tuple[int, ...], count: int):
        """Add N-gram to memory cache, evicting least used if needed."""
        if len(self.memory_cache) >= self.cache_size:
            # Evict least frequently accessed N-gram
            if self.access_count:  # Only if we have access counts
                least_used = min(self.access_count.items(), key=lambda x: x[1])
                least_used_ngram = least_used[0]
                
                del self.memory_cache[least_used_ngram]
                del self.access_count[least_used_ngram]
            else:
                # Fallback: remove an arbitrary item
                arbitrary_ngram = next(iter(self.memory_cache))
                del self.memory_cache[arbitrary_ngram]
        
        self.memory_cache[ngram] = count
        self.access_count[ngram] = 1
    
    def get_cache_stats(self) -> Dict[str, int]:
        """Get cache statistics for monitoring."""
        return {
            'cache_size': len(self.memory_cache),
            'max_cache_size': self.cache_size,
            'total_accesses': sum(self.access_count.values())
        }
    
    def batch_store_counts(self, ngram_counts_dict: Dict[Tuple[int, ...], int]):
        """Store multiple N-gram counts efficiently."""
        cursor = self.conn.cursor()
        
        # Group by order for batch insertion
        by_order = {}
        for ngram, count in ngram_counts_dict.items():
            order = len(ngram)
            if order not in by_order:
                by_order[order] = []
            by_order[order].append((ngram, count))
        
        # Batch insert for each order
        for order, ngrams_and_counts in by_order.items():
            if order == 0 or order > 6:
                continue
                
            table_name = f"ngram_order_{order}"
            values = []
            
            for ngram, count in ngrams_and_counts:
                ngram_hash = self._ngram_to_hash(ngram)
                ngram_blob = pickle.dumps(ngram)
                values.append((ngram_hash, ngram_blob, count))
            
            cursor.executemany(f'''
                INSERT OR REPLACE INTO {table_name} 
                (ngram_hash, ngram_tuple, count) VALUES (?, ?, ?)
            ''', values)
        
        self.conn.commit()
        logger.info(f"Batch stored {len(ngram_counts_dict)} N-gram counts")
    
    def commit_changes(self):
        """Commit all pending changes to disk."""
        self.conn.commit()
    
    def close(self):
        """Close database connection."""
        if hasattr(self, 'conn') and self.conn:
            self.conn.close()
    
    def __del__(self):
        """Ensure connection is closed when object is destroyed."""
        self.close()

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
        use_external_storage: bool = False,
        cache_size: int = 10000
    ):
        # Handle tokenizer initialization
        if tokenizer is None:
            if tokenizer_type is not None:
                tokenizer = Tokenizer.get(tokenizer_type, trained_tok_name=trained_tokenizer_name)
            else:
                raise ValueError("A tokenizer or tokenizer_type must be provided!")
        
        # Set basic attributes
        self.n = n
        self.tokenizer = tokenizer
        self.tokenizer_type = tokenizer.tokenizer_name
        self.smoothing_method = smoothing_method
        self.trained_model_name = trained_model_name
        self.use_external_storage = use_external_storage
        self.cache_size = cache_size
        
        # Set fixed smoothing parameters
        if smoothing_method == LAPLACE_SMOOTHING:
            self.smoothing_params = {"alpha": DEFAULT_LAPLACE_ALPHA}
        elif smoothing_method == STUPID_BACKOFF:
            self.smoothing_params = {"lambda": DEFAULT_BACKOFF_LAMBDA}
        else:
            raise ValueError(f"Unknown smoothing method: {smoothing_method}. "
                            f"Supported methods: {LAPLACE_SMOOTHING}, {STUPID_BACKOFF}")
        
        # Initialize vocabulary and tokenizer info
        self.vocab = set()
        self.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        # Initialize data structures for counts
        if use_external_storage:
            # Use external storage instead of in-memory dictionaries
            if trained_model_name:
                storage_path = Path(cfg.MODEL_PATH) / self.model_name / trained_model_name / "ngram_storage.db"
            else:
                storage_path = Path(cfg.MODEL_PATH) / self.model_name / "temp_ngram_storage.db"
            
            self.external_storage = ExternalNgramStorage(storage_path, cache_size)
            self.ngram_counts = None  
            self.unigram_counts = None  
            logger.info(f"Using external storage for N-gram counts at {storage_path}")
        else:
            # Use original in-memory approach
            self.ngram_counts = [defaultdict(int) for _ in range(n)]
            self.unigram_counts = self.ngram_counts[0]  # Only safe when not using external storage
            self.external_storage = None
            logger.info("Using in-memory storage for N-gram counts")
        
        # If trained_model_name is provided, load the trained model data
        if self.trained_model_name is not None:
            self._load()
    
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
        """Main forward pass implementation.
        
        For text generation, we only calculate probabilities for the last position
       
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
            
            # ONLY calculate for the LAST position (what text generation actually needs)
            # The pipeline only uses outputs[0, -1, :] for next token prediction
            pos_idx = seq_length - 1
            
            # Extract context (previous n-1 tokens)
            context_start = max(0, pos_idx - (self.n - 1))
            context = tuple(sequence[context_start:pos_idx].tolist())
            
            # Calculate probabilities for all tokens in vocabulary at LAST position only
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
        """Get the count for an N-gram from either memory or external storage."""
        order = len(ngram)
        
        if order == 0:
            if self.use_external_storage:
                # Sum all unigram counts from external storage
                total = 0
                for token_id in self.vocab:
                    total += self.external_storage.get_ngram_count((token_id,))
                return total
            else:
                return sum(self.unigram_counts.values())
        
        if order > self.n:
            logger.warning(f"Requested n-gram order {order} exceeds model order {self.n}")
            return 0
        
        if self.use_external_storage:
            # Use external storage
            return self.external_storage.get_ngram_count(ngram)
        else:
            # Use original in-memory approach
            if order == 1:
                return self.unigram_counts[ngram[0]]
            else:
                current_dict = self.ngram_counts[order-1]
                return current_dict.get(ngram, 0)
    
    def _update_ngram_count(self, ngram: Tuple[int, ...], count: int = 1):
        """Update the count for an N-gram in either memory or external storage."""
        order = len(ngram)
        
        if order == 0 or order > self.n:
            return
        
        if self.use_external_storage:
            # Get current count and update
            current_count = self.external_storage.get_ngram_count(ngram)
            new_count = current_count + count
            self.external_storage.store_ngram_count(ngram, new_count)
        else:
            # Use original in-memory approach
            if order == 1:
                self.unigram_counts[ngram[0]] += count
            else:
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
                'smoothing_method': self.smoothing_method,
                'smoothing_params': self.smoothing_params,
                'trained_tokenizer_name': self.trained_tokenizer_name
            }, f)

        # Save configuration
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.trained_model_name}.yaml"
        
        config = {
            'model_type': self.model_name,  # Changed from model_name to model_type for consistency
            'trained_model_name': self.trained_model_name,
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
            self.smoothing_params = state['smoothing_params']
            self.trained_tokenizer_name = state['trained_tokenizer_name']

        logger.info(f"Model loaded from {model_path}")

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

    @classmethod
    def train(cls, dataset_name: str, tokenizer: Tokenizer, n: int, 
              smoothing_method: str = "laplace", max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE,
              use_external_storage: bool = False, cache_size: int = 10000):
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
        
        # Create model instance with external storage option
        model = cls(n=n, tokenizer=tokenizer, smoothing_method=smoothing_method,
                   use_external_storage=use_external_storage, cache_size=cache_size)
        
        logger.info(f"Training {model.n}-gram model on dataset '{dataset_name}' using streaming...")
        if use_external_storage:
            logger.info(f"Using external storage with cache size {cache_size}")
        
        # Store tokenizer info
        model.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        # Initialize vocabulary tracking
        token_freq = {}
        total_documents = 0
        
        # PHASE 1: Stream through dataset to build vocabulary
        logger.info("Phase 1: Building vocabulary from streaming data...")
        dataset = Dataset.get(dataset_name)
        
        for doc_idx, document in enumerate(dataset):
            encoding = tokenizer(document, add_special_tokens=False)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            
            for token_id in tokens:
                token_freq[token_id] = token_freq.get(token_id, 0) + 1
            
            total_documents += 1
            
            if (doc_idx + 1) % 100 == 0:
                logger.info(f"Processed {doc_idx + 1} documents for vocabulary building...")
        
        # Select vocabulary based on frequency
        sorted_tokens = sorted(token_freq.items(), key=lambda x: x[1], reverse=True)
        vocab_tokens = [token for token, freq in sorted_tokens[:max_vocab_size]]
        model.vocab = set(vocab_tokens)
        
        logger.info(f"Built vocabulary of size {len(model.vocab)} from {total_documents} documents")
        
        # PHASE 2: Stream through dataset again to count n-grams
        logger.info("Phase 2: Counting n-grams from streaming data...")
        dataset = Dataset.get(dataset_name)
        
        for doc_idx, document in enumerate(dataset):
            encoding = tokenizer(document, add_special_tokens=False)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            
            # Filter tokens to only include those in our vocabulary
            filtered_tokens = [t for t in tokens if t in model.vocab]
            
            # Count n-grams in this document
            model._count_ngrams_in_document(filtered_tokens)
            
            if (doc_idx + 1) % 100 == 0:
                logger.info(f"Processed {doc_idx + 1} documents for n-gram counting...")
                
                # Log cache stats for external storage
                if use_external_storage:
                    cache_stats = model.external_storage.get_cache_stats()
                    logger.debug(f"Cache stats: {cache_stats}")
        
        # Commit changes if using external storage
        if use_external_storage:
            model.external_storage.commit_changes()
        
        # Generate trained model name
        storage_suffix = "-ext" if use_external_storage else ""
        model.trained_model_name = f"{model.model_name}-{model.n}-{dataset_name}-{model.tokenizer_type}-{model.smoothing_method}-{len(model.vocab)}{storage_suffix}"
        
        logger.info(f"Training completed. Vocabulary size: {len(model.vocab)}")
        model._save()
        
        return model
 
    
    def _count_ngrams_in_document(self, tokens: List[int]):
        """Modified to support batch operations for external storage."""
        if len(tokens) < 1:
            return
        
        if self.use_external_storage:
            # Collect all N-grams for batch update (more efficient for external storage)
            ngram_updates = {}
            
            # Count unigrams
            for token_id in tokens:
                ngram = (token_id,)
                ngram_updates[ngram] = ngram_updates.get(ngram, 0) + 1
            
            # Count higher-order n-grams
            for order in range(2, self.n + 1):
                for i in range(len(tokens) - order + 1):
                    ngram = tuple(tokens[i:i + order])
                    ngram_updates[ngram] = ngram_updates.get(ngram, 0) + 1
            
            # Batch update external storage
            for ngram, count in ngram_updates.items():
                current_count = self.external_storage.get_ngram_count(ngram)
                new_count = current_count + count
                self.external_storage.store_ngram_count(ngram, new_count)
        else:
            # Count unigrams
            for token_id in tokens:
                self._update_ngram_count((token_id,))
            
            # Count higher-order n-grams
            for order in range(2, self.n + 1):
                for i in range(len(tokens) - order + 1):
                    ngram = tuple(tokens[i:i + order])
                    self._update_ngram_count(ngram)

    def _save(self):
        """Save the model to disk with external storage support."""
        if not self.trained_model_name:
            raise ValueError("Cannot save model without a trained_model_name")

        model_dir = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        if self.use_external_storage:
            # Commit any pending changes to external storage
            self.external_storage.commit_changes()
            
            # Save model metadata (external storage handles N-gram counts)
            model_metadata = {
                'vocab': self.vocab,
                'n': self.n,
                'smoothing_method': self.smoothing_method,
                'smoothing_params': self.smoothing_params,
                'trained_tokenizer_name': self.trained_tokenizer_name,
                'use_external_storage': True,
                'cache_size': self.cache_size
            }
            
            with open(model_dir / "model_metadata.pkl", 'wb') as f:
                pickle.dump(model_metadata, f)
            
            # Log cache statistics
            cache_stats = self.external_storage.get_cache_stats()
            logger.info(f"Model saved with external storage. Cache stats: {cache_stats}")
        else:
            # In-memory approach
            with open(model_dir / "ngram_counts.pkl", 'wb') as f:
                pickle.dump({
                    'ngram_counts': self.ngram_counts,
                    'vocab': self.vocab,
                    'n': self.n,
                    'smoothing_method': self.smoothing_method,
                    'smoothing_params': self.smoothing_params,
                    'trained_tokenizer_name': self.trained_tokenizer_name
                }, f)

        # Save configuration
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.trained_model_name}.yaml"
        
        config = {
            'model_type': self.model_name,
            'trained_model_name': self.trained_model_name,
            'n': self.n,
            'smoothing_method': self.smoothing_method,
            'tokenizer_type': self.tokenizer_type,
            'trained_tokenizer_name': self.trained_tokenizer_name,
            'vocab_size': len(self.vocab),
            'use_external_storage': self.use_external_storage,
            'cache_size': self.cache_size if self.use_external_storage else None
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)

        logger.info(f"Model saved to {model_dir}")
        logger.info(f"Config saved to {config_path}")
    

    def _load(self):
        """Load the model from disk with external storage support."""
        if not self.trained_model_name:
            raise ValueError("Cannot load model without a trained_model_name")

        model_dir = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name
        
        # Check if external storage is used
        metadata_path = model_dir / "model_metadata.pkl"
        if metadata_path.exists():
            # Load with external storage
            with open(metadata_path, 'rb') as f:
                metadata = pickle.load(f)
            
            self.vocab = metadata['vocab']
            self.n = metadata['n']
            self.smoothing_method = metadata['smoothing_method']
            self.smoothing_params = metadata['smoothing_params']
            self.trained_tokenizer_name = metadata['trained_tokenizer_name']
            self.use_external_storage = metadata.get('use_external_storage', False)
            self.cache_size = metadata.get('cache_size', 10000)
            
            # Initialize external storage
            storage_path = model_dir / "ngram_storage.db"
            self.external_storage = ExternalNgramStorage(storage_path, self.cache_size)
            self.ngram_counts = None
            
            logger.info(f"Model loaded with external storage from {model_dir}")
        else:
            # Load with original in-memory approach
            model_path = model_dir / "ngram_counts.pkl"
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
                self.use_external_storage = False
                self.external_storage = None

            logger.info(f"Model loaded with in-memory storage from {model_path}")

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
            trained_model_name=config.get("trained_model_name"),
            use_external_storage=config.get("use_external_storage", False),  
            cache_size=config.get("cache_size", 10000)
        )


 