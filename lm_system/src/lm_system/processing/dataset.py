""" Various dataset classes. 
Each dataset should inherit from `Dataset` and declare a `dataset_name`

Usage:
>>> from lm_system.dataset import Dataset
>>> dataset = Dataset.get(<dataset_name>)
>>> TODO
"""
import lm_system.settings as cfg
from abc import ABC
import re
<<<<<<< HEAD
import torch
from torch.utils.data import DataLoader, IterableDataset
=======
# Lazy import torch - only needed for training, not preprocessing
try:
    import torch
    from torch.utils.data import DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    DataLoader = None
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
import hashlib
import random
from lm_system.processing.preprocessor import Preprocessor
from lm_system.utility.types import SpecialTokens

logger = cfg.MODULE_LOG


def get_deterministic_split(doc_id, total_docs, train_ratio, val_ratio, seed):
    """Deterministic splitting using random shuffling for small datasets.
    
    Args:
        doc_id: Document identifier (integer)
        total_docs: Total number of documents
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        seed: Random seed for reproducibility
        
    Returns:
        String indicating the split: 'train', 'val', or 'test'
    """
    # Ensure total_docs is an integer
    total_docs = int(total_docs)
    
    # Create list of indices and shuffle
    indices = list(range(total_docs))
    random.Random(seed).shuffle(indices)
    
    # Calculate split points
    train_size = int(total_docs * train_ratio)
    val_size = int(total_docs * val_ratio)
    
    # Find position of current doc_id in shuffled list
    # Use default 'train' if doc_id is out of range (shouldn't happen, but safe fallback)
    try:
        position = indices.index(doc_id)
    except ValueError:
        # If doc_id is not in indices (out of range), default to train split
        return 'train'
    
    if position < train_size:
        return 'train'
    elif position < train_size + val_size:
        return 'val'
    else:
        return 'test'


def get_document_split(doc_id, total_docs=None, train_ratio=0.8, val_ratio=0.1, seed=42):
    """Determine which split a document belongs to.
    Uses deterministic shuffling for small datasets (<=100 docs)
    and hash-based approach for larger datasets.
    
    Args:
        doc_id: Document identifier (integer)
        total_docs: Total number of documents (optional for backward compatibility)
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        seed: Random seed for reproducibility
        
    Returns:
        String indicating the split: 'train', 'val', or 'test'
    """
    if total_docs is not None and total_docs <= 100:
        return get_deterministic_split(doc_id, total_docs, train_ratio, val_ratio, seed)
    
    # Hash-based approach for larger datasets
    hash_input = f"{seed}_{doc_id}".encode()
    hash_value = int(hashlib.md5(hash_input).hexdigest(), 16)
    normalized = hash_value / (2**128)
    
    # Assign to split based on normalized hash value
    if normalized < train_ratio:
        return 'train'
    elif normalized < train_ratio + val_ratio:
        return 'val'
    else:
        return 'test'


class Dataset(IterableDataset, ABC):
    """Dataset Baseclass 
    To add a new dataset, create a new class that inherits from `Dataset`
    and set the `dataset_name` property. 
    """
    @classmethod
    def get(cls, dataset_name):
        """ Getter. Return a new instance of the `Dataset` subclass
        with the matching `dataset_name`
        """
        for data in cls.__subclasses__():
            if dataset_name == data.dataset_name: 
                return data()
        raise ValueError(f"No registered dataset with the name {dataset_name}")
    
    @classmethod
    def available(cls):
        return [{"name": data.dataset_name, "description": data.__doc__}
                for data in cls.__subclasses__()
                if data.is_available()]

    def dataset_size(self, threshold=1000):
        """Determine if dataset is large based on document count.
        # TODO should be hard-coded for every dataset. Their size does not change.
        Args:
            threshold: Number of documents threshold for large dataset classification
            
        Returns:
            bool: True if dataset has >= threshold documents (large), False otherwise (small)
        """
        try:
            doc_count = 0
            for _ in self:
                doc_count += 1
                if doc_count >= threshold:
                    logger.info(f"Dataset has >={threshold} documents - classified as LARGE")
                    return True
            logger.info(f"Dataset has {doc_count} documents - classified as SMALL")
            return False
        except Exception as e:
            logger.warning(f"Could not estimate dataset size: {e} - defaulting to SMALL")
            return False


<<<<<<< HEAD
class StreamingDataset(torch.utils.data.IterableDataset):
    """Streaming dataset: truncation, padding, and input-target pair generation for all models.
    
    Single common implementation. Models pass: truncation, padding, input_length, target_length.
    - input_length=None: yield raw token list (Ngram).
    - input_length=N, target_length=1: (context, next_token) for FFNN.
    - input_length=N, target_length=N: (seq, next_seq) for RNN (target shifted by 1).
    """
    def __init__(
        self,
        dataset_name,
        tokenizer,
        split='train',
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
        truncation=None,
        padding=None,
        input_length=None,
        target_length=None,
        **kwargs,
    ):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.split = split
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed
        self.truncation = truncation
        self.padding = padding
        self.input_length = input_length
        self.target_length = target_length
        self._pad_token_id = self.tokenizer.token_to_id.get(SpecialTokens.PAD.value, 0)

    def __iter__(self):
        dataset = Dataset.get(self.dataset_name)
        unified_preprocessor = Preprocessor.get("unified")

        for doc_id, document in enumerate(dataset):
            doc_split = get_document_split(doc_id, train_ratio=self.train_ratio,
                                          val_ratio=self.val_ratio, seed=self.seed)
            if doc_split != self.split:
                continue

            processed_doc = unified_preprocessor(document)
=======
# Issue #6: ChunkedDataset removed - using StreamingDataset only
# All datasets now use StreamingDataset (IterableDataset) for consistent behavior

# Make StreamingDataset base class conditional on torch availability
if TORCH_AVAILABLE:
    _StreamingDatasetBase = torch.utils.data.IterableDataset
else:
    # Fallback base class if torch not available
    class _StreamingDatasetBase:
        pass

class StreamingDataset(_StreamingDatasetBase):
    """Streaming dataset for language models (FFNN, RNN, etc.).
    
    Issue #6: This is now the ONLY dataset class used for neural models.
    Replaces ChunkedDataset - all datasets use streaming approach for consistency.
    Yields context/target pairs for FFNN or input/target sequences for RNN.
    Works for both small and large datasets by processing on-the-fly.
    """
<<<<<<< Updated upstream
    def __init__(self, dataset_name, tokenizer, model_type, context_size=None, seq_length=None, vocab=None):
=======
    def __init__(self, dataset_name, tokenizer, mode, context_size=None, seq_length=None, 
                 vocab=None, split=None, train_ratio=0.8, val_ratio=0.1, seed=42):
>>>>>>> Stashed changes
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.model_type = model_type  # 'ffnn' or 'rnn'
        self.context_size = context_size
        self.seq_length = seq_length
        self.vocab = vocab
        self.split = split  # 'train', 'val', or 'test' - None means use all
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.seed = seed

    def __iter__(self):
        dataset = Dataset.get(self.dataset_name)
        
        # Issue #10: Check if using preprocessed datasets (already have BOS/EOS tokens)
        # If preprocessed, use data directly without UnifiedPreprocessor to avoid double tokens
        from lm_system.processing.preprocessed_datasets import is_preprocessed
        use_preprocessed = is_preprocessed(self.dataset_name)
        
        # Only use UnifiedPreprocessor if data is not preprocessed
        unified_preprocessor = None
        if not use_preprocessed:
            unified_preprocessor = Preprocessor.get("unified")
        
        # If split filtering is needed, get total docs first
        total_docs = None
        if self.split is not None:
            total_docs = sum(1 for _ in Dataset.get(self.dataset_name))
            dataset = Dataset.get(self.dataset_name)  # Reset iterator
        
        for doc_id, document in enumerate(dataset):
            # Filter by split if specified
            if self.split is not None:
                doc_split = get_document_split(doc_id, total_docs, self.train_ratio, self.val_ratio, self.seed)
                if doc_split != self.split:
                    continue
            
            # Issue #10: Use preprocessed data directly (already has BOS/EOS tokens)
            # or preprocess if not using stored preprocessed datasets
            if use_preprocessed:
                # Preprocessed data already has BOS/EOS tokens, use directly
                processed_doc = document
            else:
                # Not preprocessed, use UnifiedPreprocessor
                processed_doc = unified_preprocessor(document)
            
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
            encoding = self.tokenizer(processed_doc)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids

<<<<<<< HEAD
            if not tokens:
                continue
=======
<<<<<<< Updated upstream
            if self.model_type == "ffnn":
=======
            if not TORCH_AVAILABLE:
                raise ImportError("torch is required for StreamingDataset. Install it with: pip install torch")
            
            if self.mode == "ffnn":
>>>>>>> Stashed changes
                for i in range(self.context_size, len(tokens)):
                    context = tokens[i - self.context_size:i]
                    target = tokens[i]
                    yield torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)
            elif self.model_type == "rnn":
                for i in range(0, len(tokens) - self.seq_length):
                    input_seq = tokens[i:i + self.seq_length]
                    target_seq = tokens[i + 1:i + self.seq_length + 1]
                    yield torch.tensor(input_seq, dtype=torch.long), torch.tensor(target_seq, dtype=torch.long)
            else:
                raise ValueError(f"Unsupported mode: {self.model_type}")
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477

            if self.truncation and len(tokens) > self.truncation:
                tokens = tokens[-self.truncation:]

<<<<<<< HEAD
            if self.padding and len(tokens) < self.padding:
                tokens = [self._pad_token_id] * (self.padding - len(tokens)) + tokens

            if self.input_length is None:
                yield tokens
                continue

            n = self.input_length
            t = self.target_length
            for i in range(len(tokens) - n):
                inp = torch.tensor(tokens[i:i + n], dtype=torch.long)
                if t == 1:
                    tgt = torch.tensor(tokens[i + n], dtype=torch.long)
                else:
                    tgt = torch.tensor(tokens[i + 1:i + n + 1], dtype=torch.long)
                yield (inp, tgt)
=======
def data_preparation(
    dataset_name: str,
    tokenizer,
    model_type: str,  # "ffnn", "rnn", or "ngram"
    batch_size: int = 2,  # Required for neural models
    context_size: int = 10,  # For FFNN
    seq_length: int = 10,   # For RNN
    chunk_size: int = 100,
    threshold: int = 1000,
<<<<<<< Updated upstream
    streaming_mode: bool = True,  # Use streaming approach for large datasets
=======
    streaming_mode: bool = False,  # Use streaming approach for large datasets (Issue #6)
    force_streaming: bool = False,  # Force streaming for ALL datasets (Issue #6)
>>>>>>> Stashed changes
    split: str = 'train',  # 'train', 'val', or 'test'
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
    vocab: set = None  # Pre-defined vocabulary (for val/test splits)
):
    """Unified data preparation function for all model types with split support.
    
    This function handles data preparation for all model types (FFNN, RNN, and NGram).
    It processes documents in memory-efficient chunks and handles both small and large datasets.
    For large datasets, it uses a streaming approach; for small datasets, it loads all data in memory.
    
    Features:
    - Issue #6: Force streaming-only mode (force_streaming)
    - Issue #11: Improved chunking with better memory management
    - Issue #10: Preprocessed datasets are stored in dataset child classes
    
    Args:
        dataset_name: Name of dataset to use
        tokenizer: Tokenizer for text processing
        model_type: Type of model ("ffnn", "rnn", or "ngram")
        batch_size: Batch size for neural models (required for ffnn and rnn)
        context_size: Context window size for FFNN
        seq_length: Sequence length for RNN
        max_vocab_size: Maximum vocabulary size
        chunk_size: Number of documents to process per chunk (default: 100, improved for Issue #11)
        threshold: Document count threshold for large dataset classification (default: 1000)
        streaming_mode: Use streaming approach for large datasets (auto-detected if False)
        force_streaming: Force streaming for ALL datasets regardless of size (Issue #6)
        split: Which split to use ('train', 'val', or 'test')
        train_ratio: Proportion of data for training
        val_ratio: Proportion of data for validation
        seed: Random seed for reproducibility
        vocab: Pre-defined vocabulary (for val/test splits)
        
    Returns:
        If model_type is "ngram":
            Tuple of (all_token_ids, vocab_size, vocab)
        If model_type is "ffnn" or "rnn":
            Tuple of (data_loader, vocab_size, vocab)
    """
    # Get vocabulary from tokenizer or use provided vocab
    if vocab is None:
        vocab = tuple(tokenizer.id_to_token.keys())
    vocab_size = len(vocab)
    logger.info(f"Using vocabulary of size {vocab_size}")
    
    # Adjust train_ratio for small datasets to ensure we have training data
    dataset = Dataset.get(dataset_name)
    total_docs = sum(1 for _ in dataset)
    if total_docs <= 3:  # For very small datasets, use 100% training data
        train_ratio = 1.0
        val_ratio = 0.0
        logger.info(f"Small dataset detected ({total_docs} docs), using 100% training data")
    
<<<<<<< Updated upstream
    # TODO: use StreamingDataset also for n-gram model
    # For NGram, we always need all token IDs
    if model_type == "ngram":  # Return generator instead of loading all data
        def token_stream():            
            dataset = Dataset.get(dataset_name)
            for text in dataset:
                encoding = tokenizer(text)
                ids = encoding['input_ids'].tolist()
                tokens = ids[0] if isinstance(ids[0], list) else ids
                yield tokens
        
        return token_stream(), vocab_size, vocab
=======
    # Issue #6: Force streaming if requested
    if force_streaming:
        logger.info("Force streaming mode enabled - using streaming for all datasets")
        streaming_mode = True
    
    logger.info(f"Starting data preparation for {dataset_name} (model_type={model_type}, chunk_size={chunk_size}, split={split}, streaming={streaming_mode or force_streaming})")
    
    # Issue #10: Check if using preprocessed datasets (already have BOS/EOS tokens)
    # If preprocessed, use data directly without UnifiedPreprocessor to avoid double tokens
    from lm_system.processing.preprocessed_datasets import is_preprocessed
    use_preprocessed = is_preprocessed(dataset_name)
    
    # Only use UnifiedPreprocessor if data is not preprocessed
    unified_preprocessor = None
    if not use_preprocessed:
        unified_preprocessor = Preprocessor.get("unified")
        logger.info("Using UnifiedPreprocessor for complete text preprocessing with special tokens")
    else:
        logger.info("Using preprocessed dataset (already has BOS/EOS tokens) - skipping UnifiedPreprocessor")
    
    # Helper function to get token IDs from dataset with split filtering (Issue #11: Improved chunking)
    def get_token_ids():
        all_token_ids = []
        current_chunk = []
        document_count = 0
        split_doc_count = 0
        
        # Issue #11: Adaptive chunk size based on available memory
        # For very large datasets, use smaller chunks to reduce memory pressure
        adaptive_chunk_size = chunk_size
        if total_docs > 10000:
            # Use smaller chunks for very large datasets
            adaptive_chunk_size = max(50, chunk_size // 2)
            logger.info(f"Large dataset detected ({total_docs} docs), using adaptive chunk size: {adaptive_chunk_size}")
        
        # Reset dataset for actual processing
        dataset = Dataset.get(dataset_name)
        for doc_id, document in enumerate(dataset):
            # Check if document belongs to requested split
            doc_split = get_document_split(doc_id, total_docs, train_ratio, val_ratio, seed)
            
            if doc_split == split:
                current_chunk.append(document)
                split_doc_count += 1
            
            # Issue #11: Improved chunking - process when chunk is full or periodically
            if len(current_chunk) >= adaptive_chunk_size:
                # Process this chunk of documents
                chunk_token_ids = []  # Temporary list for this chunk
                for doc in current_chunk:
                    # Issue #10: Use preprocessed data directly (already has BOS/EOS tokens)
                    # or preprocess if not using stored preprocessed datasets
                    if use_preprocessed:
                        # Preprocessed data already has BOS/EOS tokens, use directly
                        processed_doc = doc
                    else:
                        # Not preprocessed, use UnifiedPreprocessor
                        processed_doc = unified_preprocessor(doc)
                    
                    encoding = tokenizer(processed_doc)
                    ids = encoding['input_ids'].tolist()
                    tokens = ids[0] if isinstance(ids[0], list) else ids
                    chunk_token_ids.extend(tokens)
                
                # Issue #11: Add tokens incrementally to reduce peak memory
                all_token_ids.extend(chunk_token_ids)
                
                # Clear chunk from memory immediately (Issue #11: Better memory management)
                current_chunk.clear()
                del chunk_token_ids  # Explicit deletion for garbage collection
                
                # Logging with memory awareness
                if len(all_token_ids) % (adaptive_chunk_size * 100) == 0:
                    logger.info(f"Processed chunk: {document_count} documents total, {split_doc_count} in '{split}' split, current tokens: {len(all_token_ids):,}")
            
            document_count += 1
            if document_count % 1000 == 0:
                logger.info(f"Processed {document_count} documents, found {split_doc_count} for '{split}' split")
        
        # Process remaining documents (last partial chunk)
        if current_chunk:
            chunk_token_ids = []  # Temporary list for final chunk
            for doc in current_chunk:
                # Issue #10: Use preprocessed data directly (already has BOS/EOS tokens)
                # or preprocess if not using stored preprocessed datasets
                if use_preprocessed:
                    # Preprocessed data already has BOS/EOS tokens, use directly
                    processed_doc = doc
                else:
                    # Not preprocessed, use UnifiedPreprocessor
                    processed_doc = unified_preprocessor(doc)
                
                encoding = tokenizer(processed_doc)
                ids = encoding['input_ids'].tolist()
                tokens = ids[0] if isinstance(ids[0], list) else ids
                chunk_token_ids.extend(tokens)
            
            all_token_ids.extend(chunk_token_ids)
            current_chunk.clear()
            del chunk_token_ids
            
            logger.info(f"Processed final chunk: {document_count} documents total, {split_doc_count} in '{split}' split")
        
        logger.info(f"Total documents processed: {document_count}, {split_doc_count} in '{split}' split")
        logger.info(f"Total tokens after chunked processing: {len(all_token_ids):,}")
        return all_token_ids
    
    # For NGram, we always need all token IDs
    if model_type == "ngram":
        if streaming_mode:
            # Return generator instead of loading all data
            def token_stream():
                dataset = Dataset.get(dataset_name)
                total_docs = sum(1 for _ in dataset)
                
                dataset = Dataset.get(dataset_name)
                for doc_id, document in enumerate(dataset):
                    # Check if document belongs to requested split
                    doc_split = get_document_split(doc_id, total_docs, train_ratio, val_ratio, seed)
                    
                    if doc_split == split:
                        # Issue #10: Use preprocessed data directly (already has BOS/EOS tokens)
                        # or preprocess if not using stored preprocessed datasets
                        if use_preprocessed:
                            # Preprocessed data already has BOS/EOS tokens, use directly
                            processed_doc = document
                        else:
                            # Not preprocessed, use UnifiedPreprocessor
                            if unified_preprocessor is None:
                                unified_preprocessor = Preprocessor.get("unified")
                            processed_doc = unified_preprocessor(document)
                        
                        encoding = tokenizer(processed_doc)
                        ids = encoding['input_ids'].tolist()
                        tokens = ids[0] if isinstance(ids[0], list) else ids
                        yield tokens
            
            return token_stream(), vocab_size, vocab
        else:
            # Original behavior for backward compatibility

            all_token_ids = get_token_ids() 
            return all_token_ids, vocab_size, vocab
>>>>>>> Stashed changes
    
    # For neural models, check if dataset is large or small
    elif model_type in ["ffnn", "rnn"]:        
        # Large dataset: Use streaming approach
        logger.info("Using STREAMING approach for large dataset")
        
<<<<<<< Updated upstream
=======
        dataset = Dataset.get(dataset_name)
        
        # Issue #6: Always use StreamingDataset - removed ChunkedDataset
        # Use streaming approach for ALL datasets (both small and large)
        # force_streaming parameter kept for backward compatibility but no longer needed
        if force_streaming:
            logger.info("Force streaming enabled (Issue #6: All datasets now use streaming)")
        logger.info("Using STREAMING approach for dataset (Issue #6: ChunkedDataset removed)")
        
>>>>>>> Stashed changes
        # Create streaming dataset based on model type
        if model_type == "ffnn":
            if context_size is None:
                raise ValueError("context_size must be provided for FFNN")
            
            streaming_dataset = StreamingDataset(
<<<<<<< Updated upstream
                dataset_name, tokenizer, model_type, context_size=context_size
            )
            
        elif model_type == "rnn":
            streaming_dataset = StreamingDataset(
                dataset_name, tokenizer, model_type, seq_length=seq_length
            )
            
        # For RNN, maintain sequential order (disable shuffling)
        shuffle = model_type != "rnn"
        data_loader = DataLoader(streaming_dataset, batch_size=batch_size, shuffle=shuffle)
        return data_loader, vocab_size, vocab
            
        # else:
        #     # Small dataset: Use chunking approach
        #     logger.info("Using CHUNKING approach for small dataset")
            
        #     # Process all documents and collect token IDs
        #     all_token_ids = get_token_ids()
            
        #     # Create dataset based on model type
        #     if model_type == "ffnn":
        #         if context_size is None:
        #             raise ValueError("context_size must be provided for FFNN")
        #         train_dataset = ChunkedDataset(all_token_ids, mode="ffnn", context_size=context_size)
        #     else:  # model_type == "rnn"
        #         if seq_length is None:
        #             raise ValueError("seq_length must be provided for RNN")
        #         train_dataset = ChunkedDataset(all_token_ids, mode="rnn", seq_length=seq_length)
                
        #     # For RNN, maintain sequential order (disable shuffling)
        #     shuffle = model_type != "rnn"
        #     data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
        #     return data_loader, vocab_size, vocab
=======
                dataset_name=dataset_name,
                tokenizer=tokenizer,
                mode="ffnn",
                context_size=context_size,
                vocab=vocab,
                split=split,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                seed=seed
            )
        else:  # model_type == "rnn"
            if seq_length is None:
                raise ValueError("seq_length must be provided for RNN")
            
            streaming_dataset = StreamingDataset(
                dataset_name=dataset_name,
                tokenizer=tokenizer,
                mode="rnn",
                seq_length=seq_length,
                vocab=vocab,
                split=split,
                train_ratio=train_ratio,
                val_ratio=val_ratio,
                seed=seed
            )
        
        # For IterableDataset (StreamingDataset), shuffle must be False or not specified
        # PyTorch doesn't allow shuffle=True with IterableDataset
        if not TORCH_AVAILABLE:
            raise ImportError("torch is required for data preparation with neural models. Install it with: pip install torch")
        # StreamingDataset is an IterableDataset, so shuffle must be False
        data_loader = DataLoader(streaming_dataset, batch_size=batch_size, shuffle=False)
        return data_loader, vocab_size, vocab
>>>>>>> Stashed changes
    
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477


class ShakespeareDataset(Dataset):
    """The Complete Works of William Shakespeare (Issue #15: Uses full dataset).
    
    Size: 4.2M (full dataset)
    Genre: Plays
    Source: https://www.gutenberg.org/ebooks/100
    """
    dataset_name = "shakespeare"

    def __init__(self):
        super().__init__()
        # Issue #10: Enhanced preprocessing with paragraph-based storage
        from lm_system.processing.preprocessed_datasets import (
            is_preprocessed, load_preprocessed_dataset, save_preprocessed_dataset, get_raw_path
        )
        
        if is_preprocessed(self.dataset_name):
            # Load preprocessed dataset from datasets/preprocessed/
            self.text = load_preprocessed_dataset(self.dataset_name)
            logger.info(f"[OK] Loaded preprocessed {self.dataset_name} dataset")
        else:
            # Load raw dataset from datasets/raw/, preprocess, and save
            raw_file_path = get_raw_path(self.dataset_name)
            
            # Fallback: Try old location for backward compatibility
            if not raw_file_path.exists():
                old_full_path = cfg.DATA_PATH / self.dataset_name / "shakespeare.txt"
                old_tiny_path = cfg.DATA_PATH / self.dataset_name / "tiny_shakespeare.txt"
                old_path = old_full_path if old_full_path.exists() else old_tiny_path
                if old_path.exists():
                    logger.warning(f"Using old dataset location: {old_path}. Please move to {raw_file_path}")
                    raw_file_path = old_path
            
            try:
                raw_text = open(raw_file_path, encoding='utf-8').read()
                logger.info(f"Loaded raw {self.dataset_name} dataset from {raw_file_path}")
                
                # Use ParagraphPreprocessor for enhanced preprocessing
                preprocessor = Preprocessor.get("paragraph")
                self.text = preprocessor(raw_text, dataset_name=self.dataset_name)
                
                # Save preprocessed dataset to datasets/preprocessed/
                save_preprocessed_dataset(self.dataset_name, self.text)
                logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset")
            except Exception as e:
                logger.error(f"Failed to load/preprocess Shakespeare dataset: {str(e)}")
                self.text = ""
        
        # Split into documents by paragraphs (single \n, each line is a paragraph)
        # Each paragraph starts with [BOS] and ends with [EOS]
        self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
        self.current_index = 0

    def __iter__(self):
        self.current_index = 0
        return self

    def __next__(self):
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration

    @classmethod
    def is_available(cls):
        file_path = cfg.DATA_PATH / cls.dataset_name / "tiny_shakespeare.txt"
        return file_path.exists()


class LoremIpsumDataset(Dataset):
    """A small test dataset of lorem ipsum text.
    Size: 29K
    Genre: Lorem Ipsum
    Source: https://www.lipsum.com/
    """
    dataset_name = "loremipsum"

    def __init__(self):
        super().__init__()
        # Issue #10: Enhanced preprocessing with paragraph-based storage
        from lm_system.processing.preprocessed_datasets import (
            is_preprocessed, load_preprocessed_dataset, save_preprocessed_dataset, get_raw_path
        )
        
        if is_preprocessed(self.dataset_name):
            # Load preprocessed dataset from datasets/preprocessed/
            self.text = load_preprocessed_dataset(self.dataset_name)
            logger.info(f"[OK] Loaded preprocessed {self.dataset_name} dataset")
        else:
            # Load raw dataset from datasets/raw/, preprocess, and save
            raw_file_path = get_raw_path(self.dataset_name)
            
            # Fallback: Try alternative filenames in raw folder
            if not raw_file_path.exists():
                raw_folder = cfg.DATA_PATH / self.dataset_name / "raw"
                # Try common alternative filenames
                alternative_names = ["lorem-ipsum.txt", "loremipsum.txt"]
                for alt_name in alternative_names:
                    alt_path = raw_folder / alt_name
                    if alt_path.exists():
                        logger.info(f"Using alternative filename: {alt_path}")
                        raw_file_path = alt_path
                        break
                
                # Try old location for backward compatibility
                if not raw_file_path.exists():
                    old_path = cfg.DATA_PATH / self.dataset_name / "lorem-ipsum.txt"
                    if old_path.exists():
                        logger.warning(f"Using old dataset location: {old_path}. Please move to {raw_file_path}")
                        raw_file_path = old_path
            
            try:
                raw_text = open(raw_file_path, encoding='utf-8').read()
                logger.info(f"Loaded raw {self.dataset_name} dataset from {raw_file_path}")
                
                # Use ParagraphPreprocessor for enhanced preprocessing
                preprocessor = Preprocessor.get("paragraph")
                self.text = preprocessor(raw_text, dataset_name=self.dataset_name)
                
                # Save preprocessed dataset to datasets/preprocessed/
                save_preprocessed_dataset(self.dataset_name, self.text)
                logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset")
            except Exception as e:
                logger.error(f"Failed to load/preprocess LoremIpsum dataset: {str(e)}")
                self.text = ""
        
        # Split into documents by paragraphs (single \n, each line is a paragraph)
        # Each paragraph starts with [BOS] and ends with [EOS]
        self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
        self.current_index = 0

    def __iter__(self):
        """Make the dataset iterable"""
        self.current_index = 0
        return self

    def __next__(self):
        """Return the next document"""
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration

    @classmethod
    def is_available(cls):
        """ Check if the static/prepared resources to load this dataset are available """
        return (cfg.DATA_PATH / cls.dataset_name / "lorem-ipsum.txt").exists()
    

class WikiDataset(Dataset):
    """Full Wikipedia dataset (Issue #15: Replaces WikiSampleDataset).
    
    Uses the full Wikipedia dataset file. Falls back to sample if full dataset not available.
    Can operate in both streaming and preloaded modes depending on system capacity.
    Size: ~14.59 GB (full dataset)
    """
    dataset_name = "wikipedia"

    def __init__(self, streaming=True):
        super().__init__()
        # Try multiple possible file names
        self.file_path = None
        possible_paths = [
            cfg.DATA_PATH / self.dataset_name / "raw" / "wiki_cleaned_output_final.txt",
            cfg.DATA_PATH / self.dataset_name / "raw" / "wikipedia.txt",
            cfg.DATA_PATH / self.dataset_name / "wikipedia.txt",
            cfg.DATA_PATH / self.dataset_name / "wiki_cleaned_output_final.txt",
        ]
        
        for path in possible_paths:
            if path.exists():
                self.file_path = path
                break
        
        self.current_index = 0

        if not self.file_path or not self.file_path.exists():
            logger.error(f"Wikipedia file not found. Tried: {possible_paths}")
            self.text = ""
            self.documents = []
            self.streaming = streaming
            return

        # Issue #10: Check for preprocessed file first, even in streaming mode
        from lm_system.processing.preprocessed_datasets import (
            is_preprocessed, load_preprocessed_dataset, save_preprocessed_dataset, get_raw_path, get_preprocessed_path
        )
        
        # If preprocessed file exists, we can use it
        if is_preprocessed(self.dataset_name):
            # Preprocessed file exists - use it
            if not streaming:
                # Non-streaming: load into memory
                self.text = load_preprocessed_dataset(self.dataset_name)
                # Split by single newline, each line starting with [BOS] is a paragraph
                self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
                logger.info(f"[OK] Loaded preprocessed {self.dataset_name} dataset")
            else:
                # Streaming: use preprocessed file for streaming (not raw file)
                preprocessed_path = get_preprocessed_path(self.dataset_name)
                self.file_path = preprocessed_path
                logger.info(f"[OK] Preprocessed {self.dataset_name} dataset exists, streaming from preprocessed file")
            self.streaming = streaming
            return
        
        # Preprocessed file doesn't exist - need to create it
        # Force non-streaming mode to preprocess and save (even if streaming=True was requested)
        logger.info(f"Preprocessed {self.dataset_name} dataset not found. Preprocessing and saving...")
        
        # Load raw dataset from datasets/raw/, preprocess, and save
        raw_file_path = get_raw_path(self.dataset_name)
        
        # Fallback: Try actual file names in raw folder
        if not raw_file_path.exists():
            # Check for wiki_cleaned_output_final.txt in raw folder
            actual_path = cfg.DATA_PATH / self.dataset_name / "raw" / "wiki_cleaned_output_final.txt"
            if actual_path.exists():
                logger.info(f"Using actual file location: {actual_path}")
                raw_file_path = actual_path
            else:
                # Try old location for backward compatibility
                old_full_path = cfg.DATA_PATH / self.dataset_name / "wikipedia.txt"
                old_sample_path = cfg.DATA_PATH / self.dataset_name / "wikipedia_sample.txt"
                old_path = old_full_path if old_full_path.exists() else old_sample_path
                if old_path.exists():
                    logger.warning(f"Using old dataset location: {old_path}. Please move to {raw_file_path}")
                    raw_file_path = old_path
        
        try:
            # Check file size - if too large, use chunked processing
            file_size_mb = raw_file_path.stat().st_size / (1024 * 1024)
            logger.info(f"Raw file size: {file_size_mb:.2f} MB")
            
            if file_size_mb > 500:  # Files > 500MB use chunked processing
                logger.info("File is large - using chunked preprocessing")
                from lm_system.processing.chunked_preprocessor import preprocess_large_file_chunked
                from lm_system.processing.preprocessed_datasets import get_preprocessed_path
                
                output_path = get_preprocessed_path(self.dataset_name)
                preprocess_large_file_chunked(raw_file_path, output_path, self.dataset_name)
                
                # For large files, even if streaming=False, we can't load entire file into memory
                # Check preprocessed file size - if > 2GB, force streaming mode
                preprocessed_path = get_preprocessed_path(self.dataset_name)
                preprocessed_size_mb = preprocessed_path.stat().st_size / (1024 * 1024)
                
                if streaming or preprocessed_size_mb > 2000:  # > 2GB, force streaming
                    # Use preprocessed file for streaming (not raw file)
                    self.text = None
                    self.documents = None
                    # Update file_path to point to preprocessed file for streaming
                    self.file_path = preprocessed_path
                    if preprocessed_size_mb > 2000 and not streaming:
                        logger.info(f"Preprocessed file is {preprocessed_size_mb:.2f} MB - too large to load into memory. Using streaming mode.")
                        self.streaming = True
                else:
                    # Small enough to load into memory
                    try:
                        self.text = load_preprocessed_dataset(self.dataset_name)
                        # Split by single newline, each line starting with [BOS] is a paragraph
                        self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
                    except MemoryError:
                        # If memory error, fall back to streaming
                        logger.warning(f"MemoryError loading preprocessed file. Switching to streaming mode.")
                        self.text = None
                        self.documents = None
                        self.file_path = preprocessed_path
                        self.streaming = True
                logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset (chunked)")
            else:
                # Small enough to load into memory
                logger.info("Loading dataset for preprocessing (full file read)")
                with open(raw_file_path, encoding='utf-8', errors='replace') as f:
                    raw_text = f.read()
                logger.info(f"Loaded raw {self.dataset_name} dataset from {raw_file_path}")
                
                # Use ParagraphPreprocessor for enhanced preprocessing
                preprocessor = Preprocessor.get("paragraph")
                self.text = preprocessor(raw_text, dataset_name=self.dataset_name)
                
                # Save preprocessed dataset to datasets/preprocessed/
                save_preprocessed_dataset(self.dataset_name, self.text)
                logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset")
            
            # After preprocessing, respect streaming mode (may have been auto-set above)
            if not self.streaming:
                # Non-streaming: keep in memory
                if self.text:
                    # Split by single newline, each line starting with [BOS] is a paragraph
                    self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")]
            else:
                # Streaming: clear from memory, will load on-demand
                # Update file_path to point to preprocessed file for streaming
                if self.file_path != get_preprocessed_path(self.dataset_name):
                    self.file_path = get_preprocessed_path(self.dataset_name)
                self.text = None
                self.documents = None
        except Exception as e:
            logger.error(f"Failed to load/preprocess Wiki dataset: {str(e)}")
            self.text = ""
            self.documents = []
            self.streaming = streaming

    def __iter__(self):
        if self.streaming:
            return self._stream_documents()
        else:
            self.current_index = 0
            return self

    def __next__(self):
        if self.streaming:
            # This shouldn't be called when streaming (iterator handles it)
            raise StopIteration
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration
    
    def _stream_documents(self):
        """Stream documents line-by-line for large files."""
        try:
            with open(self.file_path, encoding='utf-8', errors='replace') as f:
                buffer = []
                for line in f:
                    if line.strip() == "":
                        if buffer:
                            yield "\n".join(buffer)
                            buffer = []
                    else:
                        buffer.append(line.strip())
                if buffer:
                    yield "\n".join(buffer)
        except Exception as e:
            logger.error(f"Streaming failed for Wikipedia dataset: {str(e)}")
            return

    @classmethod
    def is_available(cls):
        """Check if Wikipedia dataset file exists in any possible location."""
        possible_paths = [
            cfg.DATA_PATH / cls.dataset_name / "raw" / "wiki_cleaned_output_final.txt",
            cfg.DATA_PATH / cls.dataset_name / "raw" / "wikipedia.txt",
            cfg.DATA_PATH / cls.dataset_name / "wikipedia.txt",
            cfg.DATA_PATH / cls.dataset_name / "wiki_cleaned_output_final.txt",
            cfg.DATA_PATH / cls.dataset_name / "wikipedia_sample.txt",
        ]
        return any(path.exists() for path in possible_paths)


class WikiSampleDataset(Dataset):
    """DEPRECATED: Use WikiDataset instead (Issue #15).
    
    This class is kept for backward compatibility but should not be used.
    """
    dataset_name = "wikipedia_sample"  # Changed to avoid conflicts

    def __init__(self):
        super().__init__()
        logger.warning("WikiSampleDataset is DEPRECATED. Use WikiDataset instead (Issue #15)")
        file_path = cfg.DATA_PATH / "wikipedia" / "wikipedia_sample.txt"
        try:
            with open(file_path, encoding='utf-8') as f:
                self.text = f.read()
            # Split by single newline, each line starting with [BOS] is a paragraph
            self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
            self.current_index = 0
        except Exception as e:
            logger.error(f"Failed to load Wiki sample dataset: {str(e)}")
            self.text = ""
            self.documents = []
            self.current_index = 0

    def __iter__(self):
        self.current_index = 0
        return self

    def __next__(self):
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration

    @classmethod
    def is_available(cls):
        return False  # Hide from UI
    

class WikiCleanedDataset(Dataset):
    """Full cleaned Wikipedia dataset (Issue #15: Replaces WikiSampleCleanedDataset).
    
    Uses the full cleaned Wikipedia dataset file. Falls back to sample if full dataset not available.
    """
    dataset_name = "wiki_cleaned"

    def __init__(self):
        super().__init__()
        # Issue #10: Enhanced preprocessing with paragraph-based storage
        from lm_system.processing.preprocessed_datasets import (
            is_preprocessed, load_preprocessed_dataset, save_preprocessed_dataset, get_raw_path
        )
        
        if is_preprocessed(self.dataset_name):
            # Load preprocessed dataset from datasets/preprocessed/
            self.text = load_preprocessed_dataset(self.dataset_name)
            logger.info(f"[OK] Loaded preprocessed {self.dataset_name} dataset")
        else:
            # Load raw dataset from datasets/raw/, preprocess, and save
            raw_file_path = get_raw_path(self.dataset_name)
            
            # Fallback: Try old location for backward compatibility
            if not raw_file_path.exists():
                old_full_path = cfg.DATA_PATH / "wikipedia" / "cleaned_wiki.txt"
                old_sample_path = cfg.DATA_PATH / "sample" / "cleaned_sample_wiki.txt"
                old_path = old_full_path if old_full_path.exists() else old_sample_path
                if old_path.exists():
                    logger.warning(f"Using old dataset location: {old_path}. Please move to {raw_file_path}")
                    raw_file_path = old_path
            
            try:
                with open(raw_file_path, encoding='utf-8') as f:
                    raw_text = f.read()
                logger.info(f"Loaded raw {self.dataset_name} dataset from {raw_file_path}")
                
                # Use ParagraphPreprocessor for enhanced preprocessing
                preprocessor = Preprocessor.get("paragraph")
                self.text = preprocessor(raw_text, dataset_name=self.dataset_name)
                
                # Save preprocessed dataset to datasets/preprocessed/
                save_preprocessed_dataset(self.dataset_name, self.text)
                logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset")
            except Exception as e:
                logger.error(f"Failed to load/preprocess cleaned Wiki dataset: {str(e)}")
                self.text = ""
        
        # Split into documents by paragraphs (single \n, each line is a paragraph)
        # Each paragraph starts with [BOS] and ends with [EOS]
        self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
        self.current_index = 0

    def __iter__(self):
        self.current_index = 0
        return self

    def __next__(self):
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration

    @classmethod
    def is_available(cls):
        full_file = cfg.DATA_PATH / "wikipedia" / "cleaned_wiki.txt"
        sample_file = cfg.DATA_PATH / "sample" / "cleaned_sample_wiki.txt"
        return full_file.exists() or sample_file.exists()
    

class WikiSampleCleanedDataset(Dataset):
    """DEPRECATED: Use WikiCleanedDataset instead (Issue #15).
    
    This class is kept for backward compatibility but should not be used.
    """
    dataset_name = "sample_cleaned"  # Changed to avoid conflicts

    def __init__(self):
        super().__init__()
        logger.warning("WikiSampleCleanedDataset is DEPRECATED. Use WikiCleanedDataset instead (Issue #15)")
        file_path = cfg.DATA_PATH / "sample" / "cleaned_sample_wiki.txt"
        try:
            with open(file_path, encoding='utf-8') as f:
                self.text = f.read()
            self.documents = [self.text]
            self.current_index = 0
        except Exception as e:
            logger.error(f"Failed to load cleaned sample Wiki dataset: {str(e)}")
            self.text = ""
            self.documents = []
            self.current_index = 0

    def __iter__(self):
        self.current_index = 0
        return self

    def __next__(self):
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration

    @classmethod
    def is_available(cls):
        return False  # Hide from UI


class GutenbergDataset(Dataset):
    """Full Gutenberg dataset (Issue #15: Renamed from GutenbergSampleDataset).
    
    The Gutenberg dataset (cleaned final version).
    Can operate in both streaming and preloaded modes depending on system capacity.
    Size: ~18 GB (full dataset)
    """
    dataset_name = "gutenberg"

    def __init__(self, streaming=True):
        super().__init__()
        self.streaming = streaming
        # Try multiple possible file locations
        self.file_path = None
        possible_paths = [
            cfg.DATA_PATH / self.dataset_name / "raw" / "gutenberg_cleaned_final.txt",
            cfg.DATA_PATH / self.dataset_name / "gutenberg_cleaned_final.txt",
            cfg.DATA_PATH / self.dataset_name / "raw" / "gutenberg.txt",
        ]
        
        for path in possible_paths:
            if path.exists():
                self.file_path = path
                break
        
        self.current_index = 0

        if not self.file_path or not self.file_path.exists():
            logger.error(f"Gutenberg file not found. Tried: {possible_paths}")
            self.text = ""
            self.documents = []
            return

<<<<<<< HEAD
        if not streaming:
            try:
                logger.info("Loading Gutenberg dataset in PRELOADED mode (full file read)")
                self.text = ""
                self.documents = []

                with open(self.file_path, encoding='utf-8', errors='replace') as f:
                    buffer = []
                    for line in f:
                        if line.strip() == "":
                            if buffer:
                                self.documents.append("\n".join(buffer))
                                buffer = []
                        else:
                            buffer.append(line.strip())

                    if buffer:
                        self.documents.append("\n".join(buffer))

                self.text = "\n\n".join(self.documents)
                logger.info(f"Loaded {len(self.documents)} documents from {self.file_path}")

            except Exception as e:
                logger.error(f"Failed to load Gutenberg dataset: {str(e)}")
                self.text = ""
                self.documents = []
        else:
            logger.info("Initialized Gutenberg dataset in STREAMING mode (lazy file access)")
            self.text = None
            self.documents = None
=======
        # Issue #10: Check for preprocessed file first, even in streaming mode
        from lm_system.processing.preprocessed_datasets import (
            is_preprocessed, load_preprocessed_dataset, save_preprocessed_dataset, get_raw_path, get_preprocessed_path
        )
        
        # If preprocessed file exists, we can use it (even in streaming mode for loading)
        if is_preprocessed(self.dataset_name):
            # Preprocessed file exists - use it
            if not streaming:
                # Non-streaming: load into memory
                self.text = load_preprocessed_dataset(self.dataset_name)
                # Split by single newline, each line starting with [BOS] is a paragraph
                self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
                logger.info(f"[OK] Loaded preprocessed {self.dataset_name} dataset")
            else:
                # Streaming: use preprocessed file for streaming (not raw file)
                preprocessed_path = get_preprocessed_path(self.dataset_name)
                self.file_path = preprocessed_path
                logger.info(f"[OK] Preprocessed {self.dataset_name} dataset exists, streaming from preprocessed file")
            self.streaming = streaming
            return
        
        # Preprocessed file doesn't exist - need to create it
        # Force non-streaming mode to preprocess and save (even if streaming=True was requested)
        logger.info(f"Preprocessed {self.dataset_name} dataset not found. Preprocessing and saving...")
        
        # Load raw dataset from datasets/raw/, preprocess, and save
        raw_file_path = get_raw_path(self.dataset_name)
        
        # Fallback: Try actual file names in raw folder
        if not raw_file_path.exists():
            # Check for gutenberg_cleaned_final.txt in raw folder
            actual_path = cfg.DATA_PATH / self.dataset_name / "raw" / "gutenberg_cleaned_final.txt"
            if actual_path.exists():
                logger.info(f"Using actual file location: {actual_path}")
                raw_file_path = actual_path
            else:
                # Try old location for backward compatibility
                old_path = cfg.DATA_PATH / self.dataset_name / "gutenberg_cleaned_final.txt"
                if old_path.exists():
                    logger.warning(f"Using old dataset location: {old_path}. Please move to {raw_file_path}")
                    raw_file_path = old_path
        
        try:
            # Check file size - if too large, use chunked processing
            file_size_mb = raw_file_path.stat().st_size / (1024 * 1024)
            logger.info(f"Raw file size: {file_size_mb:.2f} MB")
            
            if file_size_mb > 500:  # Files > 500MB use chunked processing
                logger.info("File is large - using chunked preprocessing")
                from lm_system.processing.chunked_preprocessor import preprocess_large_file_chunked
                from lm_system.processing.preprocessed_datasets import get_preprocessed_path
                
                output_path = get_preprocessed_path(self.dataset_name)
                # Use batch size of 5000 paragraphs for Gutenberg dataset
                # Reduce max_chunk_mb to 200 MB to avoid processing overly large batches
                # (5000 paragraphs is the target, but we cap at 200 MB to keep preprocessing efficient)
                preprocess_large_file_chunked(
                    raw_file_path, 
                    output_path, 
                    self.dataset_name,
                    batch_size_paragraphs=5000,
                    max_chunk_mb=200  # Reduced from 500 MB to make batches more manageable
                )
                
                # For large files, even if streaming=False, we can't load entire file into memory
                # Check preprocessed file size - if > 2GB, force streaming mode
                preprocessed_path = get_preprocessed_path(self.dataset_name)
                preprocessed_size_mb = preprocessed_path.stat().st_size / (1024 * 1024)
                
                if streaming or preprocessed_size_mb > 2000:  # > 2GB, force streaming
                    # Use preprocessed file for streaming (not raw file)
                    self.text = None
                    self.documents = None
                    # Update file_path to point to preprocessed file for streaming
                    self.file_path = preprocessed_path
                    if preprocessed_size_mb > 2000 and not streaming:
                        logger.info(f"Preprocessed file is {preprocessed_size_mb:.2f} MB - too large to load into memory. Using streaming mode.")
                        self.streaming = True
                else:
                    # Small enough to load into memory
                    try:
                        self.text = load_preprocessed_dataset(self.dataset_name)
                        # Split by single newline, each line starting with [BOS] is a paragraph
                        self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
                    except MemoryError:
                        # If memory error, fall back to streaming
                        logger.warning(f"MemoryError loading preprocessed file. Switching to streaming mode.")
                        self.text = None
                        self.documents = None
                        self.file_path = preprocessed_path
                        self.streaming = True
                logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset (chunked)")
            else:
                # Small enough to load into memory
                logger.info("Loading dataset for preprocessing (full file read)")
                with open(raw_file_path, encoding='utf-8', errors='replace') as f:
                    raw_text = f.read()
                logger.info(f"Loaded raw {self.dataset_name} dataset from {raw_file_path}")
                
                # Use ParagraphPreprocessor for enhanced preprocessing
                preprocessor = Preprocessor.get("paragraph")
                self.text = preprocessor(raw_text, dataset_name=self.dataset_name)
                
                # Save preprocessed dataset to datasets/preprocessed/
                save_preprocessed_dataset(self.dataset_name, self.text)
                logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset")
            
            # After preprocessing, respect streaming mode (may have been auto-set above)
            if not self.streaming:
                # Non-streaming: keep in memory
                if self.text:
                    # Split by single newline, each line starting with [BOS] is a paragraph
                    self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")]
            else:
                # Streaming: clear from memory, will load on-demand
                # Update file_path to point to preprocessed file for streaming
                if self.file_path != get_preprocessed_path(self.dataset_name):
                    self.file_path = get_preprocessed_path(self.dataset_name)
                self.text = None
                self.documents = None
        except Exception as e:
            logger.error(f"Failed to load/preprocess Gutenberg dataset: {str(e)}")
            self.text = ""
            self.documents = []
            self.streaming = streaming
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477

    def __iter__(self):
        if self.streaming:
            return self._stream_documents()
        else:
            self.current_index = 0
            return self

    def __next__(self):
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration

    def _stream_documents(self):
        try:
            with open(self.file_path, encoding='utf-8', errors='replace') as f:
                buffer = []
                for line in f:
                    if line.strip() == "":
                        if buffer:
                            yield "\n".join(buffer)
                            buffer = []
                    else:
                        buffer.append(line.strip())
                if buffer:
                    yield "\n".join(buffer)
        except Exception as e:
            logger.error(f"Streaming failed for Gutenberg dataset: {str(e)}")
            return

    @classmethod
    def is_available(cls):
        file_path = cfg.DATA_PATH / cls.dataset_name / "gutenberg_cleaned_final.txt"
        return file_path.exists()


class GutenbergSampleDataset(Dataset):
    """DEPRECATED: Use GutenbergDataset instead (Issue #15).
    
    This class is kept for backward compatibility but should not be used.
    The full GutenbergDataset already uses the full dataset file.
    """
    dataset_name = "gutenberg_sample"  # Changed to avoid conflicts

    def __init__(self, streaming=True):
        super().__init__()
        logger.warning("GutenbergSampleDataset is DEPRECATED. Use GutenbergDataset instead (Issue #15)")
        # Simply delegate to GutenbergDataset
        self._gutenberg = GutenbergDataset(streaming=streaming)
        self.streaming = streaming

    def __iter__(self):
        return self._gutenberg.__iter__()

    def __next__(self):
        return self._gutenberg.__next__()

    @classmethod
    def is_available(cls):
        return False  # Hide from UI


class HarryPotterDataset(Dataset):
    """ The 7 Harry Potter books by J.K. Rowling, split by chapters (including preamble before first chapter heading as first document).
    Size: 7 MB
    Genre: Fiction
    Source: A private backup.
    """
    dataset_name = "harry-potter"

    def __init__(self):
        super().__init__()
        # Issue #10: Enhanced preprocessing with paragraph-based storage
        from lm_system.processing.preprocessed_datasets import (
            is_preprocessed, load_preprocessed_dataset, save_preprocessed_dataset, get_raw_path
        )
        
        if is_preprocessed(self.dataset_name):
            # Load preprocessed dataset from datasets/preprocessed/
            self.text = load_preprocessed_dataset(self.dataset_name)
            # Split into documents (chapters/paragraphs)
            # Split by single newline, each line starting with [BOS] is a paragraph
            self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
            logger.info(f"[OK] Loaded preprocessed {self.dataset_name} dataset ({len(self.documents)} documents)")
        else:
            # Load raw dataset from datasets/raw/, preprocess, and save
            raw_file_path = get_raw_path(self.dataset_name)
            
            # Check for raw files in new structure: datasets/{name}/raw/
            raw_folder = cfg.DATA_PATH / self.dataset_name / "raw"
            
            if raw_file_path.exists():
                # Single file exists at datasets/{name}/raw/{name}.txt
                try:
                    raw_text = open(raw_file_path, encoding='utf-8', errors='replace').read()
                    logger.info(f"Loaded raw {self.dataset_name} dataset from {raw_file_path}")
                except Exception as e:
                    logger.error(f"Failed to load raw {self.dataset_name} dataset: {str(e)}")
                    self.documents = []
                    self.current_index = 0
                    return
            elif raw_folder.exists() and list(raw_folder.glob("*.txt")):
                # Multiple files in raw folder - combine them
                logger.info(f"Found multiple files in {raw_folder}, combining them")
                raw_documents = []
                chapter_pattern = re.compile(r"\n{2,}CHAPTER [A-Z0-9' ]+\n", re.MULTILINE)

                for text_file in sorted(raw_folder.glob("*.txt")):
                    text = open(text_file, encoding='utf-8', errors='replace').read()
                    chapter_matches = list(chapter_pattern.finditer(text))
                    starts = [m.start() for m in chapter_matches]
                    chapters = []
                    if starts:
                        first_chapter_start = starts[0]
                        preamble = text[:first_chapter_start].strip()
                        if preamble:
                            chapters.append(preamble)
                        for i, start in enumerate(starts):
                            end = starts[i + 1] if i + 1 < len(starts) else len(text)
                            chapter_text = text[start:end].strip()
                            if chapter_text:
                                chapters.append(chapter_text)
                    else:
                        chapters = [text.strip()]
                    raw_documents.extend(chapters)
                    logger.debug(f"Loaded {text_file.name} ({len(chapters)} chapters)")
                
                raw_text = "\n\n".join(raw_documents)
                logger.info(f"Combined {len(list(raw_folder.glob('*.txt')))} files into one text")
            else:
                # Fallback: Try old location for backward compatibility
                old_path = cfg.DATA_PATH / self.dataset_name
                if old_path.exists() and list(old_path.glob("*.txt")):
                    logger.warning(f"Using old dataset location: {old_path}. Please move files to {raw_folder}")
                    raw_documents = []
                    chapter_pattern = re.compile(r"\n{2,}CHAPTER [A-Z0-9' ]+\n", re.MULTILINE)
                    for text_file in old_path.glob("*.txt"):
                        text = open(text_file, encoding='utf-8', errors='replace').read()
                        chapter_matches = list(chapter_pattern.finditer(text))
                        starts = [m.start() for m in chapter_matches]
                        chapters = []
                        if starts:
                            first_chapter_start = starts[0]
                            preamble = text[:first_chapter_start].strip()
                            if preamble:
                                chapters.append(preamble)
                            for i, start in enumerate(starts):
                                end = starts[i + 1] if i + 1 < len(starts) else len(text)
                                chapter_text = text[start:end].strip()
                                if chapter_text:
                                    chapters.append(chapter_text)
                        else:
                            chapters = [text.strip()]
                        raw_documents.extend(chapters)
                    raw_text = "\n\n".join(raw_documents)
                else:
                    logger.error(f"Raw dataset not found at {raw_file_path} or {raw_folder} or old location")
                    self.documents = []
                    self.current_index = 0
                    return
            
            try:
                # Use ParagraphPreprocessor for enhanced preprocessing
                preprocessor = Preprocessor.get("paragraph")
                self.text = preprocessor(raw_text, dataset_name=self.dataset_name)
                
                # Save preprocessed dataset to datasets/preprocessed/
                save_preprocessed_dataset(self.dataset_name, self.text)
                logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset")
                
                # Split preprocessed text back into documents
                # Split by single newline, each line starting with [BOS] is a paragraph
                self.documents = [line.strip() for line in self.text.split("\n") if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
            except Exception as e:
                logger.error(f"Failed to preprocess {self.dataset_name} dataset: {str(e)}")
                self.documents = []
        
        self.current_index = 0

    def __iter__(self):
        """Make the dataset iterable"""
        self.current_index = 0
        return self

    def __next__(self):
        """Return the next document (chapter)"""
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration

    @classmethod
    def is_available(cls):
        """Check if the dataset file exists in shared storage"""
        return (cfg.DATA_PATH / cls.dataset_name / "01-sorcers-stone.txt").exists()


class FinewikiDataset(Dataset):
    """Finewiki dataset - 662 text files.
    
    Finewiki is a large multi-file dataset containing 662 text files.
    Files are named: finewiki_en_part_0000.txt through finewiki_en_part_0661.txt
    
    Size: ~X GB (total across all files)
    Genre: Wikipedia-style articles
    Source: Finewiki corpus
    
    This dataset uses multi-file chunked preprocessing to handle the large
    number of files efficiently without loading all files into memory.
    """
    dataset_name = "finewiki"
    
    def __init__(self, streaming=True):
        super().__init__()
        self.streaming = streaming
        self.current_index = 0
        
        # Issue #10: Enhanced preprocessing with paragraph-based storage
        from lm_system.processing.preprocessed_datasets import (
            is_preprocessed, load_preprocessed_dataset, 
            get_preprocessed_path, get_raw_path
        )
        
        # Step 1: Check if preprocessed file exists
        if is_preprocessed(self.dataset_name):
            # ✅ FAST PATH: Preprocessed file exists
            if not streaming:
                # Non-streaming: load into memory
                self.text = load_preprocessed_dataset(self.dataset_name)
                # Split by single newline, each line starting with [BOS] is a paragraph
                self.documents = [line.strip() for line in self.text.split("\n") 
                                 if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
                logger.info(f"[OK] Loaded preprocessed {self.dataset_name} dataset ({len(self.documents)} documents)")
            else:
                # Streaming: use preprocessed file for streaming
                preprocessed_path = get_preprocessed_path(self.dataset_name)
                self.file_path = preprocessed_path
                logger.info(f"[OK] Preprocessed {self.dataset_name} dataset exists, streaming from preprocessed file")
            return
        
        # ❌ SLOW PATH: Need to preprocess
        
        # Step 2: Collect all 662 files
        raw_folder = cfg.DATA_PATH / "finewiki" / "raw"
        
        if not raw_folder.exists():
            logger.error(f"Raw folder not found: {raw_folder}")
            logger.error(f"Please ensure all Finewiki files are in: {raw_folder}")
            logger.error(f"Expected files: finewiki_en_part_0000.txt through finewiki_en_part_0661.txt")
            self.text = ""
            self.documents = []
            return
        
        # Find all files matching pattern and sort numerically
        all_files = list(raw_folder.glob("finewiki_en_part_*.txt"))
        
        if not all_files:
            # Fallback: Check for single large file
            single_file_candidates = [
                raw_folder / "finewiki.txt",
                raw_folder / "finewiki_en.txt",
                raw_folder / "finewiki_combined.txt"
            ]
            single_file = None
            for candidate in single_file_candidates:
                if candidate.exists():
                    single_file = candidate
                    break
            
            # Also check for any .txt file if no specific candidates found
            if not single_file:
                all_txt_files = list(raw_folder.glob("*.txt"))
                if len(all_txt_files) == 1:
                    single_file = all_txt_files[0]
            
            if single_file:
                logger.info(f"No multiple Finewiki files found, but found single file: {single_file.name}")
                logger.info(f"Using single-file mode for preprocessing")
                file_paths = [single_file]
            else:
                logger.error(f"No Finewiki files found in {raw_folder}")
                logger.error(f"Expected files matching pattern: finewiki_en_part_*.txt")
                logger.error(f"Or a single large file: finewiki.txt, finewiki_en.txt, or finewiki_combined.txt")
                self.text = ""
                self.documents = []
                return
        else:
            # Sort files numerically by the part number
            def extract_part_number(file_path: Path) -> int:
                """Extract the numeric part from filename (e.g., 0000 from finewiki_en_part_0000.txt)"""
                try:
                    # Get the part number from filename
                    stem = file_path.stem  # e.g., "finewiki_en_part_0000"
                    part_str = stem.split('_')[-1]  # e.g., "0000"
                    return int(part_str)
                except (ValueError, IndexError):
                    # Fallback: sort by filename
                    return 0
            
            file_paths = sorted(all_files, key=extract_part_number)
            logger.info(f"Found {len(file_paths)} Finewiki files to process")
            logger.info(f"First file: {file_paths[0].name}")
            if len(file_paths) > 1:
                logger.info(f"Last file: {file_paths[-1].name}")
        
        # Step 3: Use multi-file chunked preprocessing
        try:
            from lm_system.processing.chunked_preprocessor import (
                preprocess_multiple_files_chunked
            )
            
            output_path = get_preprocessed_path(self.dataset_name)
            
            logger.info(f"Starting multi-file chunked preprocessing for Finewiki...")
            logger.info(f"  Input: {len(file_paths)} files")
            logger.info(f"  Output: {output_path}")
            logger.info(f"  This may take 1-3 hours depending on file sizes...")
            
            # Process all 662 files sequentially using chunked preprocessing
            preprocess_multiple_files_chunked(
                raw_file_paths=file_paths,
                output_file_path=output_path,
                dataset_name="finewiki",
                batch_size_paragraphs=1000,
                max_chunk_mb=500,
                overlap_size=10,
                preprocessor_type="auto",
                enable_checkpoint=True,
                enable_statistics=True,
                enable_validation=True,
            )
            
            # Step 4: After preprocessing, load the result
            if is_preprocessed(self.dataset_name):
                if not streaming:
                    # Non-streaming: load into memory
                    self.text = load_preprocessed_dataset(self.dataset_name)
                    self.documents = [line.strip() for line in self.text.split("\n") 
                                     if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
                    logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset ({len(self.documents)} documents)")
                else:
                    # Streaming: use preprocessed file
                    self.file_path = get_preprocessed_path(self.dataset_name)
                    self.text = None
                    self.documents = None
                    logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset (streaming mode)")
            else:
                logger.error(f"Preprocessing completed but preprocessed file not found at {output_path}")
                self.text = ""
                self.documents = []
        
        except Exception as e:
            logger.error(f"Failed to preprocess Finewiki dataset: {str(e)}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            self.text = ""
            self.documents = []
    
    def __iter__(self):
        """Make the dataset iterable"""
        if self.streaming:
            return self._stream_documents()
        else:
            self.current_index = 0
            return self
    
    def __next__(self):
        """Return the next document"""
        if self.streaming:
            raise StopIteration  # Streaming handled by iterator
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration
    
    def _stream_documents(self):
        """Stream documents line-by-line for large files."""
        if not hasattr(self, 'file_path') or not self.file_path:
            return
        
        try:
            with open(self.file_path, encoding='utf-8', errors='replace') as f:
                for line in f:
                    line = line.strip()
                    if line and line.startswith("[BOS]"):
                        yield line
        except Exception as e:
            logger.error(f"Streaming failed for Finewiki dataset: {str(e)}")
            return
    
    @classmethod
    def is_available(cls):
        """Check if Finewiki dataset files exist in shared storage"""
        raw_folder = cfg.DATA_PATH / "finewiki" / "raw"
        if not raw_folder.exists():
            return False
        # Check for multiple files
        files = list(raw_folder.glob("finewiki_en_part_*.txt"))
        if len(files) > 0:
            return True
        # Check for single large file as fallback
        single_file_candidates = [
            raw_folder / "finewiki.txt",
            raw_folder / "finewiki_en.txt",
            raw_folder / "finewiki_combined.txt"
        ]
        for candidate in single_file_candidates:
            if candidate.exists():
                return True
        # Check for any single .txt file
        all_txt_files = list(raw_folder.glob("*.txt"))
        return len(all_txt_files) > 0


class GutenbergBooksDataset(Dataset):
    """Gutenberg Books dataset - ~14,109 text files.
    
    This is a large multi-file dataset containing thousands of books from
    Project Gutenberg. Each book is stored as a separate text file.
    
    Size: ~X GB (total across all files)
    Genre: Various (literature, non-fiction, etc.)
    Source: Project Gutenberg
    
    Note: This is different from the existing "gutenberg" dataset which is
    a single large file. This dataset contains individual book files.
    
    This dataset uses multi-file chunked preprocessing to handle the large
    number of files efficiently without loading all files into memory.
    """
    dataset_name = "gutenberg-books"
    
    def __init__(self, streaming=True):
        super().__init__()
        self.streaming = streaming
        self.current_index = 0
        
        # Issue #10: Enhanced preprocessing with paragraph-based storage
        from lm_system.processing.preprocessed_datasets import (
            is_preprocessed, load_preprocessed_dataset, 
            get_preprocessed_path, get_raw_path
        )
        
        # Step 1: Check if preprocessed file exists
        if is_preprocessed(self.dataset_name):
            # ✅ FAST PATH: Preprocessed file exists
            if not streaming:
                # Non-streaming: load into memory
                self.text = load_preprocessed_dataset(self.dataset_name)
                # Split by single newline, each line starting with [BOS] is a paragraph
                self.documents = [line.strip() for line in self.text.split("\n") 
                                 if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
                logger.info(f"[OK] Loaded preprocessed {self.dataset_name} dataset ({len(self.documents)} documents)")
            else:
                # Streaming: use preprocessed file for streaming
                preprocessed_path = get_preprocessed_path(self.dataset_name)
                self.file_path = preprocessed_path
                logger.info(f"[OK] Preprocessed {self.dataset_name} dataset exists, streaming from preprocessed file")
            return
        
        # ❌ SLOW PATH: Need to preprocess
        
        # Step 2: Collect all text files
        raw_folder = cfg.DATA_PATH / "gutenberg-books" / "raw"
        
        if not raw_folder.exists():
            logger.error(f"Raw folder not found: {raw_folder}")
            logger.error(f"Please ensure all Gutenberg book files are in: {raw_folder}")
            logger.error(f"Expected: All *.txt files in the raw folder")
            self.text = ""
            self.documents = []
            return
        
        # Find all text files
        all_files = list(raw_folder.glob("*.txt"))
        
        if not all_files:
            logger.error(f"No text files found in {raw_folder}")
            logger.error(f"Expected: *.txt files in the raw folder")
            self.text = ""
            self.documents = []
            return
        
        # Check if we have a single large file (fallback mode)
        if len(all_files) == 1:
            single_file = all_files[0]
            file_size_mb = single_file.stat().st_size / (1024 * 1024)
            if file_size_mb > 500:  # Single large file (> 500MB)
                logger.info(f"Found single large file: {single_file.name} ({file_size_mb:.2f} MB)")
                logger.info(f"Using single-file mode for preprocessing")
                file_paths = [single_file]
            else:
                # Single small file - treat as normal
                file_paths = all_files
        else:
            # Multiple files - sort by numeric book ID (1_Declaration... -> 1) so output order is "first book first"
            def _gutenberg_book_id(filepath) -> int:
                """Extract numeric book ID from filename (e.g. 1_Declaration... -> 1)."""
                try:
                    return int(filepath.stem.split("_")[0])
                except (ValueError, IndexError):
                    return 0
            file_paths = sorted(all_files, key=_gutenberg_book_id)
        
        logger.info(f"Found {len(file_paths)} Gutenberg book file(s) to process")
        logger.info(f"First file: {file_paths[0].name}")
        if len(file_paths) > 1:
            logger.info(f"Last file: {file_paths[-1].name}")
        logger.info(f"Estimated processing time: 3-8 hours for {len(file_paths)} files")
        
        # Step 3: Use multi-file chunked preprocessing
        try:
            from lm_system.processing.chunked_preprocessor import (
                preprocess_multiple_files_chunked
            )
            
            output_path = get_preprocessed_path(self.dataset_name)
            
            logger.info(f"Starting multi-file chunked preprocessing for Gutenberg Books...")
            logger.info(f"  Input: {len(file_paths)} files")
            logger.info(f"  Output: {output_path}")
            logger.info(f"  This will take several hours - progress will be logged every 50 files...")
            
            # Process all files sequentially using chunked preprocessing
            # Use larger batch size for efficiency with many files
            preprocess_multiple_files_chunked(
                raw_file_paths=file_paths,
                output_file_path=output_path,
                dataset_name="gutenberg-books",
                batch_size_paragraphs=1000,
                max_chunk_mb=500,
                overlap_size=10,
                preprocessor_type="auto",
                enable_checkpoint=True,
                enable_statistics=True,
                enable_validation=True,
            )
            
            # Step 4: After preprocessing, load the result
            if is_preprocessed(self.dataset_name):
                # For very large datasets, check preprocessed file size
                preprocessed_path = get_preprocessed_path(self.dataset_name)
                preprocessed_size_mb = preprocessed_path.stat().st_size / (1024 * 1024)
                
                if streaming or preprocessed_size_mb > 2000:  # > 2GB, force streaming
                    # Use preprocessed file for streaming
                    self.file_path = preprocessed_path
                    self.text = None
                    self.documents = None
                    if preprocessed_size_mb > 2000 and not streaming:
                        logger.info(f"Preprocessed file is {preprocessed_size_mb:.2f} MB - too large to load into memory. Using streaming mode.")
                        self.streaming = True
                    logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset (streaming mode)")
                else:
                    # Small enough to load into memory
                    try:
                        self.text = load_preprocessed_dataset(self.dataset_name)
                        self.documents = [line.strip() for line in self.text.split("\n") 
                                         if line.strip() and line.strip().startswith("[BOS]")] if self.text else []
                        logger.info(f"[OK] Preprocessed and saved {self.dataset_name} dataset ({len(self.documents)} documents)")
                    except MemoryError:
                        # If memory error, fall back to streaming
                        logger.warning(f"MemoryError loading preprocessed file. Switching to streaming mode.")
                        self.text = None
                        self.documents = None
                        self.file_path = preprocessed_path
                        self.streaming = True
            else:
                logger.error(f"Preprocessing completed but preprocessed file not found at {output_path}")
                self.text = ""
                self.documents = []
        
        except Exception as e:
            logger.error(f"Failed to preprocess Gutenberg Books dataset: {str(e)}")
            import traceback
            logger.error(f"Traceback:\n{traceback.format_exc()}")
            self.text = ""
            self.documents = []
    
    def __iter__(self):
        """Make the dataset iterable"""
        if self.streaming:
            return self._stream_documents()
        else:
            self.current_index = 0
            return self
    
    def __next__(self):
        """Return the next document"""
        if self.streaming:
            raise StopIteration  # Streaming handled by iterator
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration
    
    def _stream_documents(self):
        """Stream documents line-by-line for large files."""
        if not hasattr(self, 'file_path') or not self.file_path:
            return
        
        try:
            with open(self.file_path, encoding='utf-8', errors='replace') as f:
                for line in f:
                    line = line.strip()
                    if line and line.startswith("[BOS]"):
                        yield line
        except Exception as e:
            logger.error(f"Streaming failed for Gutenberg Books dataset: {str(e)}")
            return
    
    @classmethod
    def is_available(cls):
        """Check if Gutenberg Books dataset files exist in shared storage"""
        raw_folder = cfg.DATA_PATH / "gutenberg-books" / "raw"
        if not raw_folder.exists():
            return False
        files = list(raw_folder.glob("*.txt"))
        return len(files) > 0  # Works with both single file and multiple files


if __name__ == "__main__":
    print('Available Datasets: ')
    print(Dataset.available())
