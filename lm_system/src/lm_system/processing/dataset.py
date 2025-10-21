""" Various dataset classes. 
Each dataset should inherit from `Dataset` and declare a `dataset_name`

Usage:
>>> from lm_system.dataset import Dataset
>>> dataset = Dataset.get(<dataset_name>)
>>> TODO
"""
import lm_system.settings as cfg
from abc import ABC
from pathlib import Path
from lm_system.settings import get_logger
import json
import gzip
import re
import torch
from torch.utils.data import DataLoader
import hashlib
import random
from lm_system.processing.preprocessor import Preprocessor


logger = get_logger(__name__)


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
    # Create list of indices and shuffle
    indices = list(range(total_docs))
    random.Random(seed).shuffle(indices)
    
    # Calculate split points
    train_size = int(total_docs * train_ratio)
    val_size = int(total_docs * val_ratio)
    
    # Find position of current doc_id in shuffled list
    position = indices.index(doc_id)
    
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


class Dataset(ABC):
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


class ChunkedDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for language modeling (both FFNN and RNN).
    
    Creates appropriate training examples based on model type.
    For small datasets where all token IDs can be loaded into memory at once.
    """
    
    def __init__(self, token_ids, mode, context_size=None, seq_length=None):
        """Initialize the dataset.
        
        Args:
            token_ids: List of all token IDs from the corpus
            mode: "ffnn" or "rnn"
            context_size: Size of context window for FFNN
            seq_length: Length of sequences for RNN
        """
        self.token_ids = token_ids
        self.mode = mode
        self.context_size = context_size
        self.seq_length = seq_length
        
        # Create samples based on mode
        self.samples = []
        
        if mode == "ffnn":
            if context_size is None:
                raise ValueError("context_size must be provided for FFNN mode")
            
            # Create context-target pairs for FFNN
            for i in range(context_size, len(token_ids)):
                context = token_ids[i - context_size:i]
                target = token_ids[i]
                self.samples.append((context, target))
                
        elif mode == "rnn":
            if seq_length is None:
                raise ValueError("seq_length must be provided for RNN mode")
            
            # Create input-target sequence pairs for RNN
            for i in range(0, len(token_ids) - seq_length, 1):
                input_seq = token_ids[i:i + seq_length]
                target_seq = token_ids[i + 1:i + seq_length + 1]
                self.samples.append((input_seq, target_seq))
                
        else:
            raise ValueError(f"Unsupported mode: {mode}")
    
    def __len__(self):
        """Return the number of samples available for training."""
        return len(self.samples)
    
    def __getitem__(self, idx):
        """Get a single training sample."""
        input_data, target_data = self.samples[idx]
        return torch.tensor(input_data, dtype=torch.long), torch.tensor(target_data, dtype=torch.long)


class StreamingDataset(torch.utils.data.IterableDataset):
    """Streaming dataset for language models (FFNN, RNN, etc.).
    Yields context/target pairs for FFNN or input/target sequences for RNN.
    For large datasets where token IDs are processed on-the-fly.
    """
    def __init__(self, dataset_name, tokenizer, mode, context_size=None, seq_length=None, vocab=None):
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.mode = mode  # 'ffnn' or 'rnn'
        self.context_size = context_size
        self.seq_length = seq_length
        self.vocab = vocab

    def __iter__(self):
        dataset = Dataset.get(self.dataset_name)
        unified_preprocessor = Preprocessor.get("unified")
        
        for document in dataset:
            # Preprocess document with complete preprocessing pipeline
            processed_doc = unified_preprocessor(document)
            encoding = self.tokenizer(processed_doc)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids

            if self.mode == "ffnn":
                for i in range(self.context_size, len(tokens)):
                    context = tokens[i - self.context_size:i]
                    target = tokens[i]
                    yield torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)
            elif self.mode == "rnn":
                for i in range(0, len(tokens) - self.seq_length):
                    input_seq = tokens[i:i + self.seq_length]
                    target_seq = tokens[i + 1:i + self.seq_length + 1]
                    yield torch.tensor(input_seq, dtype=torch.long), torch.tensor(target_seq, dtype=torch.long)
            else:
                raise ValueError(f"Unsupported mode: {self.mode}")


def data_preparation(
    dataset_name: str,
    tokenizer: "Tokenizer",
    model_type: str,  # "ffnn", "rnn", or "ngram"
    batch_size: int = None,  # Required for neural models
    context_size: int = None,  # For FFNN
    seq_length: int = None,   # For RNN
    max_vocab_size: int = None,
    chunk_size: int = 100,
    threshold: int = 1000,
    streaming_mode: bool = False,  # Use streaming approach for large datasets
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
    
    Args:
        dataset_name: Name of dataset to use
        tokenizer: Tokenizer for text processing
        model_type: Type of model ("ffnn", "rnn", or "ngram")
        batch_size: Batch size for neural models (required for ffnn and rnn)
        context_size: Context window size for FFNN
        seq_length: Sequence length for RNN
        max_vocab_size: Maximum vocabulary size
        chunk_size: Number of documents to process per chunk (default: 100)
        threshold: Document count threshold for large dataset classification (default: 1000)
        streaming_mode: Force streaming approach for large datasets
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
     vocab = set(tokenizer.token_to_id.values())
    vocab_size = len(vocab)
    logger.info(f"Using vocabulary of size {vocab_size}")
    
    logger.info(f"Starting data preparation for {dataset_name} (model_type={model_type}, chunk_size={chunk_size}, split={split})")
    
    # Initialize unified preprocessor for complete text processing
    unified_preprocessor = Preprocessor.get("unified")
    logger.info("Using UnifiedPreprocessor for complete text preprocessing with special tokens")
    
    # Helper function to get token IDs from dataset with split filtering
    def get_token_ids():
        all_token_ids = []
        current_chunk = []
        document_count = 0
        split_doc_count = 0
        
        # First count total documents
        dataset = Dataset.get(dataset_name)
        total_docs = sum(1 for _ in dataset)
        
        # Reset dataset for actual processing
        dataset = Dataset.get(dataset_name)
        for doc_id, document in enumerate(dataset):
            # Check if document belongs to requested split
            doc_split = get_document_split(doc_id, total_docs, train_ratio, val_ratio, seed)
            
            if doc_split == split:
                current_chunk.append(document)
                split_doc_count += 1
            
            # When chunk is full, process it
            if len(current_chunk) == chunk_size:
                # Process this chunk of documents
                chunk_token_ids = []  # Temporary list for this chunk
                for doc in current_chunk:
                    # Preprocess document with complete preprocessing pipeline
                    processed_doc = unified_preprocessor(doc)
                    encoding = tokenizer(processed_doc)
                    ids = encoding['input_ids'].tolist()
                    tokens = ids[0] if isinstance(ids[0], list) else ids
                    chunk_token_ids.extend(tokens)
                
                # Add tokens to final list
                all_token_ids.extend(chunk_token_ids)
                
                # Clear chunk from memory
                current_chunk = []
                chunk_token_ids = []  # Clear this too
                
                logger.info(f"Processed chunk: {document_count} documents total, {split_doc_count} in '{split}' split, current tokens: {len(all_token_ids)}")
            
            document_count += 1
            if document_count % 1000 == 0:
                logger.info(f"Processed {document_count} documents, found {split_doc_count} for '{split}' split")
        
        # Process remaining documents (last partial chunk)
        if current_chunk:
            chunk_token_ids = []  # Temporary list for final chunk
            for doc in current_chunk:
                encoding = tokenizer(doc)
                ids = encoding['input_ids'].tolist()
                tokens = ids[0] if isinstance(ids[0], list) else ids
                chunk_token_ids.extend(tokens)
            
            all_token_ids.extend(chunk_token_ids)
            
            logger.info(f"Processed final chunk: {document_count} documents total, {split_doc_count} in '{split}' split")
        
        logger.info(f"Total documents processed: {document_count}, {split_doc_count} in '{split}' split")
        logger.info(f"Total tokens after chunked processing: {len(all_token_ids)}")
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
                        encoding = tokenizer(document)
                        ids = encoding['input_ids'].tolist()
                        tokens = ids[0] if isinstance(ids[0], list) else ids
                        yield tokens
            
            return token_stream(), vocab_size, vocab
        else:
            # Original behavior for backward compatibility
            all_token_ids = get_token_ids() 
            return all_token_ids, vocab_size, vocab
    
    # For neural models, check if dataset is large or small
    elif model_type in ["ffnn", "rnn"]:
        if batch_size is None:
            raise ValueError("batch_size must be provided for neural models")
        
        dataset = Dataset.get(dataset_name)
        is_large = dataset.dataset_size(threshold=threshold)
        
        if is_large:
            # Large dataset: Use streaming approach
            logger.info("Using STREAMING approach for large dataset")
            
            # Create streaming dataset based on model type
            if model_type == "ffnn":
                if context_size is None:
                    raise ValueError("context_size must be provided for FFNN")
                
                class SplitStreamingDataset(torch.utils.data.IterableDataset):
                    def __init__(self, dataset_name, tokenizer, context_size, split, train_ratio, val_ratio, seed):
                        self.dataset_name = dataset_name
                        self.tokenizer = tokenizer
                        self.context_size = context_size
                        self.split = split
                        self.train_ratio = train_ratio
                        self.val_ratio = val_ratio
                        self.seed = seed
                
                    def __iter__(self):
                        dataset = Dataset.get(self.dataset_name)
                        total_docs = sum(1 for _ in dataset)
                        
                        dataset = Dataset.get(self.dataset_name)
                        for doc_id, document in enumerate(dataset):
                            # Check if document belongs to requested split
                            doc_split = get_document_split(doc_id, total_docs, self.train_ratio, self.val_ratio, self.seed)
                            
                            if doc_split == self.split:
                                encoding = self.tokenizer(document)
                                ids = encoding['input_ids'].tolist()
                                tokens = ids[0] if isinstance(ids[0], list) else ids
                                
                                for i in range(self.context_size, len(tokens)):
                                    context = tokens[i - self.context_size:i]
                                    target = tokens[i]
                                    yield torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)
                
                streaming_dataset = SplitStreamingDataset(
                    dataset_name, tokenizer, context_size, split, train_ratio, val_ratio, seed
                )
                
            else:  # model_type == "rnn"
                if seq_length is None:
                    raise ValueError("seq_length must be provided for RNN")
                
                class SplitStreamingDataset(torch.utils.data.IterableDataset):
                    def __init__(self, dataset_name, tokenizer, seq_length, split, train_ratio, val_ratio, seed):
                        self.dataset_name = dataset_name
                        self.tokenizer = tokenizer
                        self.seq_length = seq_length
                        self.split = split
                        self.train_ratio = train_ratio
                        self.val_ratio = val_ratio
                        self.seed = seed
                
                    def __iter__(self):
                        dataset = Dataset.get(self.dataset_name)
                        total_docs = sum(1 for _ in dataset)
                        
                        dataset = Dataset.get(self.dataset_name)
                        unified_preprocessor = Preprocessor.get("unified")
                        
                        for doc_id, document in enumerate(dataset):
                            # Check if document belongs to requested split
                            doc_split = get_document_split(doc_id, total_docs, self.train_ratio, self.val_ratio, self.seed)
                            
                            if doc_split == self.split:
                                # Preprocess document with complete preprocessing pipeline
                                processed_doc = unified_preprocessor(document)
                                encoding = self.tokenizer(processed_doc)
                                ids = encoding['input_ids'].tolist()
                                tokens = ids[0] if isinstance(ids[0], list) else ids
                                
                                for i in range(0, len(tokens) - self.seq_length):
                                    input_seq = tokens[i:i + self.seq_length]
                                    target_seq = tokens[i + 1:i + self.seq_length + 1]
                                    yield torch.tensor(input_seq, dtype=torch.long), torch.tensor(target_seq, dtype=torch.long)
                
                streaming_dataset = SplitStreamingDataset(
                    dataset_name, tokenizer, seq_length, split, train_ratio, val_ratio, seed
                )
                
            # For RNN, maintain sequential order (disable shuffling)
            shuffle = model_type != "rnn"
            data_loader = DataLoader(streaming_dataset, batch_size=batch_size, shuffle=shuffle)
            return data_loader, vocab_size, vocab
            
        else:
            # Small dataset: Use chunking approach
            logger.info("Using CHUNKING approach for small dataset")
            
            # Process all documents and collect token IDs
            all_token_ids = get_token_ids()
            
            # Create dataset based on model type
            if model_type == "ffnn":
                if context_size is None:
                    raise ValueError("context_size must be provided for FFNN")
                train_dataset = ChunkedDataset(all_token_ids, mode="ffnn", context_size=context_size)
            else:  # model_type == "rnn"
                if seq_length is None:
                    raise ValueError("seq_length must be provided for RNN")
                train_dataset = ChunkedDataset(all_token_ids, mode="rnn", seq_length=seq_length)
                
            # For RNN, maintain sequential order (disable shuffling)
            shuffle = model_type != "rnn"
            data_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
            return data_loader, vocab_size, vocab
    
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")


class ShakespeareDataset(Dataset):
    """The Complete Works of William Shakespeare
    Size: 4.2M
    Genre: Plays
    Source: https://www.gutenberg.org/ebooks/100
    """
    dataset_name = "shakespeare"

    def __init__(self):
        super().__init__()
        file_path = cfg.DATA_PATH / self.dataset_name / "tiny_shakespeare.txt"
        try:
            self.text = open(file_path, encoding='utf-8').read()
            self.documents = [self.text]
            self.current_index = 0
            logger.info(f"Successfully loaded Shakespeare dataset from {file_path}")
        except Exception as e:
            logger.error(f"Failed to load Shakespeare dataset: {str(e)}")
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
        file_path = cfg.DATA_PATH / cls.dataset_name / "tiny_shakespeare.txt"
        return file_path.exists()


class DevDataset(Dataset):
    """A small test dataset of lorem ipsum text.
    Size: 29K
    Genre: Lorem Ipsum
    Source: https://www.lipsum.com/
    """
    dataset_name = "dev"

    def __init__(self):
        super().__init__()
        self.text = open(cfg.DATA_PATH / self.dataset_name / "lorem-ipsum.txt").read()
        # Split text into sentences or paragraphs if needed
        # For simplicity, we'll just use the entire text as a single document
        self.documents = [self.text]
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
class WikiSampleDataset(Dataset):
    dataset_name = "wikipedia"

    def __init__(self):
        super().__init__()
        file_path = cfg.DATA_PATH / self.dataset_name / "wikipedia_sample.txt"
        try:
            with open(file_path, encoding='utf-8') as f:
                self.text = f.read()
            self.documents = self.text.split("\n\n")
            self.current_index = 0
            logger.info(f"Successfully loaded Wiki dataset from {file_path}")
        except Exception as e:
            logger.error(f"Failed to load Wiki dataset: {str(e)}")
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
        file_path = cfg.DATA_PATH / cls.dataset_name / "wikipedia_sample.txt"
        return file_path.exists()
class WikiSampleCleanedDataset(Dataset):
    dataset_name = "sample"

    def __init__(self):
        super().__init__()
        file_path = cfg.DATA_PATH / self.dataset_name / "cleaned_sample_wiki.txt"
        try:
            with open(file_path, encoding='utf-8') as f:
                self.text = f.read()
            self.documents = [self.text]
            self.current_index = 0
            logger.info(f"Successfully loaded cleaned sample Wiki dataset from {file_path}")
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
        # Return False to hide the dataset from the UI
        return False


class GutenbergSampleDataset(Dataset):
    """
    The Gutenberg dataset (cleaned final version).
    Can operate in both streaming and preloaded modes depending on system capacity.
    Size: ~18 GB
    """
    dataset_name = "gutenberg"

    def __init__(self, streaming=True):
        super().__init__()
        self.streaming = streaming
        self.file_path = cfg.DATA_PATH / self.dataset_name / "gutenberg_cleaned_final.txt"
        self.current_index = 0

        if not self.file_path.exists():
            logger.error(f"Gutenberg file not found at {self.file_path}")
            self.text = ""
            self.documents = []
            return

        if not streaming:
            try:
                logger.info("Loading Gutenberg dataset in CHUNKED mode (full file read)")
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



class HarryPotterDataset(Dataset):
    """ The 7 Harry Potter books by J.K. Rowling, split by chapters (including preamble before first chapter heading as first document).
    Size: 7 MB
    Genre: Fiction
    Source: A private backup.
    """
    dataset_name = "harry-potter"

    def __init__(self):
        super().__init__()
        self.documents = []
        # Regex for chapter headings (e.g., CHAPTER TWO, CHAPTER THREE, etc.)
        chapter_pattern = re.compile(r"\n{2,}CHAPTER [A-Z0-9' ]+\n", re.MULTILINE)

        for text_file in (cfg.DATA_PATH / self.dataset_name).glob("*.txt"):
            text = open(text_file, encoding='utf-8', errors='replace').read()
            chapter_matches = list(chapter_pattern.finditer(text))
            starts = [m.start() for m in chapter_matches]
            chapters = []
            if starts:
                # Add preamble (from start to first chapter heading)
                first_chapter_start = starts[0]
                preamble = text[:first_chapter_start].strip()
                if preamble:
                    chapters.append(preamble)
                # Split each chapter (from heading to next heading/end of file)
                for i, start in enumerate(starts):
                    end = starts[i + 1] if i + 1 < len(starts) else len(text)
                    chapter_text = text[start:end].strip()
                    if chapter_text:
                        chapters.append(chapter_text)
            else:
                # If no chapter headings found, treat whole text as one document
                chapters = [text.strip()]
            self.documents.extend(chapters)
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
    

# def count_gutenberg_docs():
#     file_path = cfg.DATA_PATH / "gutenberg" / "gutenberg-corpus-09-2020.jsonl.gz"
#     count = 0
#     try:
#         with gzip.open(file_path, 'rt', encoding='utf-8', errors='ignore') as f:
#             for _ in f:
#                 count += 1
#         print(f"Gutenberg corpus contains {count} documents.")
#     except Exception as e:
#         print(f"Filed to count documents: {e}")


if __name__ == "__main__":
    print('Available Datasets: ')
    print(Dataset.available())

    # count_gutenberg_docs()

    logger.info("Starting Gutenberg dataset processing")

    dataset = Dataset.get("gutenberg")

    if dataset.documents:
        dataset.save_to_json()
        dataset.save_to_text()
    else:
        logger.warning("No documents loaded. Skipping save.")
