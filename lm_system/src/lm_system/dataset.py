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


logger = get_logger(__name__)


def get_document_split(doc_id, train_ratio=0.8, val_ratio=0.1, seed=42):
    """Determine which split a document belongs to using hash.
    
    Args:
        doc_id: Document identifier (integer)
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        seed: Random seed for reproducibility
        
    Returns:
        String indicating the split: 'train', 'val', or 'test'
    """
    # Create a hash based on document ID and seed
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
        for document in dataset:
            encoding = self.tokenizer(document)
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
    
    # Helper function to get token IDs from dataset with split filtering
    def get_token_ids():
        all_token_ids = []
        current_chunk = []
        document_count = 0
        split_doc_count = 0
        
        dataset = Dataset.get(dataset_name)
        for doc_id, document in enumerate(dataset):
            # Check if document belongs to requested split
            doc_split = get_document_split(doc_id, train_ratio, val_ratio, seed)
            
            if doc_split == split:
                current_chunk.append(document)
                split_doc_count += 1
            
            # When chunk is full, process it
            if len(current_chunk) == chunk_size:
                # Process this chunk of documents
                chunk_token_ids = []  # Temporary list for this chunk
                for doc in current_chunk:
                    encoding = tokenizer(doc, add_special_tokens=False)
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
                encoding = tokenizer(doc, add_special_tokens=False)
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
                for doc_id, document in enumerate(dataset):
                    # Check if document belongs to requested split
                    doc_split = get_document_split(doc_id, train_ratio, val_ratio, seed)
                    
                    if doc_split == split:
                        encoding = tokenizer(document, add_special_tokens=False)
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
                        for doc_id, document in enumerate(dataset):
                            # Check if document belongs to requested split
                            doc_split = get_document_split(doc_id, self.train_ratio, self.val_ratio, self.seed)
                            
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
                        for doc_id, document in enumerate(dataset):
                            # Check if document belongs to requested split
                            doc_split = get_document_split(doc_id, self.train_ratio, self.val_ratio, self.seed)
                            
                            if doc_split == self.split:
                                encoding = self.tokenizer(document)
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
        file_path = cfg.DATA_PATH / cls.dataset_name / "cleaned_sample_wiki.txt"
        return file_path.exists()

class GutenbergProjectDataset(Dataset):
    """ A collection of the works from Project Gutenberg.
    Size: 21 GB
    Genre: Fiction, Poetry
    Source: A privat mirror of the Project Gutenberg dataset, created in September 2020. https://www.gutenberg.org/
    """
    dataset_name = "gutenberg"

    def __init__(self):
        super().__init__()
        self.file_path = cfg.DATA_PATH / "gutenberg" / "gutenberg-corpus-09-2020.jsonl.gz"
        self.documents = []
        self.current_index = 0

        if not self.file_path.exists():
            logger.warning(f"Gutenberg dataset file not found: {self.file_path}")
            return

        try:
            with gzip.open(self.file_path, 'rt', encoding='utf-8', errors='ignore') as f:
                count = 0
                for line in f:
                    # if count >= 100:
                    #     break

                    line = line.strip()
                    if not line:
                        continue

                    try:
                        raw = json.loads(line)
                        text = raw.get("story", "")
                        if not text:
                            continue

                        cleaned = self._clean_text(text)
                        if not cleaned:
                            continue

                        sentences = self.split_into_sentences(cleaned)
                        if not sentences:
                            continue

                        self.documents.append({
                            "id": raw.get("id", count),
                            "text": cleaned,
                            "sentences": sentences,
                            "metadata": {
                                "title": raw.get("title", ""),
                                "author": raw.get("author", "")
                            }
                        })
                        count += 1

                        if count % 10 == 0:
                            logger.info(f"Processed {count} documents")

                    except json.JSONDecodeError:
                        logger.warning("Skipping invalid JSON line")
                    except Exception as e:
                        logger.warning(f"Error processing line: {e}")

            logger.info(f"Loaded {len(self.documents)} documents")

        except Exception as e:
            logger.error(f"Loading failed: {e}")

    def __iter__(self):
        self.current_index = 0
        return self

    def __next__(self):
        if self.current_index < len(self.documents):
            doc = self.documents[self.current_index]
            self.current_index += 1
            return doc
        raise StopIteration

    @classmethod
    def is_available(cls):
        return (cfg.DATA_PATH / "gutenberg" / "gutenberg-corpus-09-2020.jsonl.gz").exists()
    
    # def save_to_json(self, filename="gutenberg_sample_all.json.gz"):
    #     path = cfg.DATA_PATH / self.dataset_name / filename
    #     (cfg.DATA_PATH / self.dataset_name).mkdir(exist_ok=True, parents=True)
    #     try:
    #         data = {
    #             "dataset_info": {
    #                 "name": "Gutenberg Project Dataset",
    #                 "num_documents": len(self.documents),
    #                 "description": "Processed Gutenberg texts with sentence splitting"
    #             },
    #             "documents": self.documents
    #         }
    #         with gzip.open(path, 'wt', encoding='utf-8') as f:
    #             json.dump(data, f, ensure_ascii=False, indent=2)
    @staticmethod
    def _clean_text(text):
        if not text:
            return ""
        
        # Normalize line endings
        text = text.replace('\r\n', '\n').replace('\r', '\n')

        # Remove headers
        start_markers = ["*** START OF", "***START OF", "*END*THE SMALL PRINT"]
        for marker in start_markers:
            if marker in text:
                text = text[text.find(marker) + len(marker):]
                break

        # Remove footers
        end_markers = ["*** END OF", "***END OF", "End of the Project Gutenberg", "***", "End of Project Gutenberg"]
        end_pos = -1
        for marker in end_markers:
            pos = text.rfind(marker)
            if pos > end_pos:
                end_pos = pos

        if end_pos != -1:
            text = text[:end_pos]

        text = re.sub(r'This file should be named.*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Produced by .*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Project Gutenberg is a registered trademark.*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Updated editions will replace.*', '', text, flags=re.IGNORECASE)
        text = re.sub(r'The Project Gutenberg EBook of .*', '', text, flags=re.IGNORECASE)

    def save_to_text(self, filename="gutenberg_sample_all.txt"):
        """Save the cleaned texts as one big text file"""
        # Lines filtering
        text = "\n".join(line.strip() for line in text.splitlines() if "project gutenberg" not in line.lower())
        paragraphs = re.split(r'\n\s*\n', text)
        text = "\n\n".join(paragraph.strip() for paragraph in paragraphs if len(paragraph.split()) > 3)

        lines = text.splitlines()

        paragraphs = []
        current_paragraph = []
        for line in lines:
            if re.match(r'^[_\-\*=]{3,}$', line):
                continue
            if len(line) > 12 and line == line.upper() and not re.search(r'\b[A-Z]{2,}\.', line):
                continue
            if len(line.split()) < 4:
                continue
            if line == "":
                if current_paragraph:
                    paragraphs.append(" ".join(current_paragraph))
                    current_paragraph = []
            else:
                current_paragraph.append(line)

        if current_paragraph:
            paragraphs.append(" ".join(current_paragraph))

        text = "\n\n".join(paragraphs)

        # Remove chapter headings, contents
        text = re.sub(r'^(CONTENTS|PREFACE|ILLUSTRATIONS|FOREWORD)$', '', text, flags=re.IGNORECASE | re.MULTILINE)
        text = re.sub(r'^CHAPTER\s+[IVXLCDM0-9]+.*$', '', text, flags=re.IGNORECASE | re.MULTILINE)

        # Remove footnotes, illustrations, figure captions
        text = re.sub(r'\[Footnote.*?\]', '', text, flags=re.IGNORECASE)
        text = re.sub(r'Footnote\s*\d+:.*?(?:\n|$)', '', text, flags=re.IGNORECASE)
        text = re.sub(r'\[Illustration.*?\]', '', text, flags=re.IGNORECASE)
        text = re.sub(r'^FIGURE\s+\d+.*$', '', text, flags=re.IGNORECASE | re.MULTILINE)
        text = re.sub(r'Transcribed from.*', '', text, flags=re.IGNORECASE)

        # Remove page numbers and digits
        text = re.sub(r'\n\s*\d{1,4}\s*\n', '\n', text)

        # Fix line breaks (e.g. inter-\nnational)
        text = re.sub(r'(\w+)-\n(\w+)', r'\1\2', text)

        text = re.sub(r'&[a-z]+;', '', text)
        text = re.sub(r'\b&c\.*', 'etc.', text, flags=re.IGNORECASE)

        # Remove repeated punctuation
        text = re.sub(r'[,;:]\s*[,;:]+', '.', text)
            

        # Remove clause numbers
        text = re.sub(r'^\s*(\(?\d+\)?\.?|\(\d+\))\s*', '', text, flags=re.MULTILINE)
        # text = re.sub(r'\[\d+\]', '', text)
        text = re.sub(r'\[.*?\]', '', text)

        text = text.replace("--", " ")  # replace double hyphens
        quote_map = str.maketrans({
            "‘": "'", "’": "'", "`": "'",
            "“": '"', "”": '"',
            "|": "…",  # or " ", if you prefer
            "…": ".",  # ellipsis normalization
        })
        text = text.translate(quote_map)
        text = text.replace("``", '"').replace("''", '"')  # ASCII quotes
        # text = text.replace(""", '"').replace(""", '"')
        # text = text.replace("…", ".")
        # text = text.replace('|', ' ')

        text = re.sub(r'\s*\*\s*', ' ', text)
        text = re.sub(r'\.{3,}', '.', text)
        # text = re.sub(r'\s{2,}', ' ', text) # Collapse multiple spaces
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{2,}', '\n\n', text)

        text = re.sub(r'(?:^|\s)(?:Ed\.|Footnote|NOTE)\b.*?(?:\.|\n)', '', text, flags=re.IGNORECASE)

        # text = text.replace("'", "'").replace("'", "'").replace("`", "'")
        # text = text.replace(""", '"').replace(""", '"')

        text = re.sub(r'(\s*\.\s*){3,}', '. ', text)
        # text = re.sub(r'&c\.+', '', text)
        text = re.sub(r'_+([^_]+)_+', r'\1', text)

        text = re.sub(r'^\s*\|\s*\w+\s*=\s*.*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'\(\s*\)', '', text)

        # text = re.sub(r'\s*[_*]+\s*', ' ', text)
        text = re.sub(r'[ \t]+', ' ', text)
        # text = re.sub(r'\n{3,}', '\n\n', text)
        text = re.sub(r'(\d{4})([A-Z])', r'\1 \2', text)
        text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
        text = re.sub(r',\s*,+', ",", text)
        text = re.sub(r"'(\w+)'", r"\1", text)

        text = re.sub(r'\s*-{2,}\s*', ' ', text)
        text = re.sub(r'(?:\s*-+\s*){2,}', ' ', text)
        text = re.sub(r'^\s*[-–—=~]{3,}\s*$', '', text, flags=re.MULTILINE)
        text = re.sub(r'&c\.*', '', text, flags=re.IGNORECASE)

        text = re.sub(r'(?:^|\s)\(?\d{1,3}\)?\.?\s+', ' ', text)
        text = re.sub(r'(?<=\n)[ \t]+|[ \t]+(?=\n)', '', text)
        text = re.sub(r'^\s+|\s+$', '', text, flags=re.MULTILINE)
        
        return text.strip()
    


    @staticmethod
    def split_into_sentences(text):
        if not text:
            return []

        abbr = r'Mr\.|Mrs\.|Dr\.|Prof\.|Sr\.|Jr\.|etc\.|vs\.|e\.g\.|i\.e\.|U\.S\.|U\.K\.|St\.|Vol\.|pp\.|Ch\.|p\.'
        text = re.sub(f'({abbr})', lambda m: m.group().replace('.', '@'), text)
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        sentences = [s.replace('@', '.') for s in sentences]
        return [re.sub(r'^\d+\.\s*', '', s.strip()) for s in sentences if len(s.split()) > 3]


    def save_to_text(self, filename="gutenberg_cleaned_final.txt"):
    # def save_to_text(self, filename="gutenberg_sample_all.txt"):
        path = cfg.DATA_PATH / self.dataset_name / filename
        (cfg.DATA_PATH / self.dataset_name).mkdir(exist_ok=True, parents=True)
        try:
            with open(path, 'w', encoding='utf-8') as f:
                seen = set()
                for doc in self.documents:
                    clean = doc["text"].strip()
                    if clean not in seen:
                        f.write(clean)
                        f.write("\n\n")
                        seen.add(clean)


            logger.info(f"Saved {len(self.documents)} documents as text to: {path}")

        except Exception as e:
            logger.error(f"Saving plain text failed: {e}")


class HarryPotterDataset(Dataset):
    """ The 7 Harry Potter books by J.K. Rowling.
    Size: 7 MB
    Genre: Fiction
    Source: A privat backup.
    """
    dataset_name = "harry-potter"

    def __init__(self):
        super().__init__()
        self.documents = []
        # Path to the file in shared storage
        for text_file in (cfg.DATA_PATH / self.dataset_name).glob("*.txt"):
            text = open(text_file, encoding='utf-8', errors='replace').read()
            self.documents.append(text)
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
