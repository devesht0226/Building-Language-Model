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
import torch
from torch.utils.data import DataLoader, IterableDataset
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
            encoding = self.tokenizer(processed_doc)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids

            if not tokens:
                continue

            if self.truncation and len(tokens) > self.truncation:
                tokens = tokens[-self.truncation:]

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


class LoremIpsumDataset(Dataset):
    """A small test dataset of lorem ipsum text.
    Size: 29K
    Genre: Lorem Ipsum
    Source: https://www.lipsum.com/
    """
    dataset_name = "loremipsum"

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


if __name__ == "__main__":
    print('Available Datasets: ')
    print(Dataset.available())
