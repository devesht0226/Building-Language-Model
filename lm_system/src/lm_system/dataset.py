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
#from gutenbergpy.gutenbergcache import GutenbergCache
#from gutenbergpy.textget import get_text_by_id
#from gutenbergpy.strip_headers import strip_headers_from_etext
from lm_system.settings import get_logger
import json
import gzip
import re
import yaml
import torch
from torch.utils.data import IterableDataset
from lm_system.settings import SettingX


logger = get_logger(__name__)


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
        return [data.dataset_name 
                for data in cls.__subclasses__()
                if data.is_available()]

    def is_large_dataset(self, threshold=1000):
        """Simple size check: count documents.
        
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


class StreamingFFNNDataset(IterableDataset):
    """Streaming version of FFNNDataset - yields same format without loading all into memory."""
    
    def __init__(self, dataset_name, tokenizer, context_size, vocab):
        """Initialize streaming dataset.
        
        Args:
            dataset_name: Name of the dataset to stream from
            tokenizer: Tokenizer for text processing
            context_size: Size of context window for prediction
            vocab: Set of valid token IDs
        """
        self.dataset_name = dataset_name
        self.tokenizer = tokenizer
        self.context_size = context_size
        self.vocab = vocab
    
    def __iter__(self):
        """Stream context-target pairs directly from dataset.
        
        Yields same format as FFNNDataset.__getitem__():
        (context_tensor, target_tensor)
        """
        dataset = Dataset.get(self.dataset_name)
        
        for document in dataset:
            # Tokenize document
            encoding = self.tokenizer(document)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            
            # No need to filter tokens now that tokenizer handles unknowns properly
            # using the [UNK] token instead of expanding vocabulary
            
            # Create context-target pairs (same logic as FFNNDataset.__init__)
            for i in range(self.context_size, len(tokens)):
                context = tokens[i - self.context_size:i]
                target = tokens[i]
                
                # Yield same format as FFNNDataset.__getitem__()
                yield torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)


class ShakespeareDataset(Dataset):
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
    """The development dataset. 
    The dataset consists of a small, single file of lorem ipsum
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

    

class GutenbergProjectDataset(Dataset):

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

    @staticmethod
    def _clean_text(text):
        if not text:
            return ""

        start_markers = [
            "*** START OF THIS PROJECT GUTENBERG",
            "***START OF THIS PROJECT GUTENBERG",
            "*END*THE SMALL PRINT",
            "*** START OF THE PROJECT GUTENBERG",
            "***START OF THE PROJECT GUTENBERG",
        ]
        end_markers = [
            "*** END OF THIS PROJECT GUTENBERG",
            "***END OF THIS PROJECT GUTENBERG",
            "*** END OF THE PROJECT GUTENBERG",
            "***END OF THE PROJECT GUTENBERG",
            "End of the Project Gutenberg",
            "End of Project Gutenberg",
        ]

        start = len(text)
        for marker in start_markers:
            pos = text.find(marker)
            if pos != -1:
                end_line = text.find('\n', pos)
                if end_line != -1:
                    start = min(start, end_line + 1)

        end = 0
        for marker in end_markers:
            pos = text.rfind(marker)
            if pos != -1:
                end = max(end, pos)

        content = text[start:end] if start < end else text
        content = re.sub(r'\s+', ' ', content).strip()
        return content

    @staticmethod
    def split_into_sentences(text):
        if not text:
            return []

        abbr = r'Mr\.|Mrs\.|Dr\.|Prof\.|Sr\.|Jr\.|etc\.|vs\.|e\.g\.|i\.e\.|U\.S\.|U\.K\.|St\.|Vol\.|pp\.|Ch\.|p\.'
        text = re.sub(f'({abbr})', lambda m: m.group().replace('.', '@'), text)
        sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        sentences = [s.replace('@', '.') for s in sentences]
        return [re.sub(r'\s+', ' ', s.strip()) for s in sentences if s.strip() and len(s.split()) > 3]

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
    

    # def save_to_json(self, filename="gutenberg_1_sample.json.gz"):
    # def save_to_json(self, filename="gutenberg_2_sample.json.gz"):
    def save_to_json(self, filename="gutenberg_sample_all.json.gz"):
        path = cfg.DATA_PATH / self.dataset_name / filename
        (cfg.DATA_PATH / self.dataset_name).mkdir(exist_ok=True, parents=True)
        try:
            data = {
                "dataset_info": {
                    "name": "Gutenberg Project Dataset",
                    "num_documents": len(self.documents),
                    "description": "Processed Gutenberg texts with sentence splitting"
                },
                "documents": self.documents
            }
            with gzip.open(path, 'wt', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

            total = sum(len(doc["sentences"]) for doc in self.documents)
            avg = total / len(self.documents) if self.documents else 0

            logger.info(f"Saved {len(self.documents)} documents to: {path}")
            logger.info(f"Total sentences: {total}, Average per document: {avg:.2f}")

        except Exception as e:
            logger.error(f"Saving failed: {e}")

    # def save_to_text(self, filename="gutenberg_1_sample.txt"):
    # def save_to_text(self, filename="gutenberg_2_sample.txt"):
    def save_to_text(self, filename="gutenberg_sample_all.txt"):
        """Save the cleaned texts as one big text file"""
        path = cfg.DATA_PATH / self.dataset_name / filename
        (cfg.DATA_PATH / self.dataset_name).mkdir(exist_ok=True, parents=True)
        try:
            with open(path, 'w', encoding='utf-8') as f:
                for doc in self.documents:
                    f.write(doc["text"].strip())
                    f.write('\n\n')  # Separate documents

            logger.info(f"Saved {len(self.documents)} documents as text to: {path}")

        except Exception as e:
            logger.error(f"Saving plain text failed: {e}")



class HarryPotterDataset(Dataset):
    
    dataset_name = "harry-potter"

    def __init__(self):
        super().__init__()
        # Path to the file in shared storage
        file_path = cfg.DATA_PATH / self.dataset_name / "01-sorcers-stone.txt"
        try:
            self.text = open(file_path, encoding='utf-8').read()
            self.documents = [self.text]
            self.current_index = 0
            logger.info(f"Successfully loaded Harry Potter dataset from {file_path}")
        except Exception as e:
            logger.error(f"Failed to load Harry Potter dataset: {str(e)}")
            self.text = ""
            self.documents = []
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
    
def count_gutenberg_docs():
    file_path = cfg.DATA_PATH / "gutenberg" / "gutenberg-corpus-09-2020.jsonl.gz"
    count = 0
    try:
        with gzip.open(file_path, 'rt', encoding='utf-8', errors='ignore') as f:
            for _ in f:
                count += 1
        print(f"Gutenberg corpus contains {count} documents.")
    except Exception as e:
        print(f"Filed to count documents: {e}")

if __name__ == "__main__":
    print('Available Datasets: ')
    print(Dataset.available())

    count_gutenberg_docs()

    logger.info("Starting Gutenberg dataset processing")

    dataset = Dataset.get("gutenberg")

    if dataset.documents:
        dataset.save_to_json()
        dataset.save_to_text()
    else:
        logger.warning("No documents loaded. Skipping save.")


def prepare_model_data(dataset_name: str, tokenizer, max_vocab_size: int, 
                       chunk_size: int = 100):
    """Prepare data for model training with real chunking - memory efficient processing.
    
    Real chunking: Collect documents into chunks, process each chunk, clear memory between chunks.
    This prevents memory explosion while processing large datasets by only keeping a limited
    number of documents in memory at any given time.
    
    Args:
        dataset_name: Name of the dataset to process
        tokenizer: Tokenizer instance for text processing  
        max_vocab_size: Maximum vocabulary size
        chunk_size: Number of documents to process in each chunk (default: 100)
        
    Returns:
        tuple: (filtered_token_ids, vocab_size, vocab)
            - filtered_token_ids: List of all valid token IDs from all documents
            - vocab_size: Final vocabulary size used
            - vocab: Set of valid token IDs
    """
    
    dataset = Dataset.get(dataset_name)
    
    # SIMPLIFIED: Use tokenizer's actual vocabulary directly
    # Now that tokenizers don't dynamically expand vocab, we can directly use their vocabulary
    vocab = set(tokenizer.token_to_id.values())
    vocab_size = len(vocab)
    
    logger.info(f"Using tokenizer vocabulary of size {vocab_size}")
    
    # REAL CHUNKING: Process documents in chunks to save memory
    all_token_ids = []
    current_chunk = []
    document_count = 0
    
    logger.info(f"Starting CHUNKED data preparation for {dataset_name} (chunk_size={chunk_size})")
    
    for document in dataset:
        # Add document to current chunk
        current_chunk.append(document)
        document_count += 1
        
        # When chunk is full, process it
        if len(current_chunk) == chunk_size:
            # Process this chunk of documents
            chunk_token_ids = []
            for doc in current_chunk:
                encoding = tokenizer(doc, add_special_tokens=False)
                ids = encoding['input_ids'].tolist()
                tokens = ids[0] if isinstance(ids[0], list) else ids
                chunk_token_ids.extend(tokens)
            
            # Add tokens to final list (no need to filter since tokenizer now handles unknown tokens properly)
            all_token_ids.extend(chunk_token_ids)
            
            # Clear chunk from memory (this saves memory!)
            current_chunk = []
            chunk_token_ids = []  # Clear this too
            
            logger.info(f"Processed chunk: {document_count} documents total, current tokens: {len(all_token_ids)}")
    
    # Process remaining documents (last partial chunk)
    if current_chunk:
        chunk_token_ids = []
        for doc in current_chunk:
            encoding = tokenizer(doc, add_special_tokens=False)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            chunk_token_ids.extend(tokens)
        
        all_token_ids.extend(chunk_token_ids)
        
        logger.info(f"Processed final chunk: {document_count} documents total")
    
    logger.info(f"Total documents processed: {document_count}")
    logger.info(f"Total tokens after chunked processing: {len(all_token_ids)}")
    logger.info(f"Final vocabulary size: {vocab_size}")
    
    return all_token_ids, vocab_size, vocab
