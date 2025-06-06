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
from lm_system.tokenizer import SettingX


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
        self.file_path = cfg.DATA_PATH / "gutenberg-corpus-09-2020.jsonl.gz"
        self.documents = []
        self.current_index = 0

        if not self.file_path.exists():
            logger.warning(f"Gutenberg dataset file not found: {self.file_path}")
            return

        try:
            with gzip.open(self.file_path, 'rt', encoding='utf-8', errors='ignore') as f:
                count = 0
                for line in f:
                    if count >= 100:
                        break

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
        return (cfg.DATA_PATH / "gutenberg-corpus-09-2020.jsonl.gz").exists()

    def save_to_json(self, filename="gutenberg_1_sample.json.gz"):
        path = cfg.DATA_PATH / filename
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
    

if __name__ == "__main__":
    print('Available Datasets: ')
    print(Dataset.available())
    logger.info("Starting Gutenberg dataset processing")

    dataset = Dataset.get("gutenberg")

    if dataset.documents:
        dataset.save_to_json()
    else:
        logger.warning("No documents loaded. Skipping save.")


def prepare_model_data(dataset_name: str, tokenizer, max_vocab_size: int, 
                       chunk_size: int = 100, max_documents: int = None):
    """Prepare data for model training - common logic for all models.
    
    This function handles the common data preparation steps that all models need:
    - Document processing and tokenization
    - Vocabulary size determination from tokenizer config
    - Token filtering based on vocabulary size
    
    Args:
        dataset_name: Name of the dataset to process
        tokenizer: Tokenizer instance for text processing  
        max_vocab_size: Maximum vocabulary size
        chunk_size: Number of documents to process in each chunk (default: 100)
        max_documents: Maximum number of documents to process (None = all documents)
        
    Returns:
        tuple: (filtered_token_ids, vocab_size, vocab)
            - filtered_token_ids: List of all valid token IDs from all documents
            - vocab_size: Final vocabulary size used
            - vocab: Set of valid token IDs
    """
    
    dataset = Dataset.get(dataset_name)
    
    # Get vocab size from tokenizer config
    vocab_size = max_vocab_size
    if hasattr(tokenizer, 'trained_tok_name') and tokenizer.trained_tok_name:
        try:
            cfg_file = SettingX.config_path(tokenizer.trained_tok_name)
            with open(cfg_file, 'r') as f:
                tokenizer_config = yaml.safe_load(f)
                vocab_size = min(tokenizer_config.get('vocab_size', max_vocab_size), max_vocab_size)
        except (FileNotFoundError, KeyError):
            vocab_size = max_vocab_size
    
    # Create vocabulary set
    vocab = set(range(vocab_size))
    
    # Process documents in chunks
    all_token_ids = []
    document_count = 0
    processed_documents = 0
    
    logger.info(f"Starting data preparation for {dataset_name}")
    
    for document in dataset:
        # Check max_documents limit
        if max_documents and processed_documents >= max_documents:
            logger.info(f"Reached maximum document limit: {max_documents}")
            break
            
        encoding = tokenizer(document)
        ids = encoding['input_ids'].tolist()
        tokens = ids[0] if isinstance(ids[0], list) else ids
        all_token_ids.extend(tokens)
        document_count += 1
        processed_documents += 1
        
        # Log progress every chunk_size documents
        if document_count % chunk_size == 0:
            logger.info(f"Processed {document_count} documents, current tokens: {len(all_token_ids)}")
    
    logger.info(f"Total documents processed: {document_count}")
    logger.info(f"Total tokens before filtering: {len(all_token_ids)}")
    
    # Filter tokens to keep only those in vocabulary
    filtered_token_ids = [token for token in all_token_ids if token in vocab]
    
    logger.info(f"Total tokens after filtering: {len(filtered_token_ids)}")
    logger.info(f"Final vocabulary size: {vocab_size}")
    
    return filtered_token_ids, vocab_size, vocab
