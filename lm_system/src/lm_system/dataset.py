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
from pathlib import Path
from gutenbergpy.gutenbergcache import GutenbergCache
from gutenbergpy.textget import get_text_by_id
from gutenbergpy.strip_headers import strip_headers_from_etext
from lm_system.settings import get_logger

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

class ShakespeareDataset(Dataset):
    dataset_name = "shakespeare"

    def __init__(self):
        super().__init__()
        file_path = Path("data-in-progress/data-teaching/projects/project-lm-ss25/datasets/Wikipedia_dump/tiny_shakespeare.txt")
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
        file_path = Path("data-in-progress/data-teaching/projects/project-lm-ss25/datasets/Wikipedia_dump/tiny_shakespeare.txt")
        return file_path.exists()
    

class GutenbergProjectDataset(Dataset):
    
    dataset_name = "gutenberg"

    def __init__(self, book_ids=None, cache_dir="gutenberg_cache"):
        super().__init__()
        self.book_ids = book_ids
        self.cache_dir = cache_dir
        

        GutenbergCache.set_cache_path(self.cache_dir)
        GutenbergCache.load()

    def __iter__(self):
        for book_id in self.book_ids:
            try:
                raw_bytes = get_text_by_id(book_id)
                clean_text = strip_headers_from_etext(raw_bytes).decode("utf-8")

                for paragraph in clean_text.split("\n\n"):
                    cleaned = paragraph.strip()
                    if cleaned:
                        yield cleaned
            except Exception as e:
                print(f"Skipping book {book_id}: {e}")
                continue

    @classmethod
    def is_available(cls):
        cache_path = Path("gutenberg_cache")
        return cache_path.exists() and any(cache_path.glob("*.rdf"))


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
