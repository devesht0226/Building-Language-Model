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
<<<<<<< HEAD
from gutenbergpy.gutenbergcache import GutenbergCache
from gutenbergpy.textget import get_text_by_id
from gutenbergpy.strip_headers import strip_headers_from_etext
=======
import logging

logger = logging.getLogger(__name__)
>>>>>>> 49914f9efdd55af0e1e960f2bdb09c87d2d592fc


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
        # Path to the file in the project structure
        file_path = Path(__file__).parent / "datasets" / self.dataset_name / "01-sorcers-stone.txt"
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
<<<<<<< HEAD
        return (cfg.DATA_PATH / cls.dataset_name / "01-sorcers-stone.txt").exists()
=======
        # Check if the file exists in the correct location
        file_path = Path(__file__).parent / "datasets" / cls.dataset_name / "01-sorcers-stone.txt"
        return file_path.exists()
>>>>>>> 49914f9efdd55af0e1e960f2bdb09c87d2d592fc
    

if __name__ == "__main__":
    print('Available Datasets: ')
    print(Dataset.available())
