""" Various dataset classes. 
Each dataset should inherit from `Dataset` and declare a `dataset_name`

Usage:
>>> from lm_system.dataset import Dataset
>>> dataset = Dataset.get(<dataset_name>)
>>> TODO
"""
import settings as cfg
from abc import ABC
from pathlib import Path
#from gutenbergpy.gutenbergcache import GutenbergCache
#from gutenbergpy.textget import get_text_by_id
#from gutenbergpy.strip_headers import strip_headers_from_etext
from lm_system.settings import get_logger
import json
import gzip
import zipfile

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
        self.file_path = cfg.DATA_PATH / "GUTINDEX.zip"
        self.documents = []
        self.current_index = 0

        if not self.file_path.exists():
            logger.warning((f"Gutenberg dataset file not found: {self.file_path}"))
            return #skipping loading
        
        # valid_count = 0
        # skipped = 0
        
        try:
            # with gzip.open(self.file_path, 'rt', encoding= 'utf-8') as gzip_file:
            with zipfile.ZipFile(self.file_path, 'r') as archive:
                archive.extractall(cfg.DATA_PATH)
                logger.info("Extracted ZIP archive.")

                extracted_file = cfg.DATA_PATH / "GUTINDEX.ALL"
                if not extracted_file.exists():
                    logger.error("Expected file GUTINDEX.ALL not found after extraction.")
                    return
                
                with open(extracted_file, 'r', encoding='utf-8', errors='ignore') as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            self.documents.append(line)
                        if len(self.documents) >= 100:
                            break


            logger.info(f"Loaded {len(self.documents)} Gutenberg entries.")

        except Exception as e:
            logger.error(f"Failed to load Gutenberg dataset: {str(e)}")
            self.documents = []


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
        # return (cfg.DATA_PATH / "gutenberg-corpus-09-2020.jsonl.gz").exists()
        return (cfg.DATA_PATH / "GUTINDEX.zip").exists()
    
    def save_to_json(self, filename: str = "sample_1_gutenberg.json.gz", split_paragraphs: bool = False):
        # save 100 documents to one big file

        output_path = cfg.DATA_PATH / filename
        structured = []

        for i, doc in enumerate(self.documents):
            if split_paragraphs:
                paragraphs = [p.strip() for p in doc.split('\n') if p.strip()]
                structured.append({"id": i, "paragraphs": paragraphs})
            else:
                structured.append({"id": i, "text": doc})

        try:
            with gzip.open(output_path, 'wt', encoding='utf-8') as out:
                json.dump(structured, out, ensure_ascii=False, indent=2)
            logger.info(f"Saved {len(structured)} entries to: {output_path}")
        except Exception as e:
            logger.error(f"Failed to save output file: {str(e)}")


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

    dataset = Dataset.get("gutenberg")

    for i, doc in enumerate(dataset):
        print(f"\n--- Document {i + 1} ---\n")
        print(doc)
        if i == 2:
            break