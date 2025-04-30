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

class HarryPotterDataset(Dataset):
    
    dataset_name = "harry-potter"

    def __init__(self):
        super().__init__()
        self.text = open(cfg.DATA_PATH / self.dataset_name / "01-sorcers-stone.txt").read()

    @classmethod
    def is_available(cls):

        return (cfg.DATA_PATH / cls.dataset_name / "01-sorcers-stone.txt").exists()
    

if __name__ == "__main__":
    print('Available Datasets: ')
    print(Dataset.available())
