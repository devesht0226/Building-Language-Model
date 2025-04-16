""" Various preprocessor classes. 
Each preprocessor should inherit from `Preprocessor` and declare a `preprocessor_name`

Use preprocessors before the training to convert the raw (soruce) documents into normalized text for training. This should not be part of the configuration to reduce complexity.

Usage:
>>> from lm_system.preprocessor import Preprocessor
>>> preprocessor = Preprocessor.get(<preprocessor_name>)
>>> preprocessed_string = preprocessor(<string>)
"""
import lm_system.settings as cfg
from typing import List
from abc import ABC
import re


class Preprocessor(ABC):
    """Preprocessor Baseclass 
    To add a new preprocessor, create a new class that inherits from `Preprocessor`, 
    set the `preprocessor_name` property, and overwrite the `__call__()` class. 
    """
    @classmethod
    def get(cls, preprocessor_name) -> List[str]:
        """ Getter. Return a new instance of the `Preprocessor` subclass
        with the matching `preprocessor_name`
        """
        for preprocessor in cls.__subclasses__():
            if preprocessor_name == preprocessor.preprocessor_name: 
                return preprocessor()
        raise ValueError(f"No registered preprocessor with the name {preprocessor_name}")
    
    @classmethod
    def available(cls):
        return [preprocessor.preprocessor_name 
                for preprocessor in cls.__subclasses__()
                if preprocessor.is_available()]


class VerbatimPreprocessor(Preprocessor):
    """Verbatim Preprocessor. It returns the text as-is without changes.

    This is intended more as a dummy for tests or to work with already preprocessed text.  
    """
    preprocessor_name = "verbatim"

    def __init__(self):
        super().__init__()

    def __call__(self, text: str) -> str:
        return text 
    
    @classmethod
    def is_available(cls) -> bool:
        """ Check if the static/prepared resources to load this dataset are available """
        return True


class InputPreprocessor(Preprocessor):
    """This is the general-purpose preprocessor meant to normalize the model input given by the user. 
    """
    preprocessor_name = "input"

    def __init__(self):
        super().__init__()

    def __call__(self, text: str) -> str:
        """ TODO """
        return text 
    
    @classmethod
    def is_available(cls) -> bool:
        """ Check if the static/prepared resources to load this dataset are available """
        return True


if __name__ == "__main__":
    print('Available Preprocessors: ')
    print(Preprocessor.available())
