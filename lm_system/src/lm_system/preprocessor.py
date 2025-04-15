""" Various preprocessor classes. 
Each preprocessor should inherit from `Preprocessor` and declare a `preprocessor_name`

Usage:
>>> from lm_system.preprocessor import Preprocessor
>>> preprocessor = Preprocessor.get(<preprocessor_name>)
>>> preprocessed_string = preprocessor(<string>)
"""
import lm_system.settings as cfg
from abc import ABC
import re


class Preprocessor(ABC):
    """Preprocessor Baseclass 
    To add a new preprocessor, create a new class that inherits from `Preprocessor`, 
    set the `preprocessor_name` property, and overwrite the `__call__()` class. 
    """
    @classmethod
    def get(cls, preprocessor_name):
        """ Getter. Return a new instance of the `Preprocessor` subclass
        with the matching `preprocessor_name`
        """
        for tok in cls.__subclasses__():
            if preprocessor_name == tok.preprocessor_name: 
                return tok()
        raise ValueError(f"No registered tokenizer with the name {preprocessor_name}")


class VerbatimPreprocessor(Preprocessor):
    """Verbatim Preprocessor. It returns the text as-is without changes. 
    """
    preprocessor_name = "verbatim_preprocessor"

    def __init__(self):
        super().__init__()

    def __call__(self, text: str):
        return text 


if __name__ == "__main__":
    print('Available Preprocessors: ')
    print(Preprocessor.__subclasses__())
