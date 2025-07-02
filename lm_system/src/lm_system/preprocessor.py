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
    
    Performs the following normalization steps:
    1. Special character handling (replace/normalize symbols)
    2. Whitespace normalization (consistent spacing)
    3. Case normalization (lowercase all text)
    4. Punctuation handling (separate punctuation from words)
    5. Number normalization (replace digits with [NUM] token)
    """
    preprocessor_name = "input"

    def __init__(self):
        super().__init__()
        # Common punctuation characters to separate from words
        self.punctuation = r'([.,!?;:()[\]{}"\'-])'
        # Regex for detecting sentence boundaries
        self.sentence_boundary = re.compile(r'(?<=[.!?])\s+')

    def __call__(self, text: str) -> str:
        """Preprocess and normalize text
        
        Args:
            text: Input text
            
        Returns:
            Normalized text
        """
        if not text:
            return text
            
        # 1. Handle special characters
        text = self._handle_special_chars(text)
        
        # 2. Normalize whitespace
        text = self._normalize_whitespace(text)
        
        # 3. Convert to lowercase. NOTE: should be model-dependent
        # text = text.lower()
        
        # 4. Handle punctuation (add spaces around punctuation) NOTE: Let tokenizer do this
        # text = self._handle_punctuation(text)
        
        # 5. Normalize numbers. NOTE: Let tokenizer do this
        # text = self._normalize_numbers(text)
        
        # Note: We don't add [START] and [END] tokens here because:
        # - They are not used in this system for next-word prediction tasks
        # - Models were trained without special tokens (training-inference consistency)
        # - Only technical tokens like [PAD] and [UNK] are used when needed
        
        return text
        
    def _handle_special_chars(self, text: str) -> str:
        """Replace or normalize special characters
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized special characters
        """
        # Replace common currency symbols with [CURRENCY]
        # text = re.sub(r'[$€¥£]', ' [CURRENCY] ', text)
        text = re.sub(r'[$€¥£]', ' $ ', text)
        
        # Replace common emoji patterns with [EMOJI]
        emoji_pattern = re.compile(
            "["
            "\U0001F600-\U0001F64F"  # emoticons
            "\U0001F300-\U0001F5FF"  # symbols & pictographs
            "\U0001F680-\U0001F6FF"  # transport & map symbols
            "\U0001F700-\U0001F77F"  # alchemical symbols
            "\U0001F780-\U0001F7FF"  # Geometric Shapes
            "\U0001F800-\U0001F8FF"  # Supplemental Arrows-C
            "\U0001F900-\U0001F9FF"  # Supplemental Symbols and Pictographs
            "\U0001FA00-\U0001FA6F"  # Chess Symbols
            "\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
            "\u2702-\u27B0"          # Dingbats
            "]+"
        )
        # text = emoji_pattern.sub(' [EMOJI] ', text)
        text = emoji_pattern.sub(' ', text)
        
        # Remove HTML entities
        text = re.sub(r'&[a-z]+;', ' ', text)
        
        # Normalize different quote styles
        text = re.sub(r'["\'`]', '"', text)
        
        return text
        
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized whitespace
        """
        # Replace tabs and newlines with spaces
        text = re.sub(r'[\t\n\r\f\v]', ' ', text)
        
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Remove leading and trailing whitespace
        text = text.strip()
        
        return text
        
    def _handle_punctuation(self, text: str) -> str:
        """Handle punctuation by adding spaces around it
        
        Args:
            text: Input text
            
        Returns:
            Text with separated punctuation
        """
        # Add space before and after punctuation
        text = re.sub(self.punctuation, r' \1 ', text)
        
        # Fix multiple spaces that might have been introduced
        text = re.sub(r' +', ' ', text)
        
        return text.strip()
        
    def _normalize_numbers(self, text: str) -> str:
        """Normalize numbers in text
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized numbers
        """
        # Replace digits with [NUM] token
        text = re.sub(r'\b\d+\b', '[NUM]', text)
        
        # Handle common number formats (with commas, decimals, etc.)
        text = re.sub(r'\b\d+[.,]\d+\b', '[NUM]', text)
        
        return text 
    
    @classmethod
    def is_available(cls) -> bool:
        """ Check if the static/prepared resources to load this dataset are available """
        return True


if __name__ == "__main__":
    print('Available Preprocessors: ')
    print(Preprocessor.available())
