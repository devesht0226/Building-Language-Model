""" Various preprocessor classes. 
Each preprocessor should inherit from `Preprocessor` and declare a `preprocessor_name`

Use preprocessors before the training to convert the raw (soruce) documents into normalized text for training. This should not be part of the configuration to reduce complexity.

Usage:
>>> from lm_system.preprocessor import Preprocessor
>>> preprocessor = Preprocessor.get(<preprocessor_name>)
>>> preprocessed_string = preprocessor(<string>)
"""
import lm_system.settings as cfg
from lm_system.utility.types import SpecialTokens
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


class UnifiedPreprocessor(Preprocessor):
    """Unified preprocessor that combines character normalization and sentence-level special tokens.
    
    This preprocessor handles all text preprocessing for both training and inference,
    ensuring complete consistency across the entire pipeline.
    
    Performs the following steps:
    1. Handle special characters (currency, emojis, HTML entities, quotes)
    2. Normalize whitespace (tabs, newlines, multiple spaces)
    3. Split document into sentences using boundary detection
    4. Add [START] token at the beginning of each sentence
    5. Add [END] token at the end of each sentence
    6. Return unified string with all preprocessing applied
    """
    preprocessor_name = "unified"

    def __init__(self): 
        super().__init__()
        # Common punctuation characters to separate from words
        self.punctuation = r'([.,!?;:()[\]{}"\'-])'
        # Regex for detecting sentence boundaries
        self.sentence_boundary = re.compile(r'(?<=[.!?])\s+')

        # Special tokens for sentence boundaries
        self.BOS_TOKEN = SpecialTokens.BOS.value
        self.EOS_TOKEN = SpecialTokens.EOS.value

    def __call__(self, document: str) -> str:
        """Complete preprocessing pipeline for text normalization and special token addition.
        
        Args:
            document: Raw document text
            
        Returns:
            Preprocessed string with normalized characters and sentence-level special tokens
        """
        if not document:
            return ""
        
        # 1. Handle special characters (from InputPreprocessor)
        document = self._handle_special_chars(document)
        
        # 2. Normalize whitespace (from InputPreprocessor)
        document = self._normalize_whitespace(document)
        
        # 3. Convert to lowercase. NOTE: should be model-dependent
        # document = document.lower()
        
        # 4. Handle punctuation (add spaces around punctuation) NOTE: Let tokenizer do this
        # document = self._handle_punctuation(document)
        
        # 5. Normalize numbers. NOTE: Let tokenizer do this
        # document = self._normalize_numbers(document)
        
        # Note: We add [START] and [END] tokens here because:
        # - They are used in this system for sentence boundary learning
        # - Models are trained with special tokens for training-inference consistency
        # - This ensures models learn proper sentence structure
        
        # 6. Split into sentences (from TrainingPreprocessor)
        sentences = self._split_into_sentences(document)
        
        # 4. Add special tokens to each sentence (from TrainingPreprocessor)
        processed_sentences = []
        for sentence in sentences:
            if sentence.strip():  # Skip empty sentences
                processed_sentence = f"{self.BOS_TOKEN} {sentence.strip()} {self.EOS_TOKEN}"
                processed_sentences.append(processed_sentence)
        
        # 5. Join all sentences into a single string
        return " ".join(processed_sentences)

    def _handle_special_chars(self, text: str) -> str:
        """Replace or normalize special characters (from InputPreprocessor).
        
        Args:
            text: Input text
            
        Returns:
            Text with normalized special characters
        """
        # Replace common currency symbols with $
        # Alternative: Replace with [CURRENCY] token
        # text = re.sub(r'[$€¥£]', ' [CURRENCY] ', text)
        text = re.sub(r'[$€¥£]', ' $ ', text)
        
        # Replace common emoji patterns with spaces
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
        # Alternative: Replace with [EMOJI] token
        # text = emoji_pattern.sub(' [EMOJI] ', text)
        text = emoji_pattern.sub(' ', text)
        
        # Remove HTML entities
        text = re.sub(r'&[a-z]+;', ' ', text)
        
        # Normalize different quote styles
        text = re.sub(r'["\'`]', '"', text)
        
        return text

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace in text (from InputPreprocessor).
        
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

    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using boundary detection (from TrainingPreprocessor)."""
        # Use the existing sentence boundary regex
        sentences = self.sentence_boundary.split(text)
        
        # Filter out empty sentences and clean up
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences

    def _handle_punctuation(self, text: str) -> str:
        """Handle punctuation by adding spaces around it (commented out - let tokenizer handle this).
        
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
        """Normalize numbers in text (commented out - let tokenizer handle this).
        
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
        """Check if the static/prepared resources to load this dataset are available"""
        return True


if __name__ == "__main__":
    print('Available Preprocessors: ')
    print(Preprocessor.available())
