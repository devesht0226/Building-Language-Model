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
from typing import List, Optional
from abc import ABC
import re
import unicodedata

# --- Constants for paragraph preprocessing (integration: finewiki / gutenberg-books) ---
BOS_TOKEN = "[BOS]"
EOS_TOKEN = "[EOS]"
MIN_PARAGRAPH_LENGTH = 100   # words
MAX_PARAGRAPH_LENGTH = 1024  # words
TARGET_AVERAGE_LENGTH = 550  # words
SPLIT_THRESHOLD = 800        # words
MERGE_THRESHOLD = 300        # words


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


class ParagraphPreprocessor(Preprocessor):
    """Enhanced paragraph-based preprocessor for stored preprocessed datasets (Issue #10).
    
    This preprocessor handles paragraph-based preprocessing with all enhancements:
    - Paragraph-based processing (not sentence-based)
    - Smart paragraph merging (< 100 words)
    - Long paragraph splitting (> 1000 words)
    - [SEP] token removal
    - \\n (escaped newline) removal
    - Content combination (title + number + text)
    - BOS/EOS tokens per paragraph
    - Enhanced quote and symbol normalization
    - Whitespace cleaning and normalization
    - Unicode normalization (NFKC)
    - Control character removal
    - Dataset-specific preprocessing rules
    - Chunked processing for large files
    
    Performs the following steps:
    1. Remove [SEP] tokens
    2. Remove \\n (escaped newlines) - convert to spaces
    3. Handle special characters (currency, emojis, HTML entities)
    4. Normalize quotes (' → ', " → ", `` → ")
    5. Normalize symbols (… → ..., — → -)
    6. Normalize whitespace (tabs, newlines, multiple spaces)
    7. Unicode normalization (NFKC form)
    8. Remove control characters
    9. Split into paragraphs (by \n\n)
    10. Combine related content (title + number + text)
    11. Smart paragraph merging (< 100 words merge with adjacent)
    12. Filter/split paragraphs (100-1000 words)
    13. Split long paragraphs (> 1000 words) into multiple lines
    14. Poetry/verse detection and special handling
    15. Paragraph continuity check (compare previous vs continue)
    16. Optimize average paragraph length (500-600 words)
    17. Add BOS/EOS tokens per paragraph
    18. Apply dataset-specific rules
    19. Ensure word boundaries
    20. Generate newlines - Group sentences every 4 and insert \n 
    """
    preprocessor_name = "paragraph"
    
    def __init__(self, min_paragraph_length: int = 100, max_paragraph_length: int = 1024):
        super().__init__()
        self.min_paragraph_length = min_paragraph_length
        self.max_paragraph_length = max_paragraph_length
        
        # Special tokens (for adding to paragraphs)
        self.BOS_TOKEN = SpecialTokens.BOS.value
        self.EOS_TOKEN = SpecialTokens.EOS.value
        
        # Reuse methods from UnifiedPreprocessor
        self._unified = UnifiedPreprocessor()
        
        # ----- Step 18: Full regex list (FineWiki / Gutenberg shared) -----
        self.reference_pattern = re.compile(r'\[\s*\d+\s*\]')
        self.reference_pattern_alt = re.compile(r'\(\s*\d+\s*\)')
        self.reference_pattern_sup = re.compile(r'\^\d+')
        self.reference_pattern_footnote = re.compile(r'\[\s*footnote\s*\d+\s*\]', re.IGNORECASE)
        self.reference_pattern_ref = re.compile(r'\[\s*ref\s*\d+\s*\]', re.IGNORECASE)
        self.article_sep_pattern = re.compile(r'^={3,}.*?={3,}$', re.MULTILINE)
        self.long_sep_pattern = re.compile(r'^={80,}$', re.MULTILINE)
        self.markdown_header_pattern = re.compile(r'^#{1,6}\s+', re.MULTILINE)
        self.box_drawing_pattern = re.compile(r'[\u2500-\u257F]')
        self.ascii_box_pattern = re.compile(r'^[+\-|=\s]{3,}$', re.MULTILINE)
        self.table_row_sep_pattern = re.compile(r'^[-:\s\|]+$', re.MULTILINE)
        self.markdown_separator_with_content = re.compile(r'={3,}[^=]*={3,}', re.MULTILINE)
        self.markdown_header_with_content = re.compile(r'#{1,6}[^#\n]*#{1,6}', re.MULTILINE)
        self.markdown_header_simple = re.compile(r'^#{1,6}\s*[^#\n]+$', re.MULTILINE)
        self.parenthetical_quoted = re.compile(r'\(["\']([^"\']*)["\']\)')
        self.parenthetical_simple = re.compile(r'\(([^)]{1,200})\)')
        self.square_brackets_content = re.compile(r'\[([^\]]{1,200})\]')
        self.curly_brackets_content = re.compile(r'\{([^}]{1,200})\}')
        self.dash_separator_line = re.compile(r'^[-]{5,}$', re.MULTILINE)
        self.equals_separator_line = re.compile(r'^[=]{5,}$', re.MULTILINE)
        self.mixed_separator_line = re.compile(r'^[-=\s]{5,}$', re.MULTILINE)
        self.standalone_at_symbol = re.compile(r'\s@\s|^@\s|@$')
        self.angle_brackets = re.compile(r'<[^>]{0,200}>')
        self.degree_symbols = re.compile(r'[°∠]')
        self.date_metadata_patterns = [
            re.compile(r'^(Published|Publication date|Release date|Date)[:\s]+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+\d{4}\s*$', re.IGNORECASE | re.MULTILINE),
            re.compile(r'^(Published|Publication date|Release date|Date)[:\s]+\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\s*$', re.IGNORECASE | re.MULTILINE),
            re.compile(r'^(Published|Publication date|Release date|Date)[:\s]+\d{4}[/-]\d{1,2}[/-]\d{1,2}\s*$', re.IGNORECASE | re.MULTILINE),
        ]
        self.year_metadata_patterns = [
            re.compile(r'^(Copyright|©|\(c\))\s+(19|20)\d{2}\s*$', re.IGNORECASE | re.MULTILINE),
            re.compile(r'^(Year|Release year)[:\s]+(19|20)\d{2}\s*$', re.IGNORECASE | re.MULTILINE),
        ]
        self.author_metadata_patterns = [
            re.compile(r'^(Author|Writer|Creator|By)[:\s]+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s*$', re.IGNORECASE | re.MULTILINE),
            re.compile(r'^(Written by|Authored by|Created by)[:\s]+[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\s*$', re.IGNORECASE | re.MULTILINE),
        ]
        self.url_patterns = [
            re.compile(r'https?://[^\s]+'),
            re.compile(r'www\.[^\s]+'),
            re.compile(r'[a-zA-Z0-9-]+\.[a-zA-Z]{2,}(?:/[^\s]*)?'),
            re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'),
        ]
        self.table_patterns = [
            re.compile(r'^\s*\|.*\|\s*$', re.MULTILINE),
            re.compile(r'^\s*[+-]+\s*$', re.MULTILINE),
            re.compile(r'^\s*\|\s*[^|]+\s*\|\s*$', re.MULTILINE),
        ]
        self.metadata_patterns = [
            re.compile(r'\b(ISBN|ISSN|DOI|PMID|PMCID)[:\s-]?[\d\w-]+\b', re.IGNORECASE),
            re.compile(r'\b(Retrieved|Accessed|Last modified|Updated)\s+(?:on\s+)?(?:January|February|March|April|May|June|July|August|September|October|November|December)?\s*\d{1,2},?\s*\d{4}\b', re.IGNORECASE),
        ]
    
    def preprocess(self, text: str, dataset_name: Optional[str] = None, skip_metadata_removal: bool = False) -> str:
        """Canonical preprocessing API for chunked preprocessor (finewiki / gutenberg-books integration).
        
        Args:
            text: Raw text (combined batch)
            dataset_name: Dataset name for dataset-specific rules
            skip_metadata_removal: If True, skip Step 18 dataset-specific rules (e.g. for already-cleaned gutenberg_big)
            
        Returns:
            Preprocessed string, one paragraph per line, each line [BOS] ... [EOS]
        """
        return self.__call__(document=text, dataset_name=dataset_name, skip_metadata_removal=skip_metadata_removal)

    def __call__(self, document: str, dataset_name: Optional[str] = None, skip_metadata_removal: bool = False) -> str:
        """Complete paragraph-based preprocessing pipeline.
        
        Args:
            document: Raw document text
            dataset_name: Optional dataset name for dataset-specific rules
            skip_metadata_removal: If True, skip Step 18 (dataset-specific metadata/artifact removal)
            
        Returns:
            Preprocessed string with paragraphs separated by \n\n
        """
        if not document:
            return ""
        
        # 1. Remove [SEP] tokens
        document = self._remove_sep_tokens(document)
        
        # 2. Remove \\n (escaped newlines) - convert to spaces
        document = self._remove_escaped_newlines(document)
        
        # 3. Handle special characters (from UnifiedPreprocessor)
        document = self._unified._handle_special_chars(document)
        
        # 4. Normalize quotes (' → ', " → ", `` → ")
        document = self._normalize_quotes(document)
        
        # 5. Normalize symbols (… → ..., — → -)
        document = self._normalize_symbols(document)
        
        # 6. Fix abbreviation spacing (e.g., 'M r.' → 'Mr.')
        document = self._fix_abbreviation_spacing(document)
        
        # 7. Normalize whitespace (from UnifiedPreprocessor)
        document = self._unified._normalize_whitespace(document)
        
        # 8. Unicode normalization (NFKC)
        document = self._normalize_unicode(document)
        
        # 9. Remove control characters
        document = self._remove_control_chars(document)
        
        # 10. Split into paragraphs
        paragraphs = self._split_into_paragraphs(document)
        
        # 11. Combine related content (title + number + text)
        paragraphs = self._combine_related_content(paragraphs, dataset_name)
        
        # 12. Smart paragraph merging (< 100 words merge with adjacent)
        paragraphs = self._merge_short_paragraphs(paragraphs)
        
        # 13. Process each paragraph: check word count and split if needed
        processed_paragraphs = []
        for paragraph in paragraphs:
            word_count = self._count_words(paragraph)
            
            # Skip empty paragraphs
            if word_count == 0:
                continue
            
            # If paragraph is too short, skip (should have been merged)
            if word_count < self.min_paragraph_length:
                continue
            
            # If paragraph is too long, split it
            if word_count > self.max_paragraph_length:
                split_parts = self._split_long_paragraph(paragraph)
                processed_paragraphs.extend(split_parts)
            else:
                # Paragraph is perfect size (100-1000 words)
                processed_paragraphs.append(paragraph)
        
        # 14. Detect and handle poetry/verse
        processed_paragraphs = self._handle_poetry_verse(processed_paragraphs)
        
        # 15. Paragraph continuity check and optimization
        processed_paragraphs = self._optimize_paragraph_continuity(processed_paragraphs)
        
        # 16. Optimize average paragraph length
        processed_paragraphs = self._optimize_average_length(processed_paragraphs)
        
        # 17. Add BOS/EOS tokens per paragraph
        processed_paragraphs = [self._add_paragraph_tokens(p) for p in processed_paragraphs if p.strip()]
        
        # 18. Apply dataset-specific rules (skip when skip_metadata_removal=True, e.g. gutenberg_big)
        if dataset_name and not skip_metadata_removal:
            processed_paragraphs = self._step_18_apply_dataset_specific_rules(processed_paragraphs, dataset_name)
        
        # 19. Ensure paragraphs start and end at word boundaries
        processed_paragraphs = [self._ensure_word_boundaries(p) for p in processed_paragraphs]
        
        # 20. Generate newlines - Group sentences every 4 and insert \n 
        processed_paragraphs = [self._step_20_generate_newlines(p) for p in processed_paragraphs]

        # Join paragraphs with single newline (no empty lines)
        return "\n".join(processed_paragraphs)
    
    def _remove_sep_tokens(self, text: str) -> str:
        """Remove [SEP] tokens from text.
        
        Args:
            text: Text that may contain [SEP] tokens
            
        Returns:
            Text with [SEP] tokens removed
        """
        # Remove [SEP] tokens (case-insensitive)
        text = re.sub(r'\[SEP\]', '', text, flags=re.IGNORECASE)
        # Also handle variations like [sep], [Sep], etc.
        text = re.sub(r'\[sep\]', '', text)
        return text
    
    def _remove_escaped_newlines(self, text: str) -> str:
        """Remove \\n (escaped newlines) and convert to spaces.
        
        Args:
            text: Text that may contain \\n (escaped newlines)
            
        Returns:
            Text with \\n converted to spaces
        """
        # Replace \\n (escaped newline) with space
        text = re.sub(r'\\n', ' ', text)
        # Also handle \n (single backslash) if present
        text = re.sub(r'\\n', ' ', text)
        return text
    
    def _count_words(self, text: str) -> int:
        """Count words in text.
        
        Args:
            text: Text to count words in
            
        Returns:
            Number of words
        """
        if not text or not text.strip():
            return 0
        return len(text.split())
    
    def _combine_related_content(self, paragraphs: List[str], dataset_name: Optional[str] = None) -> List[str]:
        """Combine related content (title + number + text) into single paragraphs.
        
        For Shakespeare: Combines "THE SONNETS", "1", and content into one paragraph.
        
        Args:
            paragraphs: List of paragraphs
            dataset_name: Optional dataset name for dataset-specific rules
            
        Returns:
            List of paragraphs with related content combined
        """
        if not paragraphs:
            return []
        
        # Filter out empty paragraphs first
        paragraphs = [p.strip() for p in paragraphs if p.strip()]
        
        combined = []
        i = 0
        
        while i < len(paragraphs):
            current = paragraphs[i].strip()
            if not current:
                i += 1
                continue
            
            # For Shakespeare dataset: Look for patterns like "THE SONNETS" followed by number
            if dataset_name == "shakespeare":
                # Check if current paragraph is a title (like "THE SONNETS")
                # Title is all uppercase and short (<= 5 words)
                is_title = (current.isupper() and len(current.split()) <= 5 and 
                           len(current) > 3 and not current.isdigit())
                
                if is_title:
                    # Look ahead for number and content
                    combined_parts = [current]
                    i += 1
                    
                    # Look for number (next paragraph)
                    if i < len(paragraphs):
                        next_para = paragraphs[i].strip()
                        # Check if next is a number (sonnet number)
                        if next_para.isdigit() or (len(next_para) <= 3 and next_para.replace('.', '').isdigit()):
                            combined_parts.append(next_para)
                            i += 1
                            
                            # Continue combining content until we hit another title or number
                            while i < len(paragraphs):
                                next_para = paragraphs[i].strip()
                                if not next_para:
                                    i += 1
                                    continue
                                
                                # Stop if we hit another title
                                if (next_para.isupper() and len(next_para.split()) <= 5 and 
                                    len(next_para) > 3 and not next_para.isdigit()):
                                    break
                                # Stop if we hit a number (new sonnet)
                                if next_para.isdigit() or (len(next_para) <= 3 and next_para.replace('.', '').isdigit()):
                                    break
                                
                                # Add to combined text
                                combined_parts.append(next_para)
                                i += 1
                            
                            # Combine all parts
                            combined_text = " ".join(combined_parts)
                            combined.append(combined_text)
                            continue
            
            # Default: keep paragraph as is
            combined.append(current)
            i += 1
        
        return combined
    
    def _merge_short_paragraphs(self, paragraphs: List[str]) -> List[str]:
        """Merge short paragraphs (< 100 words) with adjacent paragraphs.
        
        Args:
            paragraphs: List of paragraphs
            
        Returns:
            List of paragraphs with short ones merged
        """
        if not paragraphs:
            return []
        
        merged = []
        i = 0
        
        while i < len(paragraphs):
            current = paragraphs[i].strip()
            current_word_count = self._count_words(current)
            
            # If paragraph is >= 100 words, keep it
            if current_word_count >= self.min_paragraph_length:
                merged.append(current)
                i += 1
                continue
            
            # Paragraph is < 100 words, try to merge
            # First try with previous paragraph
            if merged and current_word_count < self.min_paragraph_length:
                prev = merged[-1]
                prev_word_count = self._count_words(prev)
                combined = f"{prev} {current}"
                combined_word_count = self._count_words(combined)
                
                # If combined <= 1000 words, merge with previous
                if combined_word_count <= self.max_paragraph_length:
                    merged[-1] = combined
                    i += 1
                    continue
            
            # Can't merge with previous, try with next paragraph
            if i + 1 < len(paragraphs):
                next_para = paragraphs[i + 1].strip()
                next_word_count = self._count_words(next_para)
                combined = f"{current} {next_para}"
                combined_word_count = self._count_words(combined)
                
                # If combined <= 1000 words, merge with next
                if combined_word_count <= self.max_paragraph_length:
                    merged.append(combined)
                    i += 2
                    continue
            
            # Can't merge, discard (too short and can't merge)
            i += 1
        
        return merged
    
    def _split_long_paragraph(self, paragraph: str) -> List[str]:
        """Split long paragraph (> 1000 words) into multiple lines.
        
        Each split part should be 100-1000 words.
        Splits at sentence boundaries (. ? !) when possible.
        Does NOT split between title abbreviations (Mr., Mrs., Dr., etc.) and names.
        
        Args:
            paragraph: Paragraph to split
            
        Returns:
            List of split paragraphs (each 100-1000 words)
        """
        word_count = self._count_words(paragraph)
        
        # If paragraph is within limits, return as is
        if word_count <= self.max_paragraph_length:
            return [paragraph]
        
        # Split into sentences first
        sentences = self._split_into_sentences(paragraph)
        
        if not sentences:
            # Can't split, discard
            return []
        
        # Title abbreviations that should stay with following names
        title_patterns = [r'Mr\.', r'Mrs\.', r'Ms\.', r'Dr\.', r'Prof\.', r'Rev\.', r'Sr\.', r'Jr\.']
        title_regex = re.compile(r'\b(' + '|'.join(title_patterns) + r')\s*$', re.IGNORECASE)
        
        # Build split paragraphs
        split_paragraphs = []
        current_para = []
        current_word_count = 0
        i = 0
        
        while i < len(sentences):
            sentence = sentences[i]
            sentence_word_count = self._count_words(sentence)
            
            # Check if current sentence ends with title abbreviation
            ends_with_title = bool(title_regex.search(sentence.strip()))
            
            # Check if next sentence starts with capital letter (likely a name)
            next_starts_with_capital = False
            if i + 1 < len(sentences):
                next_sentence = sentences[i + 1].strip()
                if next_sentence and next_sentence[0].isupper():
                    next_starts_with_capital = True
            
            # Check if we should keep title + name together BEFORE checking word count
            if ends_with_title and next_starts_with_capital and i + 1 < len(sentences):
                # Keep title and name together
                next_sentence = sentences[i + 1]
                combined_sentence = f"{sentence} {next_sentence}"
                combined_word_count = self._count_words(combined_sentence)
                
                # If adding combined would exceed max, save current and start new
                if current_word_count + combined_word_count > self.max_paragraph_length:
                    if current_para:
                        # Save current paragraph if it has enough words
                        para_text = " ".join(current_para)
                        if self._count_words(para_text) >= self.min_paragraph_length:
                            split_paragraphs.append(para_text)
                        # If too short, try to merge with next
                        elif split_paragraphs:
                            # Merge with previous split paragraph if possible
                            prev = split_paragraphs[-1]
                            combined_prev = f"{prev} {para_text}"
                            if self._count_words(combined_prev) <= self.max_paragraph_length:
                                split_paragraphs[-1] = combined_prev
                    
                    # Start new paragraph with combined sentence
                    current_para = [combined_sentence]
                    current_word_count = combined_word_count
                    i += 2  # Skip both sentences as we combined them
                    continue
                else:
                    # Combined fits - add to current paragraph
                    current_para.append(combined_sentence)
                    current_word_count += combined_word_count
                    i += 2  # Skip both sentences as we combined them
                    continue
            
            # Normal processing: If adding this sentence would exceed max, save current and start new
            if current_word_count + sentence_word_count > self.max_paragraph_length:
                if current_para:
                    # Save current paragraph if it has enough words
                    para_text = " ".join(current_para)
                    if self._count_words(para_text) >= self.min_paragraph_length:
                        split_paragraphs.append(para_text)
                    # If too short, try to merge with next
                    elif split_paragraphs:
                        # Merge with previous split paragraph if possible
                        prev = split_paragraphs[-1]
                        combined_prev = f"{prev} {para_text}"
                        if self._count_words(combined_prev) <= self.max_paragraph_length:
                            split_paragraphs[-1] = combined_prev
                
                # Start new paragraph
                current_para = [sentence]
                current_word_count = sentence_word_count
            else:
                # Add to current paragraph
                current_para.append(sentence)
                current_word_count += sentence_word_count
            
            i += 1
        
        # Add remaining paragraph
        if current_para:
            para_text = " ".join(current_para)
            if self._count_words(para_text) >= self.min_paragraph_length:
                split_paragraphs.append(para_text)
            elif split_paragraphs:
                # Try to merge with previous
                prev = split_paragraphs[-1]
                combined = f"{prev} {para_text}"
                if self._count_words(combined) <= self.max_paragraph_length:
                    split_paragraphs[-1] = combined
        
        return split_paragraphs if split_paragraphs else []
    
    def _is_poetry_verse(self, paragraph: str) -> bool:
        """Detect if paragraph is poetry or verse.
        
        Poetry indicators:
        - Many short lines (average < 10 words per line)
        - Regular line breaks (many \n characters)
        - Rhyme patterns (optional - can be enhanced)
        - Verse structure
        
        Args:
            paragraph: Paragraph to check
            
        Returns:
            True if poetry/verse, False otherwise
        """
        lines = paragraph.split('\n')
        if len(lines) < 3:
            return False
        
        # Check average words per line
        total_words = self._count_words(paragraph)
        avg_words_per_line = total_words / len(lines)
        
        # Poetry typically has shorter lines
        if avg_words_per_line < 10 and len(lines) >= 3:
            return True
        
        # Check for verse structure (many line breaks, short lines)
        if len(lines) >= 5:
            short_lines = sum(1 for line in lines if self._count_words(line) < 8)
            if short_lines >= len(lines) * 0.6:  # 60% of lines are short
                return True
        
        return False
    
    def _handle_poetry_verse(self, paragraphs: List[str]) -> List[str]:
        """Handle poetry/verse paragraphs specially.
        
        For poetry:
        - Preserve line structure
        - Merge multiple short verse lines into paragraphs (100-1000 words)
        - Keep verse breaks where meaningful
        
        Args:
            paragraphs: List of paragraphs
            
        Returns:
            List of processed paragraphs with poetry handled
        """
        if not paragraphs:
            return []
        
        processed = []
        poetry_buffer = []
        
        for para in paragraphs:
            if self._is_poetry_verse(para):
                # Add to poetry buffer
                poetry_buffer.append(para)
                
                # Check if buffer is large enough
                combined = "\n".join(poetry_buffer)
                word_count = self._count_words(combined)
                
                if word_count >= self.min_paragraph_length:
                    # If buffer reaches minimum, save it
                    if word_count <= self.max_paragraph_length:
                        processed.append(combined)
                        poetry_buffer = []
                    else:
                        # Too long, split it
                        # Keep first part, continue with rest
                        lines = combined.split('\n')
                        current = []
                        current_words = 0
                        
                        for line in lines:
                            line_words = self._count_words(line)
                            if current_words + line_words > self.max_paragraph_length and current:
                                processed.append("\n".join(current))
                                current = [line]
                                current_words = line_words
                            else:
                                current.append(line)
                                current_words += line_words
                        
                        if current:
                            poetry_buffer = current if self._count_words("\n".join(current)) < self.min_paragraph_length else []
                            if poetry_buffer:
                                processed.append("\n".join(current))
                                poetry_buffer = []
            else:
                # Not poetry - flush buffer first
                if poetry_buffer:
                    combined = "\n".join(poetry_buffer)
                    if self._count_words(combined) >= self.min_paragraph_length:
                        processed.append(combined)
                    poetry_buffer = []
                
                # Add regular paragraph
                processed.append(para)
        
        # Flush remaining poetry buffer
        if poetry_buffer:
            combined = "\n".join(poetry_buffer)
            if self._count_words(combined) >= self.min_paragraph_length:
                processed.append(combined)
        
        return processed
    
    def _check_paragraph_continuity(self, prev_para: str, current_para: str) -> bool:
        """Check if previous paragraph should continue with current paragraph.
        
        Rough check based on:
        - Sentence endings (if prev ends with period, less likely to continue)
        - Word overlap (common words suggest continuity)
        - Length (short paragraphs more likely to continue)
        
        Args:
            prev_para: Previous paragraph
            current_para: Current paragraph
            
        Returns:
            True if paragraphs should continue/merge, False otherwise
        """
        if not prev_para or not current_para:
            return False
        
        # Check if previous paragraph ends with sentence ending
        prev_ends_sentence = prev_para.rstrip().endswith(('.', '!', '?'))
        
        # If previous ends with sentence, less likely to continue
        if prev_ends_sentence:
            return False
        
        # Check word overlap (simple heuristic)
        prev_words = set(prev_para.lower().split()[:20])  # First 20 words
        current_words = set(current_para.lower().split()[:20])  # First 20 words
        
        # Common words (excluding very common words)
        common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        prev_words -= common_words
        current_words -= common_words
        
        overlap = len(prev_words & current_words)
        
        # If significant overlap, likely to continue
        if overlap >= 3:
            return True
        
        # If both paragraphs are short, more likely to continue
        prev_words_count = self._count_words(prev_para)
        current_words_count = self._count_words(current_para)
        
        if prev_words_count < 200 and current_words_count < 200:
            return True
        
        return False
    
    def _optimize_paragraph_continuity(self, paragraphs: List[str]) -> List[str]:
        """Optimize paragraphs by checking continuity.
        
        Compare previous paragraph with current to see if they should merge.
        Only merge if:
        - They should continue (continuity check passes)
        - Combined length <= max_paragraph_length
        - Combined length >= min_paragraph_length
        
        Args:
            paragraphs: List of paragraphs
            
        Returns:
            List of optimized paragraphs
        """
        if len(paragraphs) <= 1:
            return paragraphs
        
        optimized = []
        i = 0
        
        while i < len(paragraphs):
            current = paragraphs[i]
            
            if i == 0:
                # First paragraph, just add it
                optimized.append(current)
                i += 1
                continue
            
            # Check continuity with previous
            prev = optimized[-1]
            
            if self._check_paragraph_continuity(prev, current):
                # Should continue - try to merge
                combined = f"{prev} {current}"
                combined_words = self._count_words(combined)
                
                if combined_words <= self.max_paragraph_length:
                    # Merge them
                    optimized[-1] = combined
                    i += 1
                    continue
            
            # Don't merge - add as separate
            optimized.append(current)
            i += 1
        
        return optimized
    
    def _optimize_average_length(self, paragraphs: List[str]) -> List[str]:
        """Optimize paragraphs to achieve average length of 500-600 words.
        
        Strategy:
        - If paragraph > 800 words, consider splitting (if > 1000, must split)
        - If paragraph < 300 words and can merge with next, merge
        - Aim for average around 500-600 words
        
        Args:
            paragraphs: List of paragraphs
            
        Returns:
            List of optimized paragraphs
        """
        if not paragraphs:
            return []
        
        optimized = []
        target_avg = 550  # Target average: 500-600 words
        split_threshold = 800  # Consider splitting if > 800 words
        
        i = 0
        while i < len(paragraphs):
            para = paragraphs[i]
            word_count = self._count_words(para)
            
            # If > 1000 words, must split (handled earlier, but check again)
            if word_count > self.max_paragraph_length:
                split_parts = self._split_long_paragraph(para)
                optimized.extend(split_parts)
                i += 1
                continue
            
            # If > 800 words and can split nicely, consider splitting
            if word_count > split_threshold:
                # Try to split at good point (around 500-600 words)
                sentences = self._split_into_sentences(para)
                if len(sentences) > 1:
                    # Try to split into two parts of ~500-600 words each
                    mid_point = len(sentences) // 2
                    first_part = " ".join(sentences[:mid_point])
                    second_part = " ".join(sentences[mid_point:])
                    
                    first_words = self._count_words(first_part)
                    second_words = self._count_words(second_part)
                    
                    # If both parts are >= 100 words, split
                    if (first_words >= self.min_paragraph_length and 
                        second_words >= self.min_paragraph_length and
                        first_words <= self.max_paragraph_length and
                        second_words <= self.max_paragraph_length):
                        optimized.append(first_part)
                        optimized.append(second_part)
                        i += 1
                        continue
            
            # If 300-600 words, consider splitting into 2-3 paragraphs for better distribution
            if 300 <= word_count <= 600:
                sentences = self._split_into_sentences(para)
                if len(sentences) >= 3:  # Need at least 3 sentences to split into 3 paragraphs
                    # Try to split into 3 paragraphs
                    total_sentences = len(sentences)
                    part1_end = total_sentences // 3
                    part2_end = (total_sentences * 2) // 3
                    
                    part1 = " ".join(sentences[:part1_end])
                    part2 = " ".join(sentences[part1_end:part2_end])
                    part3 = " ".join(sentences[part2_end:])
                    
                    part1_words = self._count_words(part1)
                    part2_words = self._count_words(part2)
                    part3_words = self._count_words(part3)
                    
                    # If all parts are >= 100 words, split into 3
                    if (part1_words >= self.min_paragraph_length and 
                        part2_words >= self.min_paragraph_length and
                        part3_words >= self.min_paragraph_length and
                        part1_words <= self.max_paragraph_length and
                        part2_words <= self.max_paragraph_length and
                        part3_words <= self.max_paragraph_length):
                        optimized.append(part1)
                        optimized.append(part2)
                        optimized.append(part3)
                        i += 1
                        continue
                    # If can't split into 3, try splitting into 2
                    elif len(sentences) >= 2:
                        mid_point = len(sentences) // 2
                        first_part = " ".join(sentences[:mid_point])
                        second_part = " ".join(sentences[mid_point:])
                        
                        first_words = self._count_words(first_part)
                        second_words = self._count_words(second_part)
                        
                        # If both parts are >= 100 words, split into 2
                    if (first_words >= self.min_paragraph_length and 
                        second_words >= self.min_paragraph_length and
                        first_words <= self.max_paragraph_length and
                        second_words <= self.max_paragraph_length):
                        optimized.append(first_part)
                        optimized.append(second_part)
                        i += 1
                        continue
            
            # If < 300 words, try to merge with next
            if word_count < 300 and i + 1 < len(paragraphs):
                next_para = paragraphs[i + 1]
                next_words = self._count_words(next_para)
                combined = f"{para} {next_para}"
                combined_words = self._count_words(combined)
                
                if (combined_words <= self.max_paragraph_length and
                    combined_words >= self.min_paragraph_length):
                    optimized.append(combined)
                    i += 2
                    continue
            
            # Keep as is
            optimized.append(para)
            i += 1
        
        return optimized
    
    def _add_paragraph_tokens(self, paragraph: str) -> str:
        """Add BOS and EOS tokens to paragraph.
        
        Args:
            paragraph: Paragraph text
            
        Returns:
            Paragraph with BOS/EOS tokens (no spaces around tokens)
        """
        paragraph = paragraph.strip()
        if not paragraph:
            return ""
        return f"{self.BOS_TOKEN}{paragraph}{self.EOS_TOKEN}"
    
    def _normalize_unicode(self, text: str) -> str:
        """Normalize Unicode to NFKC form."""
        return unicodedata.normalize('NFKC', text)
    
    def _remove_control_chars(self, text: str) -> str:
        """Remove control characters (non-printable except newlines and tabs)."""
        # Keep newlines, tabs, and printable characters
        return ''.join(char for char in text if unicodedata.category(char)[0] != 'C' or char in '\n\t')
    
    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs by double newlines or paragraph breaks."""
        # First, normalize paragraph separators
        # Replace multiple newlines (3+) with double newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Split by double newlines (for raw input - will be converted to single newline in output)
        paragraphs = text.split("\n\n")
        
        # Clean and filter empty paragraphs
        cleaned_paragraphs = []
        for para in paragraphs:
            para = para.strip()
            if para:
                cleaned_paragraphs.append(para)
        
        return cleaned_paragraphs
    
    def _filter_paragraphs(self, paragraphs: List[str]) -> List[str]:
        """Filter paragraphs by minimum length."""
        return [p for p in paragraphs if len(p.split(" ")) >= self.min_paragraph_length]
    
    def _normalize_quotes(self, text: str) -> str:
        """Normalize quotes: ' → ', " → ", `` → "."""
        # Single quotes: ' ' ' → '
        text = re.sub(r'[\u2018\u2019\u201A]', "'", text)  # ' ' '
        # Double quotes: " " " → "
        text = re.sub(r'[\u201C\u201D\u201E]', '"', text)  # " " "
        # Backticks: ` → "
        text = re.sub(r'`', '"', text)
        return text
    
    def _normalize_symbols(self, text: str) -> str:
        """Normalize symbols: … → ..., — → -."""
        # Ellipsis: … → ...
        text = re.sub(r'…', '...', text)
        # Em dash: — → -
        text = re.sub(r'—', '-', text)
        # En dash: – → -
        text = re.sub(r'–', '-', text)
        return text
    
    def _fix_abbreviation_spacing(self, text: str) -> str:
        """Fix common abbreviation spacing issues (e.g., 'M r.' → 'Mr.')."""
        # Common abbreviations that might have incorrect spacing
        # Pattern: single letter + space + lowercase letter + period
        # This catches cases like "M r." → "Mr."
        abbreviation_fixes = {
            r'\bM\s+r\.': 'Mr.',
            r'\bM\s+rs\.': 'Mrs.',
            r'\bD\s+r\.': 'Dr.',
            r'\bP\s+rof\.': 'Prof.',
            r'\bJ\s+r\.': 'Jr.',
            r'\bS\s+r\.': 'Sr.',
            r'\bU\s+\.\s+S\s+\.': 'U.S.',
            r'\bU\s+\.\s+S\s+\.\s+A\.': 'U.S.A.',
            r'\bP\s+h\s+\.\s+D\.': 'Ph.D.',
            r'\bA\s+\.\s+M\.': 'A.M.',
            r'\bP\s+\.\s+M\.': 'P.M.',
            r'\ba\s+\.\s+m\.': 'a.m.',
            r'\bp\s+\.\s+m\.': 'p.m.',
        }
        
        for pattern, replacement in abbreviation_fixes.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        
        return text
    
    def _split_into_sentences(self, paragraph: str) -> List[str]:
        """Split paragraph into sentences with abbreviation handling.
        
        Args:
            paragraph: Paragraph text to split
            
        Returns:
            List of sentences
        """
        if not paragraph.strip():
            return []
        
        # Abbreviations that shouldn't split sentences (sorted by length descending to match longer ones first)
        abbreviations = [
            'U.S.A.', 'Ph.D.', 'A.M.', 'P.M.', 'a.m.', 'p.m.',
            'Dr.', 'Mr.', 'Mrs.', 'Ms.', 'Prof.', 'U.S.', 
            'etc.', 'vs.', 'Inc.', 'Ltd.', 'Jr.', 'Sr.'
        ]
        
        # Protect abbreviations by replacing them temporarily (longest first to avoid partial matches)
        protected_text = paragraph
        abbrev_map = {}
        for i, abbrev in enumerate(abbreviations):
            # Use word boundaries to avoid partial matches
            placeholder = f"__ABBREV{i}__"
            # Replace with word boundary awareness
            pattern = r'\b' + re.escape(abbrev) + r'\b'
            protected_text = re.sub(pattern, placeholder, protected_text)
            abbrev_map[placeholder] = abbrev
        
        # Split on sentence boundaries: . ! ? followed by space and capital letter or end of string
        # Pattern: punctuation + optional whitespace + (capital letter or end)
        sentence_endings = re.compile(r'([.!?])\s+(?=[A-Z])|([.!?])(?=\s*$)')
        sentences = []
        last_pos = 0
        
        for match in sentence_endings.finditer(protected_text):
            end_pos = match.end()
            # Include the punctuation in the sentence
            sentence = protected_text[last_pos:match.start() + 1].strip()
            if sentence:
                sentences.append(sentence)
            last_pos = end_pos
        
        # Add remaining text
        if last_pos < len(protected_text):
            remaining = protected_text[last_pos:].strip()
            if remaining:
                sentences.append(remaining)
        
        # If no sentences found, return the paragraph as one sentence
        if not sentences:
            return [paragraph.strip()] if paragraph.strip() else []
        
        # Restore abbreviations and clean sentences
        cleaned_sentences = []
        for sentence in sentences:
            # Restore abbreviations (in reverse order to handle nested placeholders)
            for placeholder, abbrev in sorted(abbrev_map.items(), key=lambda x: len(x[0]), reverse=True):
                sentence = sentence.replace(placeholder, abbrev)
            sentence = sentence.strip()
            if sentence:
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences if cleaned_sentences else [paragraph.strip()] if paragraph.strip() else []
    
    def _split_long_sentence(self, sentence: str, max_words: int = 1024) -> List[str]:
        """Split long sentences at sentence boundaries only (. ? !).
        
        Args:
            sentence: Sentence to split
            max_words: Maximum word count for a sentence (default: 1024)
            
        Returns:
            List of split sentences. If sentence > max_words and can't be split, returns empty list (discards).
        """
        word_count = len(sentence.split())
        if word_count <= max_words:
            return [sentence]
        
        # Split only on sentence boundaries: . ? !
        # Pattern: punctuation followed by space and capital letter, or end of string
        sentence_boundaries = re.compile(r'([.!?])\s+(?=[A-Z])|([.!?])(?=\s*$)')
        
        # Find all sentence boundary positions
        boundaries = []
        for match in sentence_boundaries.finditer(sentence):
            # Position after the punctuation
            boundaries.append(match.end())
        
        # If no sentence boundaries found, discard the sentence (too long and can't split)
        if not boundaries:
            return []  # Discard sentence longer than 1024 words with no sentence boundaries
        
        # Split at boundaries
        result = []
        last_pos = 0
        
        for boundary_pos in boundaries:
            # Extract sentence up to this boundary
            part = sentence[last_pos:boundary_pos].strip()
            if part:
                part_word_count = len(part.split())
                if part_word_count > max_words:
                    # This part is still too long, try recursive split
                    sub_parts = self._split_long_sentence(part, max_words)
                    if sub_parts:
                        result.extend(sub_parts)
                    # If can't split, discard this part
                else:
                    result.append(part)
            last_pos = boundary_pos
        
        # Add remaining text after last boundary
        if last_pos < len(sentence):
            remaining = sentence[last_pos:].strip()
            if remaining:
                remaining_word_count = len(remaining.split())
                if remaining_word_count > max_words:
                    # Try to split remaining part
                    sub_parts = self._split_long_sentence(remaining, max_words)
                    if sub_parts:
                        result.extend(sub_parts)
                    # If can't split, discard
                else:
                    result.append(remaining)
        
        # Return non-empty sentences only
        return [s for s in result if s.strip()]
    
    def _normalize_sentence_spacing(self, text: str) -> str:
        """Normalize spacing around punctuation.
        
        Args:
            text: Sentence text
            
        Returns:
            Text with normalized spacing
        """
        # Remove space before punctuation
        text = re.sub(r'\s+([.,!?;:])', r'\1', text)
        # Ensure one space after punctuation (but not at end)
        text = re.sub(r'([.,!?;:])\s*', r'\1 ', text)
        # Remove trailing space
        text = text.rstrip()
        # Handle quotes: remove extra spaces
        text = re.sub(r'\s+"\s+', r' "', text)
        text = re.sub(r'"\s+', r'" ', text)
        # Normalize multiple spaces
        text = re.sub(r' +', ' ', text)
        return text.strip()
    
    def _remove_short_sentences(self, sentences: List[str]) -> List[str]:
        """Remove very short sentences (< 10 characters) and repetitive noise.
        
        Args:
            sentences: List of sentences
            
        Returns:
            Filtered list of sentences
        """
        filtered = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:
                continue
            if not sentence:
                continue
            # Check for repetitive noise (e.g., "..." repeated)
            if re.match(r'^[.\s]{3,}$', sentence):
                continue
            # Check if only punctuation
            if re.match(r'^[^\w\s]+$', sentence):
                continue
            filtered.append(sentence)
        return filtered
    
    def _add_bos_eos_tokens(self, sentences: List[str]) -> List[str]:
        """Add BOS and EOS tokens to each sentence.
        
        Args:
            sentences: List of sentences
            
        Returns:
            List of sentences with BOS/EOS tokens (no spaces around tokens)
        """
        processed = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                processed.append(f"{self.BOS_TOKEN}{sentence}{self.EOS_TOKEN}")
        return processed
    
    def _clean_paragraph_whitespace(self, text: str) -> str:
        """Clean whitespace within paragraph.
        
        Since sentences are now on separate lines, we just need to:
        - Remove empty lines
        - Ensure each line is properly trimmed
        """
        # Split into lines (each sentence is on its own line)
        lines = [line.strip() for line in text.split('\n')]
        
        # Remove empty lines
        lines = [line for line in lines if line]
        
        return '\n'.join(lines)
    
    def _limit_line_length(self, text: str) -> str:
        """Limit line length to max_line_length, preserving word boundaries.
        
        Note: Since each sentence is now on its own line, this handles cases where
        a single sentence (with BOS/EOS tokens) might be too long.
        Sentences should already be split to max 1024 words, so this is a safety check.
        """
        lines = []
        for line in text.split('\n'):
            # Each line is a sentence with BOS/EOS tokens
            # If it's too long, we should have already split it in _split_long_sentence
            # But keep this as a safety check - just keep the line (better than losing data)
            lines.append(line)
        
        return '\n'.join(lines)
    
    def _step_18_apply_dataset_specific_rules(self, paragraphs: List[str], dataset_name: str = "finewiki") -> List[str]:
        """Step 18: Extract text from symbols/brackets; remove refs, tables, URLs, standalone metadata.
        
        Full FineWiki/Gutenberg logic from STEP18_AND_PROGRESSTRACKER_INTEGRATION.md.
        For shakespeare, delegates to legacy _apply_dataset_specific_rules per paragraph.
        """
        if not paragraphs:
            return []
        # Shakespeare uses legacy per-paragraph rules only
        if dataset_name == "shakespeare":
            result = []
            for p in paragraphs:
                out = self._apply_dataset_specific_rules(p, dataset_name)
                if out and out.strip():
                    result.append(out)
            return result

        BOS_TOKEN = self.BOS_TOKEN
        EOS_TOKEN = self.EOS_TOKEN
        processed = []

        for para in paragraphs:
            text = para
            has_bos = text.startswith(BOS_TOKEN)
            has_eos = text.endswith(EOS_TOKEN)
            if has_bos:
                text = text[len(BOS_TOKEN):]
            if has_eos:
                text = text[:-len(EOS_TOKEN)]

            # Remove empty separator lines
            text = self.article_sep_pattern.sub('', text)
            text = self.long_sep_pattern.sub('', text)

            # EXTRACT ===text=== -> text
            def extract_separator_content(match):
                content = match.group(0)
                content = re.sub(r'^={3,}', '', content)
                content = re.sub(r'={3,}$', '', content)
                return content.strip() if content.strip() else ''
            text = self.markdown_separator_with_content.sub(extract_separator_content, text)

            # EXTRACT ###text#### -> text
            def extract_header_content(match):
                content = match.group(0)
                content = re.sub(r'^#{1,6}', '', content)
                content = re.sub(r'#{1,6}$', '', content)
                return content.strip() if content.strip() else ''
            text = self.markdown_header_with_content.sub(extract_header_content, text)
            text = self.markdown_header_simple.sub(lambda m: m.group(0).lstrip('#').strip(), text)
            text = self.markdown_header_pattern.sub('', text)

            # Hash and dash: keep text, remove symbols
            text = re.sub(r'#{1,6}(?:\s+|$)', ' ', text, flags=re.MULTILINE)
            text = re.sub(r'\s+#{1,6}\s+', ' ', text)
            text = re.sub(r'#{1,6}', '', text)
            def extract_dash_wrapped_text(match):
                content = match.group(0)
                content = re.sub(r'^-+', '', content)
                content = re.sub(r'-+$', '', content)
                return content.strip() if content.strip() else ''
            text = re.sub(r'-{2,}[^-]+-{2,}', extract_dash_wrapped_text, text)
            text = re.sub(r'-\s*([^-]+?)\s*-', r'\1', text)
            text = re.sub(r'\s+-{3,}\s+', ' ', text)
            text = re.sub(r'^-{3,}\s+', ' ', text, flags=re.MULTILINE)
            text = re.sub(r'\s+-{3,}$', ' ', text, flags=re.MULTILINE)

            # Remove references and boxes/tables
            text = self.reference_pattern.sub('', text)
            text = self.reference_pattern_alt.sub('', text)
            text = self.reference_pattern_sup.sub('', text)
            text = self.reference_pattern_footnote.sub('', text)
            text = self.reference_pattern_ref.sub('', text)
            text = self.box_drawing_pattern.sub('', text)
            text = self.ascii_box_pattern.sub('', text)

            # Remove standalone metadata, URLs, tables
            for p in self.date_metadata_patterns:
                text = p.sub('', text)
            for p in self.year_metadata_patterns:
                text = p.sub('', text)
            for p in self.url_patterns:
                text = p.sub('', text)
            for p in self.author_metadata_patterns:
                text = p.sub('', text)
            for p in self.table_patterns:
                text = p.sub('', text)
            text = text.replace('|', ' ')
            for p in self.metadata_patterns:
                text = p.sub('', text)

            # List markers and separator lines
            text = re.sub(r'^[-*+]\s+', '', text, flags=re.MULTILINE)
            text = self.table_row_sep_pattern.sub('', text)
            text = self.dash_separator_line.sub('', text)
            text = self.equals_separator_line.sub('', text)
            text = self.mixed_separator_line.sub('', text)
            text = re.sub(r'^[_\-\+\=\|\.\s]{5,}$', '', text, flags=re.MULTILINE)
            text = re.sub(r'={3,}', '', text)
            text = re.sub(r'\s+={2,}\s+', ' ', text)
            text = re.sub(r'^={2,}\s+', '', text, flags=re.MULTILINE)
            text = re.sub(r'\s+={2,}$', '', text, flags=re.MULTILINE)

            # EXTRACT brackets -> inner text
            text = self.parenthetical_quoted.sub(lambda m: m.group(1).strip() or '', text)
            text = self.parenthetical_simple.sub(lambda m: m.group(1).strip() or '', text)
            text = self.square_brackets_content.sub(lambda m: m.group(1).strip() or '', text)
            text = self.curly_brackets_content.sub(lambda m: m.group(1).strip() or '', text)
            text = self.standalone_at_symbol.sub(' ', text)
            text = self.angle_brackets.sub(lambda m: (m.group(0).strip('<>').strip() or ''), text)
            text = self.degree_symbols.sub('', text)

            # Light line-level cleanup: drop obvious non-paragraph lines
            lines = text.split('\n')
            cleaned_lines = []
            for line in lines:
                s = line.strip()
                if not s:
                    continue
                if re.match(r'^[\d\s\-/.,:;]+$', s) and len(s) < 50:
                    continue
                if re.match(r'^(19|20)\d{2}\s*$', s):
                    continue
                if len(s) < 10 and re.match(r'^[A-Z\s:]+$', s):
                    continue
                cleaned_lines.append(line)
            text = '\n'.join(cleaned_lines)

            text = re.sub(r' +', ' ', text)
            text = re.sub(r'\n\s*\n', '\n', text)
            text = '\n'.join(l.strip() for l in text.split('\n') if l.strip()).strip()

            if has_bos:
                text = BOS_TOKEN + text
            if has_eos:
                text = text + EOS_TOKEN
            if text.strip() and text.strip() != BOS_TOKEN + EOS_TOKEN:
                processed.append(text)

        return processed

    def _apply_dataset_specific_rules(self, text: str, dataset_name: str) -> str:
        """Apply dataset-specific preprocessing rules (legacy; used for shakespeare and by Step 18).
        
        Args:
            text: Paragraph text (with BOS/EOS tokens)
            dataset_name: Name of the dataset
            
        Returns:
            Text with dataset-specific rules applied
        """
        # Remove BOS/EOS temporarily for processing
        has_bos_eos = text.startswith(self.BOS_TOKEN) and text.endswith(self.EOS_TOKEN)
        if has_bos_eos:
            text = text[len(self.BOS_TOKEN):-len(self.EOS_TOKEN)]
        
        # Shakespeare-specific rules
        if dataset_name == "shakespeare":
            text = re.sub(r'\[[^\]]{0,30}\]', '', text)
            text = re.sub(r'\b\d+\b', '', text)
            text = re.sub(r' +', ' ', text).strip()
        
        # Restore BOS/EOS if it was there
        if has_bos_eos and text:
            text = f"{self.BOS_TOKEN}{text}{self.EOS_TOKEN}"
        
        return text
    
    def _ensure_word_boundaries(self, paragraph: str) -> str:
        """Ensure paragraph starts and ends at word boundaries (not in middle of words/names).
        
        This prevents paragraphs from starting or ending with incomplete words or names.
        Only trims if there's actually a partial word at the start/end.
        
        Args:
            paragraph: Paragraph text that may have partial words at start/end
            
        Returns:
            Paragraph trimmed to start and end at word boundaries (only if needed)
        """
        if not paragraph or not paragraph.strip():
            return paragraph
        
        # Remove BOS/EOS tokens temporarily to work with text
        has_bos = paragraph.startswith(self.BOS_TOKEN)
        has_eos = paragraph.endswith(self.EOS_TOKEN)
        
        text = paragraph
        if has_bos:
            text = text[len(self.BOS_TOKEN):]
        if has_eos:
            text = text[:-len(self.EOS_TOKEN)]
        
        text = text.strip()
        
        if not text:
            return paragraph
        
        original_text = text
        
        # Ensure starts at word boundary
        # Only trim if text starts with a partial word (word character not at boundary)
        # Check if first character is part of a word that's cut off
        # Pattern: text starts with word character that's not preceded by space/punctuation
        # Actually, if text starts with a word character, it's fine - it's at a boundary
        # Only trim if there's a space+word pattern and text before it is incomplete
        
        # Find first complete word boundary (space before word, or start of text)
        # If text starts with word character, it's already at a boundary - don't trim
        # Only trim if there's clearly a partial word at the start
        
        # Check for partial word at start: non-word char followed by word char (incomplete word)
        # Actually, if text starts with word char, it's complete - don't touch it
        # Only trim trailing non-word chars that might be from a cut word
        
        # Ensure ends at word boundary
        # Only trim if there's a partial word at the end
        # If text ends with word character, check if it's complete (followed by space/punctuation or at end)
        # If text ends with non-word character that's not punctuation, might be partial word
        
        # Find last complete word
        # Match: word characters, optionally followed by punctuation or space
        # If text ends with word chars, it's complete
        # If text ends with punctuation after word chars, it's complete
        # Only trim if there's trailing non-word, non-punctuation chars (likely partial word)
        
        # Simple approach: only trim if there's clearly a partial word
        # Partial word indicators:
        # - Starts with non-word char (except punctuation) followed by word
        # - Ends with word char followed by non-word, non-punctuation, non-space char
        
        # Actually, the simplest: just ensure we don't cut in the middle of a word
        # If text already starts/ends at word boundaries, return as is
        # Only trim trailing whitespace and ensure proper ending
        
        # Title abbreviations that should stay with following names
        title_patterns = [r'Mr\.', r'Mrs\.', r'Ms\.', r'Dr\.', r'Prof\.', r'Rev\.', r'Sr\.', r'Jr\.']
        title_regex = re.compile(r'\b(' + '|'.join(title_patterns) + r')\s*$', re.IGNORECASE)
        
        # Trim trailing whitespace
        text = text.rstrip()
        
        # If text is empty after trimming, return original
        if not text:
            return paragraph
        
        # Check if text ends with title abbreviation - don't trim it (it's complete)
        ends_with_title = bool(title_regex.search(text))
        
        # Check if ends with complete word (word char at end, or word + punctuation)
        # If ends with word char or punctuation, it's fine
        # Only trim if ends with non-word, non-punctuation char (likely partial)
        # BUT: if ends with title abbreviation, keep it (don't trim)
        if ends_with_title:
            # Title abbreviation is complete - keep as is
            pass
        elif text and not (text[-1].isalnum() or text[-1] in '.!?,;:)'):
            # Ends with something that might be partial - find last complete word
            # Find last word that ends properly
            last_word_match = re.search(r'\w+[.!?,;:)]?\s*$', text)
            if last_word_match:
                text = text[:last_word_match.end()].rstrip()
        
        # If we trimmed too much and text is empty, return original
        if not text:
            return paragraph
        
        # Restore BOS/EOS tokens
        if has_bos:
            text = f"{self.BOS_TOKEN}{text}"
        if has_eos:
            text = f"{text}{self.EOS_TOKEN}"
        
        return text
    
    def _step_20_generate_newlines(self, paragraph: str) -> str:
        """Step 20: Generate newlines - Group sentences every 4 and insert \\n 
        
        Takes input from Step 19: [BOS]...sentences...[EOS]
        Detects all sentences in each paragraph
        Groups every 4 sentences
        Inserts \\n  (backslash-n + space) between groups
        Returns: [BOS]sent1-4.\\n sent5-8.\\n ...[EOS]
        
        Args:
            paragraph: Paragraph text with [BOS]...[EOS] format from Step 19
            
        Returns:
            Formatted paragraph with \\n  separators every 4 sentences
        """
        if not paragraph or not paragraph.strip():
            return paragraph
        
        # Extract BOS/EOS tokens
        has_bos = paragraph.startswith(self.BOS_TOKEN)
        has_eos = paragraph.endswith(self.EOS_TOKEN)
        
        # Extract text content (remove BOS/EOS)
        text = paragraph
        if has_bos:
            text = text[len(self.BOS_TOKEN):]
        if has_eos:
            text = text[:-len(self.EOS_TOKEN)]
        text = text.strip()
        
        if not text:
            return paragraph
        
        # Split into sentences using sentence boundary detection
        # Use the same sentence boundary regex as UnifiedPreprocessor
        sentence_boundary = re.compile(r'(?<=[.!?])\s+')
        sentences = sentence_boundary.split(text)
        
        # Filter out empty sentences and clean up
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                cleaned_sentences.append(sentence)
        
        # If less than 4 sentences, return as is (no grouping needed)
        if len(cleaned_sentences) <= 4:
            result = text
        else:
            # Group every 4 sentences
            grouped_sentences = []
            for i in range(0, len(cleaned_sentences), 4):
                group = cleaned_sentences[i:i+4]
                grouped_sentences.append(' '.join(group))
            
            # Join groups with \\n  (double backslash-n + space)
            result = '\\\\n '.join(grouped_sentences)
        
        # Add back BOS/EOS tokens
        if has_bos:
            result = self.BOS_TOKEN + result
        if has_eos:
            result = result + self.EOS_TOKEN
        
        return result
    
    @classmethod
    def is_available(cls) -> bool:
        """Check if the preprocessor is available."""
        return True


def get_preprocessor(dataset_name: str, preprocessor_type: str = "auto"):
    """Return the appropriate preprocessor instance for finewiki / gutenberg-books integration.
    
    Args:
        dataset_name: Name of the dataset (e.g. "finewiki", "gutenberg-books")
        preprocessor_type: "auto" (choose by dataset_name), "gutenberg", or "finewiki"
        
    Returns:
        ParagraphPreprocessor instance (same pipeline for both; dataset-specific behavior via dataset_name)
    """
    if preprocessor_type == "gutenberg":
        return ParagraphPreprocessor()
    if preprocessor_type == "finewiki":
        return ParagraphPreprocessor()
    # auto: choose by dataset name
    if "gutenberg" in dataset_name.lower():
        return ParagraphPreprocessor()
    return ParagraphPreprocessor()


if __name__ == "__main__":
    print('Available Preprocessors: ')
    print(Preprocessor.available())
