"""Preprocessed Dataset Storage System (Issue #10 - Enhanced)

This module provides storage for preprocessed datasets (text, not tokenized).
Each dataset is preprocessed once and stored in a central location for reuse.

Enhanced features:
- Paragraph-based preprocessing
- Chunked processing for large files
- Centralized storage in datasets/preprocessed/
"""
from pathlib import Path
from typing import Optional
import lm_system.settings as cfg

logger = cfg.MODULE_LOG


def get_raw_path(dataset_name: str) -> Path:
    """Get the file path for a raw dataset.
    
    Structure: datasets/{dataset_name}/raw/{dataset_name}.txt
    
    Args:
        dataset_name: Name of the dataset (e.g., "shakespeare", "loremipsum")
        
    Returns:
        Path to the raw dataset file
    """
    return cfg.DATA_PATH / dataset_name / "raw" / f"{dataset_name}.txt"


def get_preprocessed_path(dataset_name: str) -> Path:
    """Get the file path for a preprocessed dataset.
    
    Structure: datasets/{dataset_name}/preprocessed/{dataset_name}.txt
    
    Args:
        dataset_name: Name of the dataset (e.g., "shakespeare", "loremipsum")
        
    Returns:
        Path to the preprocessed dataset file
    """
    return cfg.DATA_PATH / dataset_name / "preprocessed" / f"{dataset_name}.txt"


def is_preprocessed(dataset_name: str) -> bool:
    """Check if a preprocessed version of the dataset exists.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        True if preprocessed file exists, False otherwise
    """
    file_path = get_preprocessed_path(dataset_name)
    return file_path.exists() and file_path.is_file()


def load_preprocessed_dataset(dataset_name: str) -> str:
    """Load preprocessed dataset text from storage.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Preprocessed text as a string
        
    Raises:
        FileNotFoundError: If preprocessed file doesn't exist
    """
    file_path = get_preprocessed_path(dataset_name)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Preprocessed dataset not found: {file_path}")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read()
        logger.debug(f"Loaded preprocessed dataset: {dataset_name} ({len(text):,} characters)")
        return text
    except Exception as e:
        logger.error(f"Failed to load preprocessed dataset {dataset_name}: {e}")
        raise


def save_preprocessed_dataset(dataset_name: str, text: str, chunk_size_mb: int = 10) -> None:
    """Save preprocessed dataset text to storage with chunked processing for large files.
    
    Args:
        dataset_name: Name of the dataset
        text: Preprocessed text to save
        chunk_size_mb: Chunk size in MB for large files (default: 10MB)
    """
    file_path = get_preprocessed_path(dataset_name)
    
    try:
        # Ensure directory exists
        file_path.parent.mkdir(exist_ok=True, parents=True)
        
        # For large files, process in chunks to avoid memory issues
        chunk_size_bytes = chunk_size_mb * 1024 * 1024
        
        if len(text.encode('utf-8')) > chunk_size_bytes:
            # Large file: save paragraph by paragraph (single newline, no empty lines)
            paragraphs = [line.strip() for line in text.split("\n") if line.strip() and line.strip().startswith("[BOS]")]
            with open(file_path, 'w', encoding='utf-8') as f:
                for i, paragraph in enumerate(paragraphs):
                    f.write(paragraph)
                    if i < len(paragraphs) - 1:  # Don't add \n after last paragraph
                        f.write("\n")
                    # Log progress for very large files
                    if (i + 1) % 1000 == 0:
                        logger.debug(f"Saving {dataset_name}: {i + 1}/{len(paragraphs)} paragraphs")
            logger.info(f"Saved preprocessed dataset (chunked): {dataset_name} ({len(paragraphs)} paragraphs, {len(text):,} characters) to {file_path}")
        else:
            # Small file: save directly
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(text)
            logger.info(f"Saved preprocessed dataset: {dataset_name} ({len(text):,} characters) to {file_path}")
    except Exception as e:
        logger.error(f"Failed to save preprocessed dataset {dataset_name}: {e}")
        raise


def get_preprocessed_info(dataset_name: Optional[str] = None) -> dict:
    """Get information about preprocessed datasets.
    
    Args:
        dataset_name: Optional dataset name to get info for specific dataset.
                     If None, returns info for all datasets.
        
    Returns:
        Dictionary with dataset information (size, path, etc.)
    """
    if dataset_name:
        file_path = get_preprocessed_path(dataset_name)
        if file_path.exists():
            size = file_path.stat().st_size
            return {
                'dataset_name': dataset_name,
                'path': str(file_path),
                'size_bytes': size,
                'exists': True
            }
        else:
            return {
                'dataset_name': dataset_name,
                'exists': False
            }
    else:
        # Get info for all preprocessed datasets
        info = {}
        # Check each dataset folder for preprocessed files
        if cfg.DATA_PATH.exists():
            for dataset_folder in cfg.DATA_PATH.iterdir():
                if dataset_folder.is_dir():
                    preprocessed_folder = dataset_folder / "preprocessed"
                    if preprocessed_folder.exists():
                        for file_path in preprocessed_folder.glob("*.txt"):
                            dataset_name = file_path.stem
                            size = file_path.stat().st_size
                            info[dataset_name] = {
                                'path': str(file_path),
                                'size_bytes': size,
                                'exists': True
                            }
        return info


# Re-export tracking functions for convenience
try:
    from lm_system.processing.preprocessing_tracking import (
        check_preprocessing_status,
        get_checkpoint_path,
        get_progress_path,
        get_statistics_path
    )
    from lm_system.processing.preprocessing_validation import (
        verify_preprocessed_file,
        validate_bos_eos_markers
    )
    TRACKING_AVAILABLE = True
except ImportError:
    TRACKING_AVAILABLE = False
    # Provide stub functions if tracking not available
    def check_preprocessing_status(dataset_name: str) -> dict:
        """Stub function when tracking not available."""
        return {"status": "tracking_not_available"}
    
    def verify_preprocessed_file(file_path, sample_size: int = 100) -> dict:
        """Stub function when validation not available."""
        return {"quality": "validation_not_available"}

