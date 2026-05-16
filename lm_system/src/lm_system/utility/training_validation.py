"""Training Validation Utilities (Issue #15)

This module provides validation and testing utilities for full-sized dataset training.
"""
import time
from typing import Dict, Any, List, Optional
from pathlib import Path
import lm_system.settings as cfg
from lm_system.processing.dataset import Dataset
from lm_system.processing.tokenizer import Tokenizer

logger = cfg.MODULE_LOG


def validate_dataset_accessibility(dataset_name: str) -> Dict[str, Any]:
    """Validate that a dataset can be accessed and basic information.
    
    Args:
        dataset_name: Name of the dataset to validate
        
    Returns:
        Dictionary with validation results
    """
    try:
        dataset = Dataset.get(dataset_name)
        
        # Try to iterate through a few documents
        doc_count = 0
        total_chars = 0
        
        for i, doc in enumerate(dataset):
            doc_count += 1
            total_chars += len(doc)
            
            # Only check first 10 documents for quick validation
            if i >= 9:
                break
        
        is_available = Dataset.get(dataset_name).__class__.is_available()
        
        return {
            'valid': True,
            'dataset_name': dataset_name,
            'is_available': is_available,
            'sample_doc_count': doc_count,
            'sample_total_chars': total_chars,
            'error': None
        }
    except Exception as e:
        return {
            'valid': False,
            'dataset_name': dataset_name,
            'is_available': False,
            'error': str(e)
        }


def validate_tokenizer(tokenizer: Tokenizer) -> Dict[str, Any]:
    """Validate that a tokenizer works correctly.
    
    Args:
        tokenizer: Tokenizer instance to validate
        
    Returns:
        Dictionary with validation results
    """
    try:
        test_text = "Hello world! This is a test."
        encoding = tokenizer(test_text)
        token_ids = encoding['input_ids'].tolist()
        tokens = token_ids[0] if isinstance(token_ids[0], list) else token_ids
        
        # Try decoding
        decoded = tokenizer.decode(tokens)
        
        return {
            'valid': True,
            'vocab_size': len(tokenizer.token_to_id),
            'test_encode_length': len(tokens),
            'decode_success': True,
            'error': None
        }
    except Exception as e:
        return {
            'valid': False,
            'error': str(e)
        }


def validate_training_config(
    dataset_name: str,
    tokenizer: Tokenizer,
    model_type: str,
    batch_size: Optional[int] = None,
    context_size: Optional[int] = None,
    seq_length: Optional[int] = None
) -> Dict[str, Any]:
    """Validate training configuration before starting training.
    
    Args:
        dataset_name: Name of the dataset
        tokenizer: Tokenizer instance
        model_type: Type of model ('ffnn', 'rnn', 'ngram')
        batch_size: Batch size (for neural models)
        context_size: Context size (for FFNN)
        seq_length: Sequence length (for RNN)
        
    Returns:
        Dictionary with validation results
    """
    results = {
        'valid': True,
        'errors': [],
        'warnings': [],
        'dataset_check': {},
        'tokenizer_check': {},
        'config_check': {}
    }
    
    # Validate dataset
    dataset_check = validate_dataset_accessibility(dataset_name)
    results['dataset_check'] = dataset_check
    
    if not dataset_check['valid']:
        results['valid'] = False
        results['errors'].append(f"Dataset validation failed: {dataset_check.get('error', 'Unknown error')}")
    
    # Validate tokenizer
    tokenizer_check = validate_tokenizer(tokenizer)
    results['tokenizer_check'] = tokenizer_check
    
    if not tokenizer_check['valid']:
        results['valid'] = False
        results['errors'].append(f"Tokenizer validation failed: {tokenizer_check.get('error', 'Unknown error')}")
    
    # Validate model-specific config
    if model_type in ['ffnn', 'rnn']:
        if batch_size is None:
            results['valid'] = False
            results['errors'].append("batch_size is required for neural models")
        
        if model_type == 'ffnn' and context_size is None:
            results['valid'] = False
            results['errors'].append("context_size is required for FFNN models")
        
        if model_type == 'rnn' and seq_length is None:
            results['valid'] = False
            results['errors'].append("seq_length is required for RNN models")
        
        if batch_size and batch_size <= 0:
            results['valid'] = False
            results['errors'].append(f"batch_size must be positive, got {batch_size}")
        
        if model_type == 'ffnn' and context_size and context_size <= 0:
            results['valid'] = False
            results['errors'].append(f"context_size must be positive, got {context_size}")
        
        if model_type == 'rnn' and seq_length and seq_length <= 0:
            results['valid'] = False
            results['errors'].append(f"seq_length must be positive, got {seq_length}")
    
    results['config_check'] = {
        'model_type': model_type,
        'batch_size': batch_size,
        'context_size': context_size,
        'seq_length': seq_length
    }
    
    return results


def estimate_training_time(
    dataset_name: str,
    model_type: str,
    batch_size: Optional[int] = None,
    epochs: int = 1
) -> Dict[str, Any]:
    """Estimate training time based on dataset size.
    
    Args:
        dataset_name: Name of the dataset
        model_type: Type of model
        batch_size: Batch size (for neural models)
        epochs: Number of epochs
        
    Returns:
        Dictionary with time estimates
    """
    try:
        dataset = Dataset.get(dataset_name)
        
        # Count documents
        doc_count = 0
        for i, _ in enumerate(dataset):
            doc_count += 1
            if i >= 1000:  # Sample for large datasets
                break
        
        # Rough estimates (very approximate)
        if model_type == 'ngram':
            # N-gram training is relatively fast
            estimated_time_per_epoch = max(60, doc_count * 0.1)  # seconds
        elif model_type in ['ffnn', 'rnn']:
            # Neural models take longer
            estimated_time_per_epoch = max(300, doc_count * batch_size * 0.01)  # seconds
        else:
            estimated_time_per_epoch = 300
        
        total_estimated = estimated_time_per_epoch * epochs
        
        return {
            'estimated_time_per_epoch_seconds': estimated_time_per_epoch,
            'total_estimated_time_seconds': total_estimated,
            'total_estimated_time_minutes': total_estimated / 60,
            'sample_doc_count': doc_count,
            'note': 'Estimates are very approximate and depend on hardware'
        }
    except Exception as e:
        return {
            'error': str(e)
        }


def run_pre_training_validation(
    dataset_name: str,
    tokenizer: Tokenizer,
    model_type: str,
    **kwargs
) -> Dict[str, Any]:
    """Run comprehensive pre-training validation.
    
    Args:
        dataset_name: Name of the dataset
        tokenizer: Tokenizer instance
        model_type: Type of model
        **kwargs: Additional model-specific parameters
        
    Returns:
        Dictionary with full validation results
    """
    logger.info(f"Running pre-training validation for {model_type} model on {dataset_name}...")
    
    validation = validate_training_config(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        model_type=model_type,
        batch_size=kwargs.get('batch_size'),
        context_size=kwargs.get('context_size'),
        seq_length=kwargs.get('seq_length')
    )
    
    # Add time estimates
    time_estimate = estimate_training_time(
        dataset_name=dataset_name,
        model_type=model_type,
        batch_size=kwargs.get('batch_size'),
        epochs=kwargs.get('epochs', 1)
    )
    validation['time_estimate'] = time_estimate
    
    if validation['valid']:
        logger.info("✓ Pre-training validation passed")
    else:
        logger.error("✗ Pre-training validation failed:")
        for error in validation['errors']:
            logger.error(f"  - {error}")
    
    return validation

