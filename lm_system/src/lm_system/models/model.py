"""Various model classes for language modeling.

Each model should inherit from `Model` and declare a `model_name`.

The module provides the main Model class:
- Model - Abstract base class for all language models

Usage examples:
    Getting a model by name (requires instantiation with appropriate parameters):
    >>> from lm_system.models import Model
    >>> model_class = Model.get_class(<model_name>)
    >>> model = model_class(**params)
    >>> logits = model(<input_ids>)

    Loading a pre-trained model:
    >>> from lm_system.models import Model
    >>> model = Model.from_pretrained("ngram-2-scientific")
    >>> logits = model(<input_ids>)
"""

import yaml
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch
import lm_system.settings as cfg
from lm_system.settings import MODEL_PATH
from lm_system.dataset import Dataset, get_document_split
from lm_system.tokenizer import Tokenizer
from lm_system.settings import get_logger

# Use centralized logging
logger = get_logger(__name__)

# Small value to avoid log(0) - same as used in ngram.py
EPSILON = 1e-10


class Model(ABC):
    """Abstract base class for all language models.
    
    This is the abstract base class that all language models should inherit from.
    To add a new model, create a new class that inherits from `Model`,
    set the `model_name` property, and implement the required methods.
    """
    
    # Class Methods
    @classmethod
    def get(cls, model_name: str):
        """Get a new instance of the Model subclass with the matching model_name.
        
        :param model_name: The name identifier of the model to get
        :type model_name: str
        :return: An instance of the requested model class
        :rtype: Model
        :raises ValueError: If no model with the given name is found
        """
        for model_cls in cls.__subclasses__():
            if model_name == model_cls.model_name:
                return model_cls()
        raise ValueError(f"No registered model with the name {model_name}")
    
    @classmethod
    def get_class(cls, model_name: str):
        """Get the Model subclass with the matching model_name.
        
        :param model_name: The name identifier of the model class to get
        :type model_name: str
        :return: The requested model class (not an instance)
        :rtype: type
        :raises ValueError: If no model with the given name is found
        """
        for model_cls in cls.__subclasses__():
            if model_name == model_cls.model_name:
                return model_cls
        raise ValueError(f"No registered model with the name {model_name}")

    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """ Return all registered `Model` subclasses.
        :return: List of Tokenizer subclasses as dict {name, description}
        """
        return [{"name": model.model_name, "description": model.__doc__} for model in cls.__subclasses__()]

    @classmethod
    def configurations(cls) -> List[Dict[str, Any]]:
        """Return configurations of available models.
        
        Look in the config directory for available model configurations,
        similar to the tokenizer approach.
        
        The trained_model_name follows the format:
        modelname-modelsize-dataset-tokenizer-smoothingmethod-vocabsize
        
        For example: ngram-3-scientific-whitespace-laplace-20000
        
        :return: List of configurations for available models
        :rtype: List[Dict[str, Any]]
        """
        config_dir = Path(cfg.MODEL_PATH) / "config"
        if not config_dir.exists():
            logger.warning(f"Model configuration directory {Path(cfg.MODEL_PATH) / "config"} not found.")
            return []
        
        configurations = [
            yaml.load(open(settings_file), yaml.Loader)
            for settings_file in (MODEL_PATH / "config").glob("*.yaml")
        ]

        # normalize the "name" parameter across all `configurations()` methods
        for _config in configurations:
            _config["name"] = _config["model_type"]
        
        logger.debug(f"Found {len(configurations)} available model configurations")
        return configurations

    @classmethod
    def from_pretrained(cls, model_name: str):
        """Load a pre-trained model from a configuration name.
        
        :param model_name: Name of the trained model configuration to load
        :type model_name: str
        :return: A model instance of the appropriate type, loaded with pre-trained weights
        :rtype: Model
        :raises FileNotFoundError: If the config file is not found
        :raises ValueError: If the model type is unknown or necessary parameters are missing
        """
        # Load config file by name
        config_path = Path(cfg.MODEL_PATH) / "config" / f"{model_name}.yaml"
        if not config_path.exists():
            # Get available models for helpful error message
            available_models = cls.available()
            available_names = [config["trained_model_name"] for config in available_models]
            
            error_msg = f"Model '{model_name}' not found.\n"
            if available_names:
                error_msg += "\nAvailable models:\n"
                for name in available_names:
                    error_msg += f"- {name}\n"
            else:
                error_msg += "\nNo models available."
            
            raise FileNotFoundError(error_msg)
        
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)

        model_type = config.get("model_type")
        logger.info(f"Loading pre-trained model of type '{model_type}' with name '{model_name}'")

        try:
            model_class = cls.get_class(model_type)
        except ValueError:
            raise ValueError(f"Unknown model type '{model_type}' in config.")
        
        model = model_class.from_config(config)
        
        if hasattr(model, '_load_tokenizer'):
            model._load_tokenizer()
        
        return model

    @classmethod
    @abstractmethod
    def from_config(cls, config: dict):
        """Instantiate the model from a config dictionary.
        
        :param config: Configuration dictionary containing model parameters
        :type config: dict
        :return: Model instance created from the configuration
        :rtype: Model
        """
        pass

    def evaluate(self, dataset_name: str, tokenizer: Tokenizer, 
               split: str = 'test', train_ratio: float = 0.8, 
               val_ratio: float = 0.1, seed: int = 42) -> Dict[str, float]:
        """Evaluate the model on a dataset split and compute performance metrics.
        Calls the model-specific get_token_probabilities_for_document for each document.
        
        Args:
            dataset_name: Name of the dataset to evaluate on
            tokenizer: Tokenizer for text processing
            split: Dataset split to evaluate on ('train', 'val', or 'test')
            train_ratio: Proportion of data for training set
            val_ratio: Proportion of data for validation set
            seed: Random seed for reproducibility
        
        Returns:
            Dictionary of metrics including perplexity
        """
        dataset = Dataset.get(dataset_name)
        total_log_likelihood = 0.0
        total_tokens = 0
        doc_count = 0
        split_doc_count = 0
        
        logger.info(f"Evaluating {self.model_name} model on dataset '{dataset_name}' (split: {split})...")
        
        for doc_id, document in enumerate(dataset):
            # Check if document belongs to requested split
            doc_split = get_document_split(doc_id, train_ratio, val_ratio, seed)
            
            if doc_split == split:
                split_doc_count += 1
                encoding = tokenizer(document)
                ids = encoding['input_ids'].tolist()
                tokens = ids[0] if isinstance(ids[0], list) else ids
                if len(tokens) < 2:
                    continue
                # Get a list of probabilities for each token position in the document
                probs = self.get_token_probabilities_for_document(tokens)
                for prob in probs:
                    if prob > 0:
                        total_log_likelihood += np.log(prob + EPSILON)
                        total_tokens += 1
            
            doc_count += 1
            if doc_count % 1000 == 0:
                logger.info(f"Processed {doc_count} documents, found {split_doc_count} for '{split}' split")
        
        if total_tokens == 0:
            logger.warning(f"No valid tokens found for evaluation in '{split}' split")
            return {"perplexity": float('inf'), "avg_log_likelihood": 0.0, "total_tokens": 0}
            
        avg_log_likelihood = total_log_likelihood / total_tokens
        perplexity = np.exp(-avg_log_likelihood)
        metrics = {
            'perplexity': perplexity,
            'avg_log_likelihood': avg_log_likelihood,
            'total_tokens': total_tokens,
            'documents': split_doc_count
        }
        logger.info(f"Evaluation on {dataset_name} ({split} split): Perplexity = {perplexity:.2f}, Documents = {split_doc_count}")
        return metrics

    @abstractmethod
    def get_token_probabilities_for_document(self, tokens: list) -> list:
        """Return a list of probabilities for each token position in the document.
        Each model implements this efficiently for its architecture.
        """
        pass

    # Abstract Methods
    @abstractmethod
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        
        :param input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
        :type input_ids: torch.Tensor
        :return: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        :rtype: torch.Tensor
        """
        pass

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Delegate to forward method following PyTorch conventions.
        
        :param input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
        :type input_ids: torch.Tensor
        :return: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        :rtype: torch.Tensor
        """
        return self.forward(input_ids)

    @classmethod
    @abstractmethod
    def train(cls, dataset: str, tokenizer: Tokenizer):
        """Train the model on the provided dataset.

        :param dataset: The identifier of the dataset
        :type dataset: str
        :param tokenizer: An instance of the Tokenizer class to use for tokenization
        :type tokenizer: Tokenizer
        :return: Trained model instance
        :rtype: Model
        """
        pass
    
    @abstractmethod
    def save(self, path: Optional[str] = None):
        """Save the model to the specified path or default location.
        
        :param path: Path where to save the model, defaults to cfg.MODEL_PATH/{model_name}
        :type path: str, optional
        """
        pass
    
    @abstractmethod
    def load(self, path: Optional[str] = None):
        """Load the model from the specified path or default location.
        
        :param path: Path from where to load the model, defaults to cfg.MODEL_PATH/{model_name}
        :type path: str, optional
        """
        pass
