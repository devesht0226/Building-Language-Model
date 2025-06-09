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

import json
import pickle
import yaml
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import lm_system.settings as cfg
from lm_system.dataset import Dataset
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
            return []
            
        configurations = []
        for config_file in config_dir.glob("*.yaml"):
            with open(config_file, "r") as f:
                config = yaml.safe_load(f)
                model_type = config.get("model_type")
                
                # Find the corresponding model class and check if it's available
                for model_class in cls.__subclasses__():
                    if model_class.model_name == model_type and model_class.is_available():
                        # Add the config filename (without extension) as the trained_model_name
                        config["trained_model_name"] = config_file.stem
                        configurations.append(config)
                        break
                    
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

    def evaluate(self, dataset_name: str, tokenizer: Tokenizer) -> Dict[str, float]:
        """Evaluate the model on a dataset and compute performance metrics.
        
        This is a shared implementation that all models can use. Each model only needs 
        to implement _get_token_probability() to define how it calculates probabilities.
        
        Args:
            dataset_name: Name of the dataset to evaluate on
            tokenizer: Tokenizer to use for text processing
            
        Returns:
            Dictionary containing evaluation metrics:
                - perplexity: Model perplexity on the dataset
                - avg_log_likelihood: Average log-likelihood per token
                - total_tokens: Number of tokens processed
        """
        dataset = Dataset.get(dataset_name)
        total_log_likelihood = 0.0
        total_tokens = 0
        
        logger.info(f"Evaluating {self.model_name} model on dataset '{dataset_name}'...")
        
        # Process each document (shared logic for all models)
        for document in dataset:
            encoding = tokenizer(document)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            
            # Skip documents that are too short
            if len(tokens) < 2:
                continue
                
            # Calculate log-likelihood for each token position
            for i in range(1, len(tokens)):
                # Let each model handle probability calculation in its own way
                prob = self._get_token_probability(tokens, i)
                
                if prob > 0:  # Valid probability returned
                    total_log_likelihood += np.log(prob + EPSILON)
                    total_tokens += 1
        
        if total_tokens == 0:
            logger.warning("No valid tokens found for evaluation")
            return {"perplexity": float('inf'), "avg_log_likelihood": 0.0, "total_tokens": 0}
        
        # Calculate metrics (shared logic for all models)
        avg_log_likelihood = total_log_likelihood / total_tokens
        perplexity = np.exp(-avg_log_likelihood)
        
        metrics = {
            'perplexity': perplexity,
            'avg_log_likelihood': avg_log_likelihood,
            'total_tokens': total_tokens
        }
        
        logger.info(f"Evaluation on {dataset_name}: Perplexity = {perplexity:.2f}")
        return metrics

    @abstractmethod
    def _get_token_probability(self, tokens: List[int], position: int) -> float:
        """Calculate the probability of the token at the given position.
        
        Each model implements this method to define how it calculates the probability
        of tokens[position] given the preceding context tokens[0:position].
        
        Args:
            tokens: List of token IDs from a document
            position: Position of the target token (must be >= 1)
            
        Returns:
            Probability of the token at the given position (between 0 and 1)
            Return 0 if the probability cannot be calculated (e.g., insufficient context)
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

    # TODO cli interface here, like done in tokenizers
    # m = Model.get_class('ngram')
    # m.train(**parameters)
