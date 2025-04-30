"""Various model classes for language modeling.
Each model should inherit from `Model` and declare a `model_name`

The module provides two main classes:
1. Model - Abstract base class for all language models
2. AutoModel - Factory class for loading models from configuration files

Usage examples:
# Getting a model by name (requires instantiation with appropriate parameters)
>>> from lm_system.models import Model
>>> model_class = Model.get_class(<model_name>)
>>> model = model_class(**params)
>>> logits = model(<input_ids>)

# Loading a pre-trained model
>>> from lm_system.models import AutoModel
>>> model = AutoModel.from_pretrained(<model_path>)
>>> logits = model(<input_ids>)
"""

import os
import json
import pickle
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import lm_system.settings as cfg
from lm_system.dataset import Dataset
from lm_system.tokenizer import Tokenizer


class Model(ABC):
    """Model Base class
    To add a new model, create a new class that inherits from `Model`,
    set the `model_name` property, and implement the required methods.
    """
    
    @classmethod
    def get(cls, model_name: str):
        """Getter. Return a new instance of the `Model` subclass
        with the matching `model_name`
        """
        for model_cls in cls.__subclasses__():
            if model_name == model_cls.model_name:
                return model_cls()
        raise ValueError(f"No registered model with the name {model_name}")
    
    @classmethod
    def get_class(cls, model_name: str):
        """Getter. Return the `Model` subclass with the matching `model_name`
        """
        for model_cls in cls.__subclasses__():
            if model_name == model_cls.model_name:
                return model_cls
        raise ValueError(f"No registered model with the name {model_name}")
    
    @classmethod
    def available(cls):
        """Return a list of all available model names
        # TODO remove
        """
        return [model.model_name 
                for model in cls.__subclasses__()
                if model.is_available()]
    
    @abstractmethod
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        
        Args:
            input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
            
        Returns:
            logits: Tensor of shape (batch_size, sequence_length, vocab_size) containing token logits
        """
        pass

    def _sampling(self, input_text, sampling_config):
        # TODO load sampling stuff from lm_system.decoding
        if sampling_config['sampling'] == 'greedy':
            next_token_id = lm_system.decoding.greedy_sampler(input_text)
        return next_token_id
    
    @abstractmethod
    def train(self, dataset: str, tokenizer: Tokenizer):
        """Train the model on the provided dataset.

        Args:
            dataset: The identifier of the dataset
            tokenizer: An instance of the Tokenizer class to use for tokenization.
        """
        pass
    
    @abstractmethod
    def save(self, path: Optional[str] = None):
        """Save the model to the specified path or default location.
        
        Args:
            path: Path where to save the model, defaults to cfg.MODEL_PATH/{model_name}
        """
        pass
    
    @abstractmethod
    def load(self, path: Optional[str] = None):
        """Load the model from the specified path or default location.
        
        Args:
            path: Path from where to load the model, defaults to cfg.MODEL_PATH/{model_name}
        """
        pass
    
    @classmethod
    def available(cls) -> bool:
        """Return configurations of available models
        
        # TODO configuration
        # look in settings which configurations for models are available
        return configuration, as with tokenizer
        # Note: implementation differs probably between child classes
        Returns:
            bool: True if the model is available, False otherwise
        """
        model_path = os.path.join(cfg.MODEL_PATH, cls.model_name)
        model_file = os.path.join(model_path, f'{cls.model_name}_model.pkl')
        return os.path.exists(model_file)


class AutoModel:
    """Factory class for creating and loading model instances based on configuration.
    
    This class is responsible for loading pre-trained models based on a configuration file.
    It provides a unified interface for loading models regardless of their specific type,
    making it easier to switch between different model architectures.
    
    The configuration file (config.json) should contain:
    - model_type: The type of model (e.g., "ngram")
    - Additional model-specific parameters needed for initialization
    
    Example config.json for an ngram model:
    {
        "model_type": "ngram",
        "n": 2,
        "tokenizer_type": "whitespace",
        "smoothing_method": "laplace"
    }
    """

    @classmethod
    def from_pretrained(cls, model_path: str):
        """Load a pre-trained model based on its configuration file.
        
        Args:
            model_path: Path to the directory containing the model files and config.json
            
        Returns:
            A model instance of the appropriate type, loaded with pre-trained weights
            
        Raises:
            FileNotFoundError: If config.json is not found
            ValueError: If the model type specified in config.json is unknown
        """
        config_path = os.path.join(model_path, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"No config.json found at {config_path}")

        with open(config_path, "r") as f:
            config = json.load(f)

        model_type = config.get("model_type")

        if model_type == "ngram":
            # Import here to avoid circular import
            from lm_system.models.ngram import NgramModel
            
            model = NgramModel(
                n=config["n"],
                tokenizer_type=config["tokenizer_type"],
                smoothing_method=config["smoothing_method"]
            )
            model.load_model(model_path)
            return model
        else:
            raise ValueError(f"Unknown model type '{model_type}' in config.json.")