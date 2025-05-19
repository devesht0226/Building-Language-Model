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

import json
import pickle
import yaml
import logging
from abc import ABC, abstractmethod
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import torch
import lm_system.settings as cfg
from lm_system.dataset import Dataset
from lm_system.tokenizer import Tokenizer

# Set up module-level logger
logger = logging.getLogger(__name__)


class Model(ABC):
    """Model Base class
    
    This is the abstract base class that all language models should inherit from.
    To add a new model, create a new class that inherits from `Model`,
    set the `model_name` property, and implement the required methods.
    """
    
    @classmethod
    def get(cls, model_name: str):
        """Getter. Return a new instance of the `Model` subclass
        with the matching `model_name`
        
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
        """Getter. Return the `Model` subclass with the matching `model_name`
        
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
    
    @abstractmethod
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        
        :param input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
        :type input_ids: torch.Tensor
        :return: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        :rtype: torch.Tensor
        """
        pass

    def _sampling(self, input_text, sampling_config):
        """Internal sampling method for text generation.
        
        :param input_text: The input text to continue generating from
        :type input_text: str
        :param sampling_config: Dictionary with sampling parameters
        :type sampling_config: dict
        :return: The ID of the next token
        :rtype: int
        """
        # TODO load sampling stuff from lm_system.decoding
        if sampling_config['sampling'] == 'greedy':
            next_token_id = lm_system.decoding.greedy_sampler(input_text)
        return next_token_id
    
    @abstractmethod
    def train(self, dataset: str, tokenizer: Tokenizer):
        """Train the model on the provided dataset.

        :param dataset: The identifier of the dataset
        :type dataset: str
        :param tokenizer: An instance of the Tokenizer class to use for tokenization
        :type tokenizer: Tokenizer
        """
        pass
    
    @abstractmethod
    def save(self, path: Optional[str] = None):
    
     if not hasattr(self, 'trained_model_name'):
        self.trained_model_name = f"{self.model_name}-{self.n}-unknown-{self.tokenizer_type}-{self.smoothing_method}-{len(self.vocab)}"
    
    # Prepare data - convert all defaultdicts to regular dicts
    ngram_counts_dict = [dict(counts) if isinstance(counts, defaultdict) else counts 
                        for counts in self.ngram_counts]
    
    # Complete model_data dictionary
    model_data = {
        'n': self.n,
        'tokenizer_type': self.tokenizer_type,
        'smoothing_method': self.smoothing_method,
        'smoothing_params': self.smoothing_params,
        'ngram_counts': ngram_counts_dict,
        'vocab': list(self.vocab),
        'vocab_size': len(self.vocab)
    }
    
    # Call class-level save with prepared data
    self._save(model_data, self.trained_model_name)
        

    
    @abstractmethod
    def load(self, path: Optional[str] = None):
        """Load the model from the specified path or default location.
        
        :param path: Path from where to load the model, defaults to cfg.MODEL_PATH/{model_name}
        :type path: str, optional
        """
        pass
    
    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """Return configurations of available models
        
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
                if "model_type" in config and config["model_type"] in [model.model_name for model in cls.__subclasses__()]:
                    # Add the config filename (without extension) as the trained_model_name
                    config["trained_model_name"] = config_file.stem
                    configurations.append(config)
                    
        logger.debug(f"Found {len(configurations)} available model configurations")
        return configurations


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
        
        :param model_path: Path to the directory containing the model files and config.json
        :type model_path: str
        :return: A model instance of the appropriate type, loaded with pre-trained weights
        :rtype: Model
        :raises FileNotFoundError: If config.json is not found
        :raises ValueError: If the model type specified in config.json is unknown
        """
        path = Path(model_path)
        config_path = path / "config.json"
        
        # Try YAML config first (new format)
        yaml_config_path = path / "config.yaml"
        if yaml_config_path.exists():
            with open(yaml_config_path, "r") as f:
                config = yaml.safe_load(f)
        elif config_path.exists():
            # Fall back to JSON config (old format)
            with open(config_path, "r") as f:
                config = json.load(f)
        else:
            raise FileNotFoundError(f"No config file found at {path}")

        model_type = config.get("model_type")
        logger.info(f"Loading pre-trained model of type '{model_type}' from {model_path}")

        if model_type == "ngram":
            # Import here to avoid circular import
            from lm_system.models.ngram import NgramModel
            
            model = NgramModel(
                n=config["n"],
                tokenizer_type=config["tokenizer_type"],
                smoothing_method=config["smoothing_method"]
            )
            model.load(model_path)
            
            # Ensure tokenizer is loaded
            if hasattr(model, '_load_tokenizer'):
                model._load_tokenizer()
            
            return model
        else:
            raise ValueError(f"Unknown model type '{model_type}' in config.json.")

    @classmethod
    def from_config(cls, trained_model_name: str):
        """Load a model from its configuration name.
        
        :param trained_model_name: The name of a trained model configuration.
                                Should follow the format: modelname-modelsize-dataset-tokenizer-smoothingmethod-vocabsize
                                Example: ngram-3-scientific-whitespace-laplace-20000
        :type trained_model_name: str
        :return: A model instance loaded with the specified configuration
        :rtype: Model
        :raises FileNotFoundError: If the configuration file is not found
        :raises ValueError: If the model type is unknown or necessary parameters are missing
        """
        # Construct the path to the configuration file
        config_path = Path(cfg.MODEL_PATH) / "config" / f"{trained_model_name}.yaml"
        
        if not config_path.exists():
            raise FileNotFoundError(f"No configuration found for {trained_model_name}")
            
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
            
        model_type = config.get("model_type")
        logger.info(f"Loading model of type '{model_type}' from configuration '{trained_model_name}'")
        
        if model_type == "ngram":
            # Import here to avoid circular import
            from lm_system.models.ngram import NgramModel
            
            # Create model with the configuration
            model = NgramModel(
                trained_model_name=trained_model_name
            )
            
            # Ensure tokenizer is loaded
            if hasattr(model, '_load_tokenizer'):
                model._load_tokenizer()
                
            return model
        else:
            raise ValueError(f"Unknown model type '{model_type}' in configuration.")