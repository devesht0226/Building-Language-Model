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

class ModelSettings:
    """Helper for model file paths and directories."""
    base_dir: Path = Path(cfg.MODEL_PATH)
    config_dir: Path = base_dir / "config"
    
    @classmethod
    def ensure_dirs(cls):
        """Ensure all necessary directories exist."""
        cls.base_dir.mkdir(parents=True, exist_ok=True)
        cls.config_dir.mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def model_path(cls, model_name: str, trained_model_name: str) -> Path:
        """Get the path for the model file.
        
        :param model_name: The name of the model (e.g., 'ngram')
        :param trained_model_name: The name of the trained model instance
        :return: Path to the model file
        """
        cls.ensure_dirs()
        # Create path: base_dir/model_name/trained_model_name/ngram_counts.pkl
        model_dir = cls.base_dir / model_name / trained_model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        return model_dir / "ngram_counts.pkl"
        
    @classmethod
    def config_path(cls, trained_model_name: str) -> Path:
        """Get the path for the model configuration file.
        
        :param trained_model_name: The name of the trained model instance
        :return: Path to the configuration file
        """
        cls.ensure_dirs()
        return cls.config_dir / f"{trained_model_name}.yaml"

class Model(ABC):
    """Model Base class
    
    This is the abstract base class that all language models should inherit from.
    To add a new model, create a new class that inherits from `Model`,
    set the `model_name` property, and implement the required methods.
    """
    
    # Class Methods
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

    @classmethod
    def from_pretrained(cls, model_path_or_name: str):
        """Load a pre-trained model from a directory or a configuration name (Hugging Face style).
        
        :param model_path_or_name: Path to the model directory or a trained model configuration name.
        :type model_path_or_name: str
        :return: A model instance of the appropriate type, loaded with pre-trained weights
        :rtype: Model
        :raises FileNotFoundError: If the config file is not found
        :raises ValueError: If the model type is unknown or necessary parameters are missing
        """
        path = Path(model_path_or_name)
        if path.exists() and path.is_dir():
            # Try YAML config first (new format)
            yaml_config_path = path / "config.yaml"
            config_path = path / "config.json"
            if yaml_config_path.exists():
                with open(yaml_config_path, "r") as f:
                    config = yaml.safe_load(f)
            elif config_path.exists():
                with open(config_path, "r") as f:
                    config = json.load(f)
            else:
                raise FileNotFoundError(f"No config file found at {path}")
        else:
            # Treat as configuration name
            config_path = Path(cfg.MODEL_PATH) / "config" / f"{model_path_or_name}.yaml"
            if not config_path.exists():
                raise FileNotFoundError(f"No configuration found for {model_path_or_name}")
            with open(config_path, "r") as f:
                config = yaml.safe_load(f)

        model_type = config.get("model_type")
        logger.info(f"Loading pre-trained model of type '{model_type}' from '{model_path_or_name}'")

        if model_type == "ngram":
            from lm_system.models.ngram import NgramModel
            if path.exists() and path.is_dir():
                model = NgramModel(
                    n=config["n"],
                    tokenizer_type=config["tokenizer_type"],
                    smoothing_method=config["smoothing_method"]
                )
                model.load(model_path_or_name)
            else:
                model = NgramModel(trained_model_name=model_path_or_name)
            if hasattr(model, '_load_tokenizer'):
                model._load_tokenizer()
            return model
        else:
            raise ValueError(f"Unknown model type '{model_type}' in config.")

    # Abstract Methods
    @abstractmethod
    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        
        :param input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
        :type input_ids: torch.Tensor
        :return: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        :rtype: torch.Tensor
        """
        pass

    @abstractmethod
    @classmethod
    def train(cls, dataset: str, tokenizer: Tokenizer):
        """Train the model on the provided dataset.

        :param dataset: The identifier of the dataset
        :type dataset: str
        :param tokenizer: An instance of the Tokenizer class to use for tokenization
        :type tokenizer: Tokenizer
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
