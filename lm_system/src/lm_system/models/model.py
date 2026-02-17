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
from lm_system.processing.dataset import Dataset, get_document_split
from lm_system.processing.tokenizer import Tokenizer
import torch.nn.functional as F
from lm_system.utility.timing import ModelTimer
from lm_system.utility.types import EPSILON


# Use centralized logging
logger = cfg.MODULE_LOG


class Model(ABC):
    """Abstract base class for all language models.
    
    This is the abstract base class that all language models should inherit from.
    To add a new model, create a new class that inherits from `Model`,
    set the `model_name` property, and implement the required methods.
    """
    
    def __init__(self, *args, **kwargs):
        # Initialize the timer for performance tracking
        self.timer = ModelTimer()
    
    def __call__(self, input_ids: torch.Tensor, **kwargs) -> torch.Tensor:
        """Delegate to forward method following PyTorch conventions.
        
        :param input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
        :type input_ids: torch.Tensor
        :return: Logits tensor of shape (batch_size, sequence_length, vocab_size)
        :rtype: torch.Tensor
        """
        return self.forward(input_ids, **kwargs)
    
    def configure_timer(self, save_to_file, filename_prefix):
        """Configure the model's timer.
        
        Args:
            save_to_file: Whether to save timing data to JSON files
            filename_prefix: Prefix for JSON output filenames
        """
        self.timer.save_to_file = save_to_file
        self.timer.filename_prefix = filename_prefix
    
    # Class Methods
    @classmethod
    def get(cls, model_type: str):
        """Get a new instance of the Model subclass with the matching model_name.
        
        :param model_name: The name identifier of the model to get
        :type model_name: str
        :return: An instance of the requested model class
        :rtype: Model
        :raises ValueError: If no model with the given name is found
        """
        for model_cls in cls.__subclasses__():
            if model_type == model_cls.model_type:
                return model_cls
        raise ValueError(f"No registered model with the type {model_type}")

    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """ Return all registered `Model` subclasses.
        :return: List of Tokenizer subclasses as dict {name, description}
        """
        return [{"name": model.model_type, "description": model.__doc__} for model in cls.__subclasses__()]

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
        config_dir = cfg.MODEL_CONFIG_PATH
        if not config_dir.exists():
            logger.warning(f"Model configuration directory {Path(cfg.MODEL_PATH) / 'config'} not found.")
            return []
        
        configurations = []
        invalid_configs = []
        
        # Load all YAML files and filter out invalid ones
        for settings_file in (cfg.MODEL_CONFIG_PATH).glob("*.yaml"):
            try:
                config = yaml.load(open(settings_file), yaml.Loader)
                if config is None:
                    continue
                
                # Check if config has required 'trained_model_name' field
                if "trained_model_name" in config:
                    # Normalize the "name" parameter
                    config["name"] = config["trained_model_name"]
                    configurations.append(config)
                else:
                    # Skip invalid configurations (like test files)
                    invalid_configs.append(settings_file.name)
                    logger.debug(f"Skipping invalid configuration file (missing 'trained_model_name'): {settings_file.name}")
            except Exception as e:
                logger.warning(f"Failed to load configuration file {settings_file.name}: {e}")
                continue
        
        if invalid_configs:
            logger.debug(f"Skipped {len(invalid_configs)} invalid configuration file(s): {', '.join(invalid_configs)}")
        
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
        config_file = cfg.MODEL_CONFIG_PATH / f"{model_name}.yaml"

        try:
            config_file = cfg.MODEL_CONFIG_PATH / f"{model_name}.yaml"
            config = yaml.load(open(config_file), yaml.Loader)
        except FileNotFoundError as e:
            logger.error(f"Config file for {model_name} not found: {e}")
            raise ValueError(f"No registered model with the name {model_name}")
        model_class = Model.get(config.get("model_type"))        
        return model_class(**config)

    # @abstractmethod
    # def get_token_probabilities_for_document(self, tokens: list) -> list:
    #     """Return a list of probabilities for each token position in the document.
    #     Each model implements this efficiently for its architecture.
    #     """
    #     pass

    @abstractmethod
    def score_sentence(self, input_ids: torch.Tensor) -> float:
        """ Estimate the likelihood for the given input sequence """
        pass

    # Abstract Methods
    @abstractmethod
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass of the model.
        
        :param input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
        :type input_ids: torch.Tensor
        :return: Logits tensor of shape (batch_size, vocab_size)
        :rtype: torch.Tensor
        """
        pass

    @classmethod
    @abstractmethod
    def train(cls, dataset: str, tokenizer: Tokenizer, **kwargs):
        """Train the model on the provided dataset.

        :param dataset: The identifier of the dataset
        :type dataset: str
        :param tokenizer: An instance of the Tokenizer class to use for tokenization
        :type tokenizer: Tokenizer
        :return: Trained model instance
        :rtype: Model
        """
        pass

    def validate(self, val_loader, model_type):
        """Centralized validation method for all models.
        
        Args:
            val_loader: DataLoader with validation data
            model_type: Type of the model ('ffnn', 'rnn', 'ngram')
        
        Returns:
            Dictionary with validation metrics
        """
        self.network.eval()
        val_loss = 0
        total_tokens = 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                
                if model_type in ['ffnn', 'rnn']:
                    # Forward pass
                    if model_type == 'ffnn':
                        logits = self.network(inputs)
                    elif model_type == 'rnn':
                        logits, _ = self.network(inputs)
                        logits = logits.view(-1, logits.size(-1))
                        targets = targets.view(-1)
                    
                    # Calculate loss
                    loss = F.cross_entropy(logits, targets)
                    val_loss += loss.item() * inputs.size(0)
                    total_tokens += inputs.size(0)
                
                elif model_type == 'ngram':
                    # NGram-specific validation logic
                    probs = self.get_token_probabilities_for_document(inputs)
                    for prob in probs:
                        if prob > 0:
                            val_loss += -np.log(prob + 1e-10)
                            total_tokens += 1
        
        avg_val_loss = val_loss / total_tokens if total_tokens > 0 else float('inf')
        perplexity = np.exp(avg_val_loss) if total_tokens > 0 else float('inf')
        
        return {
            "val_loss": avg_val_loss,
            "val_perplexity": perplexity,
            "total_tokens": total_tokens
        }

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
        
        # Get total number of documents first for proper split calculation
        total_docs = sum(1 for _ in Dataset.get(dataset_name))
        logger.info(f"Total documents in dataset: {total_docs}")
        
        total_log_likelihood = 0.0
        total_tokens = 0
        doc_count = 0
        split_doc_count = 0
        
        logger.info(f"Evaluating {self.model_name} model on dataset '{dataset_name}' (split: {split})...")
        
<<<<<<< HEAD
        # Count total documents first for deterministic split
        total_docs = sum(1 for _ in dataset)
        dataset = Dataset.get(dataset_name)  # Re-get iterator
        
        for doc_id, document in enumerate(dataset):
            # Check if document belongs to requested split
=======
        # Reset dataset iterator
        dataset = Dataset.get(dataset_name)
        for doc_id, document in enumerate(dataset):
            # Check if document belongs to requested split (pass total_docs for proper split calculation)
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
            doc_split = get_document_split(doc_id, total_docs, train_ratio, val_ratio, seed)
            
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


if __name__ == "__main__":
    Model.available()
    model = Model.from_pretrained("ngram-2-loremipsum-whitespace")
