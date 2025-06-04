"""Feedforward Neural Network (FFNN) language model implementation.

This module provides the FFNNModel class for language modeling using a feedforward 
neural network with fixed context windows and learned embeddings.

Example usage:
>>> from lm_system.models import FFNNModel  
>>> model = FFNNModel(context_size=3, embedding_dim=128, hidden_dim=256)
>>> FFNNModel.train(dataset_name="train", tokenizer=tokenizer)
>>> logits = model(input_ids)

Or load from pre-trained model:
>>> from lm_system.models import Model
>>> model = Model.from_pretrained("ffnn-3-shakespeare-whitespace-tanh-100")
>>> logits = model(input_ids)

Features:
- Feedforward neural network with configurable architecture
- Word embeddings for distributed representations  
- Multiple hidden layers with various activation functions
- Compatible with the Model interface for loading from config
- Supports training with backpropagation and various optimizers
"""

import pickle
import yaml
import math
from pathlib import Path
from typing import Dict, Optional, Tuple, Any, List, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset as TorchDataset

import lm_system.settings as cfg
from lm_system.dataset import Dataset
from lm_system.tokenizer import Tokenizer, SettingX
from lm_system.models.model import Model
from lm_system.settings import get_logger

# Use centralized logging
logger = get_logger(__name__)

# Constants
DEFAULT_CONTEXT_SIZE = 3
DEFAULT_EMBEDDING_DIM = 128
DEFAULT_HIDDEN_DIM = 256
DEFAULT_NUM_HIDDEN_LAYERS = 1
DEFAULT_ACTIVATION = "tanh"
DEFAULT_DROPOUT = 0.1
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 5
DEFAULT_MAX_VOCAB_SIZE = 50000


class FFNNDataset(TorchDataset):
    """PyTorch Dataset for FFNN language modeling.
    
    Creates context-target pairs for training. Each sample consists of a context 
    window of tokens and the target next token.
    """
    
    def __init__(self, token_ids: List[int], context_size: int):
        """Initialize the dataset.
        
        Args:
            token_ids: List of all token IDs from the corpus
            context_size: Size of context window for prediction
        """
        self.token_ids = token_ids
        self.context_size = context_size
        
        # Create context-target pairs
        self.samples = []
        for i in range(context_size, len(token_ids)):
            context = token_ids[i - context_size:i]
            target = token_ids[i]
            self.samples.append((context, target))
    
    def __len__(self):
        """Return the number of context-target pairs available for training."""
        return len(self.samples)
    
    def __getitem__(self, idx):
        """Get a single training sample.
        
        Args:
            idx: Index of the sample to retrieve
            
        Returns:
            tuple: (context_tensor, target_tensor)
        """
        context, target = self.samples[idx]
        return torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)


class FFNNNetwork(nn.Module):
    """PyTorch neural network implementation for FFNN language model.
    
    Architecture: Input -> Embedding -> Concatenate -> Hidden Layers -> Output -> Softmax
    """
    
    def __init__(self, vocab_size: int, context_size: int, embedding_dim: int, 
                 hidden_dim: int, num_hidden_layers: int = 1, 
                 activation: str = "tanh", dropout: float = 0.1):
        """Initialize the neural network.
        
        Args:
            vocab_size: Size of vocabulary
            context_size: Context window size
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden layers
            num_hidden_layers: Number of hidden layers
            activation: Activation function ("tanh", "relu", "sigmoid")
            dropout: Dropout probability
        """
        super(FFNNNetwork, self).__init__()
        
        self.vocab_size = vocab_size
        self.context_size = context_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # Input to first hidden layer
        input_dim = context_size * embedding_dim
        
        # Hidden layers
        self.hidden_layers = nn.ModuleList()
        for i in range(num_hidden_layers):
            if i == 0:
                self.hidden_layers.append(nn.Linear(input_dim, hidden_dim))
            else:
                self.hidden_layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, vocab_size)
        
        # Activation function
        if activation == "tanh":
            self.activation = torch.tanh
        elif activation == "relu":
            self.activation = torch.relu
        elif activation == "sigmoid":
            self.activation = torch.sigmoid
        else:
            raise ValueError(f"Unsupported activation function: {activation}")
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for layer in self.hidden_layers:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)
        
        nn.init.xavier_uniform_(self.output_layer.weight)
        nn.init.zeros_(self.output_layer.bias)
        
        # Initialize embeddings
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
    
    def forward(self, context_ids: torch.Tensor) -> torch.Tensor:
        """Forward pass of the network.
        
        Args:
            context_ids: Tensor of shape (batch_size, context_size) with token IDs
            
        Returns:
            Logits tensor of shape (batch_size, vocab_size)
        """
        batch_size = context_ids.size(0)
        
        # Extract word embeddings for each token in the context
        embeddings = self.embedding(context_ids)  # (batch_size, context_size, embedding_dim)
        
        # Flatten embeddings into a single input vector per sample
        input_vector = embeddings.view(batch_size, -1)  # (batch_size, context_size * embedding_dim)
        
        # Apply hidden layers with activation and dropout
        hidden = input_vector
        for layer in self.hidden_layers:
            hidden = layer(hidden)
            hidden = self.activation(hidden)
            hidden = self.dropout(hidden)
        
        # Generate final vocabulary distribution logits
        logits = self.output_layer(hidden)  # (batch_size, vocab_size)
        
        return logits


class FFNNModel(Model):
    """Feedforward Neural Network language model.
    
    Implements a feedforward neural network for language modeling using a fixed 
    context window to predict the next word based on learned embeddings.
    
    Attributes:
        model_name: Name of the model ("ffnn")
        context_size: Size of the context window
        embedding_dim: Dimension of word embeddings
        hidden_dim: Dimension of hidden layers
        network: The PyTorch neural network
        vocab: Vocabulary from training
        device: Computing device (CPU/GPU)
    """
    model_name = "ffnn"
    
    def __init__(
        self,
        context_size: int = DEFAULT_CONTEXT_SIZE,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        num_hidden_layers: int = DEFAULT_NUM_HIDDEN_LAYERS,
        activation: str = DEFAULT_ACTIVATION,
        dropout: float = DEFAULT_DROPOUT,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        tokenizer: Optional[Tokenizer] = None,
        tokenizer_type: Optional[str] = None,
        trained_tokenizer_name: Optional[str] = None,
        trained_model_name: Optional[str] = None
    ):
        """Initialize the FFNN model.
        
        Args:
            context_size: Size of context window (number of tokens used for prediction)
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden layers
            num_hidden_layers: Number of hidden layers
            activation: Activation function ("tanh", "relu", "sigmoid")
            dropout: Dropout probability
            learning_rate: Learning rate for optimization
            tokenizer: Tokenizer instance
            tokenizer_type: Type of tokenizer to create
            trained_tokenizer_name: Name of pre-trained tokenizer
            trained_model_name: Name of pre-trained model
        """
        if tokenizer is None:
            if tokenizer_type is not None:
                tokenizer = Tokenizer.get(tokenizer_type, trained_tok_name=trained_tokenizer_name)
            else:
                raise ValueError("A tokenizer or tokenizer_type must be provided!")
        
        self.context_size = context_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        self.activation = activation
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.tokenizer = tokenizer
        self.tokenizer_type = tokenizer.tokenizer_name
        self.trained_model_name = trained_model_name
        self.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        # Initialize model components
        self.network = None
        self.vocab = set()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Initialized FFNN model with context_size={context_size}, "
                   f"embedding_dim={embedding_dim}, hidden_dim={hidden_dim}, device={self.device}")
    
    def __call__(self, inputs) -> torch.Tensor:
        """Forward pass of the model.
        
        Args:
            inputs: Input can be str (text) or torch.Tensor (token IDs)
        
        Returns:
            Logits tensor of shape (batch_size, sequence_length, vocab_size)
        """
        if isinstance(inputs, str):
            # Convert text input to token IDs using the model's tokenizer
            tokenized = self.tokenizer(inputs)
            input_ids = tokenized["input_ids"][0]  # Remove batch dimension from tokenizer
        elif isinstance(inputs, torch.Tensor):
            # Use pre-tokenized tensor input directly
            input_ids = inputs
        else:
            raise TypeError(f"Expected str or torch.Tensor, got {type(inputs)}")
        
        # Ensure tensor has proper batch dimension for processing
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)  # [seq_length] -> [1, seq_length]
        elif input_ids.dim() != 2:
            raise ValueError(f"Expected 1D or 2D tensor, got {input_ids.dim()}D")
        
        return self._forward(input_ids)
    
    def _forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Internal forward pass implementation.
        
        Computes logits for the last position in each sequence where sufficient 
        context is available.
        
        Args:
            input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
            
        Returns:
            Logits tensor of shape (batch_size, sequence_length, vocab_size)
        """
        if self.network is None:
            raise RuntimeError("Model must be trained before inference")
        
        batch_size, seq_length = input_ids.shape
        vocab_size = len(self.vocab)
        device = input_ids.device
        
        # Initialize output tensor to store logits for all positions
        logits = torch.zeros(batch_size, seq_length, vocab_size, device=device)
        
        # Process sequences only if they have sufficient context length
        if seq_length >= self.context_size:
            with torch.no_grad():
                self.network.eval()
                
                # Build context windows from the last valid position in each sequence
                contexts = []
                for batch_idx in range(batch_size):
                    sequence = input_ids[batch_idx]
                    # Focus on the final position where full context is available
                    pos_idx = seq_length - 1
                    context_start = pos_idx - self.context_size
                    context = sequence[context_start:pos_idx]
                    contexts.append(context)
                
                # Combine all contexts for efficient parallel processing
                context_batch = torch.stack(contexts).to(device)  # (batch_size, context_size)
                
                # Compute predictions for all sequences simultaneously
                network_logits = self.network(context_batch)  # (batch_size, vocab_size)
                
                # Place predictions at the final position of each sequence
                logits[:, -1, :] = network_logits
        
        return logits
    
    @classmethod
    def train(cls, dataset_name: str, tokenizer: Tokenizer, 
              context_size: int = DEFAULT_CONTEXT_SIZE,
              embedding_dim: int = DEFAULT_EMBEDDING_DIM,
              hidden_dim: int = DEFAULT_HIDDEN_DIM,
              num_hidden_layers: int = DEFAULT_NUM_HIDDEN_LAYERS,
              activation: str = DEFAULT_ACTIVATION,
              dropout: float = DEFAULT_DROPOUT,
              learning_rate: float = DEFAULT_LEARNING_RATE,
              batch_size: int = DEFAULT_BATCH_SIZE,
              epochs: int = DEFAULT_EPOCHS,
              max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE):
        """Train the FFNN model on the provided dataset.
        
        Creates and trains a new FFNN model instance using the specified parameters.
        
        Args:
            dataset_name: Name of the dataset to train on
            tokenizer: Tokenizer instance for text processing
            context_size: Size of context window for predictions
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden layers
            num_hidden_layers: Number of hidden layers in the network
            activation: Activation function ("tanh", "relu", "sigmoid")
            dropout: Dropout probability for regularization
            learning_rate: Learning rate for the optimizer
            batch_size: Batch size for training
            epochs: Number of training epochs
            max_vocab_size: Maximum vocabulary size to consider
            
        Returns:
            Trained FFNN model instance ready for inference or evaluation
        """
        logger.info(f"Training FFNN model on dataset: {dataset_name}")
        
        # Create model instance
        model = cls(
            context_size=context_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            dropout=dropout,
            learning_rate=learning_rate,
            tokenizer=tokenizer
        )
        
        # Store the trained tokenizer name if available
        model.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        # Prepare training data
        train_loader, vocab_size = model._prepare_data(
            dataset_name, tokenizer, context_size, batch_size, max_vocab_size
        )
        
        # Initialize network
        model.network = FFNNNetwork(
            vocab_size=vocab_size,
            context_size=context_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            dropout=dropout
        ).to(model.device)
        
        # Setup training
        optimizer = optim.Adam(model.network.parameters(), lr=learning_rate)
        criterion = nn.CrossEntropyLoss()
        
        # Training loop
        model.network.train()
        for epoch in range(epochs):
            total_loss = 0.0
            num_batches = 0
            
            for contexts, targets in train_loader:
                contexts = contexts.to(model.device)
                targets = targets.to(model.device)
                
                # Forward pass
                optimizer.zero_grad()
                logits = model.network(contexts)
                loss = criterion(logits, targets)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            perplexity = math.exp(avg_loss)
            logger.info(f"Epoch {epoch + 1}/{epochs}: loss={avg_loss:.4f}, perplexity={perplexity:.4f}")
        
        # Generate unique model name for identification and storage
        final_vocab_size = len(model.vocab)
        model.trained_model_name = f"{model.model_name}-{context_size}-{dataset_name}-{model.tokenizer_type}-{activation}-{final_vocab_size}"
        
        logger.info("Training completed")
        model._save()
        
        return model
    
    def _prepare_data(self, dataset_name: str, tokenizer: Tokenizer, 
                      context_size: int, batch_size: int, max_vocab_size: int):
        """Prepare training data by processing documents and creating DataLoader.
        
        Args:
            dataset_name: Name of the dataset to process
            tokenizer: Tokenizer instance for text processing
            context_size: Size of context window
            batch_size: Batch size for training
            max_vocab_size: Maximum vocabulary size
            
        Returns:
            Tuple of (train_loader, vocab_size)
        """
        dataset = Dataset.get(dataset_name)
        
        # Process documents and extract token sequences
        all_token_ids = []
        document_count = 0
        for document in dataset:
            encoding = tokenizer(document)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            all_token_ids.extend(tokens)
            document_count += 1
        logger.info(f"Tokenized {document_count} documents, total {len(all_token_ids)} tokens")
        
        # Determine vocabulary size from tokenizer configuration
        vocab_size = max_vocab_size  # default fallback
        if hasattr(tokenizer, 'trained_tok_name') and tokenizer.trained_tok_name:
            try:
                cfg_file = SettingX.config_path(tokenizer.trained_tok_name)
                if cfg_file.exists():
                    with open(cfg_file, 'r', encoding='utf-8') as f:
                        cfg_data = yaml.safe_load(f)
                        vocab_size = cfg_data.get('max_size', max_vocab_size)
                        logger.info(f"Read vocabulary size {vocab_size} from tokenizer config")
                else:
                    logger.warning(f"Tokenizer config file not found: {cfg_file}")
            except Exception as e:
                logger.warning(f"Could not read tokenizer config: {e}, using fallback")
        
        self.vocab = set(range(vocab_size))
        logger.info(f"Using vocabulary with {vocab_size} tokens")
        
        # Filter tokens to be within vocabulary range
        filtered_token_ids = [token_id for token_id in all_token_ids if 0 <= token_id < vocab_size]
        
        # Create dataset
        train_dataset = FFNNDataset(filtered_token_ids, context_size)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        logger.info(f"Created training dataset with {len(train_dataset)} samples")
        return train_loader, vocab_size
    
    def evaluate(self, dataset_name: str, tokenizer: Tokenizer) -> Dict[str, float]:
        """Evaluate the model on a dataset and compute performance metrics.
        
        Processes the dataset in batches to efficiently compute perplexity and 
        log-likelihood metrics.
        
        Args:
            dataset_name: Name of the dataset to evaluate on
            tokenizer: Tokenizer to use for text processing
            
        Returns:
            Dictionary containing evaluation metrics:
                - perplexity: Model perplexity on the dataset
                - avg_log_likelihood: Average log-likelihood per token
                - total_tokens: Number of tokens processed
        """
        if self.network is None:
            raise RuntimeError("Model must be trained before evaluation")
        
        logger.info(f"Evaluating FFNN model on dataset: {dataset_name}")
        
        dataset = Dataset.get(dataset_name)
        total_log_likelihood = 0.0
        total_tokens = 0
        vocab_size = len(self.vocab)
        
        # Collect all contexts and targets for batch processing
        all_contexts = []
        all_targets = []
        
        # Process each document
        for document in dataset:
            encoding = tokenizer(document)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            
            # Skip documents that are too short
            if len(tokens) < self.context_size:
                continue
            
            # Extract all valid contexts and targets from this document
            for i in range(self.context_size, len(tokens)):
                context_start = i - self.context_size
                context = tokens[context_start:i]
                target_token = tokens[i]
                
                # Skip if target token not in vocabulary (outside valid range)
                if not (0 <= target_token < vocab_size):
                    continue
                
                # Skip if any context token is outside vocabulary range
                if not all(0 <= token < vocab_size for token in context):
                    continue
                
                all_contexts.append(context)
                all_targets.append(target_token)
        
        if not all_contexts:
            logger.warning("No valid contexts found for evaluation")
            return {"perplexity": float('inf'), "avg_log_likelihood": 0.0, "total_tokens": 0}
        
        # Process in batches for efficiency
        batch_size = 512
        total_log_likelihood = 0.0
        total_tokens = len(all_contexts)
        
        self.network.eval()
        with torch.no_grad():
            for i in range(0, len(all_contexts), batch_size):
                batch_contexts = all_contexts[i:i + batch_size]
                batch_targets = all_targets[i:i + batch_size]
                
                # Convert to tensors
                context_tensor = torch.tensor(batch_contexts, dtype=torch.long).to(self.device)
                target_tensor = torch.tensor(batch_targets, dtype=torch.long).to(self.device)
                
                # Get logits from model
                logits = self.network(context_tensor)
                
                # Calculate log probabilities
                log_probs = F.log_softmax(logits, dim=-1)
                
                # Extract log probabilities for the target tokens
                target_log_probs = log_probs.gather(1, target_tensor.unsqueeze(1)).squeeze(1)
                
                # Accumulate log likelihood
                total_log_likelihood += target_log_probs.sum().item()
        
        # Calculate metrics
        avg_log_likelihood = total_log_likelihood / total_tokens
        perplexity = math.exp(-avg_log_likelihood)
        
        metrics = {
            'perplexity': perplexity,
            'avg_log_likelihood': avg_log_likelihood,
            'total_tokens': total_tokens
        }
        
        logger.info(f"Evaluation on {dataset_name}: Perplexity = {perplexity:.2f}")
        return metrics
    
    def save(self, path: Optional[str] = None):
        """Save the model to the specified path or default location."""
        self._save()
    
    def load(self, path: Optional[str] = None):
        """Load the model from the specified path or default location."""
        self._load()
    
    def _save(self):
        """Save the model to disk with all necessary components.
        
        Saves the model parameters, network weights, and configuration files
        to the appropriate directories.
        
        Raises:
            ValueError: If trained_model_name is not set
        """
        if self.trained_model_name is None:
            raise ValueError("Cannot save model without a trained_model_name")
        
        # Create directory structure for model storage
        model_dir = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save model parameters
        model_data = {
            "context_size": self.context_size,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "num_hidden_layers": self.num_hidden_layers,
            "activation": self.activation,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "vocab": list(self.vocab),
            "tokenizer_type": self.tokenizer_type,
            "trained_tokenizer_name": self.trained_tokenizer_name
        }
        
        with open(model_dir / "model_data.pkl", "wb") as f:
            pickle.dump(model_data, f)
        
        # Save network weights
        if self.network is not None:
            torch.save(self.network.state_dict(), model_dir / "network_weights.pth")
        
        # Create configuration file for model metadata
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.trained_model_name}.yaml"
        
        config = {
            'model_type': self.model_name,
            'trained_model_name': self.trained_model_name,
            'context_size': self.context_size,
            'embedding_dim': self.embedding_dim,
            'hidden_dim': self.hidden_dim,
            'num_hidden_layers': self.num_hidden_layers,
            'activation': self.activation,
            'dropout': self.dropout,
            'learning_rate': self.learning_rate,
            'tokenizer_type': self.tokenizer_type,
            'trained_tokenizer_name': self.trained_tokenizer_name,
            'vocab_size': len(self.vocab)
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        logger.info(f"Model saved to {model_dir}")
        logger.info(f"Config saved to {config_path}")
    
    def _load(self):
        """Load the model from disk and restore all components.
        
        Restores the model parameters, initializes the network architecture,
        and loads the trained weights.
        
        Raises:
            ValueError: If trained_model_name is not set
            FileNotFoundError: If model directory does not exist
        """
        if self.trained_model_name is None:
            raise ValueError("Cannot load model without a trained_model_name")
        
        model_dir = Path(cfg.MODEL_PATH) / self.model_name / self.trained_model_name
        
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        
        # Load model parameters
        with open(model_dir / "model_data.pkl", "rb") as f:
            model_data = pickle.load(f)
        
        self.context_size = model_data["context_size"]
        self.embedding_dim = model_data["embedding_dim"]
        self.hidden_dim = model_data["hidden_dim"]
        self.num_hidden_layers = model_data["num_hidden_layers"]
        self.activation = model_data["activation"]
        self.dropout = model_data["dropout"]
        self.learning_rate = model_data["learning_rate"]
        self.vocab = set(model_data["vocab"])
        self.tokenizer_type = model_data["tokenizer_type"]
        self.trained_tokenizer_name = model_data["trained_tokenizer_name"]
        
        # Initialize and load network
        vocab_size = len(self.vocab)
        self.network = FFNNNetwork(
            vocab_size=vocab_size,
            context_size=self.context_size,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_hidden_layers=self.num_hidden_layers,
            activation=self.activation,
            dropout=self.dropout
        ).to(self.device)
        
        # Load network weights
        network_weights_path = model_dir / "network_weights.pth"
        if network_weights_path.exists():
            self.network.load_state_dict(torch.load(network_weights_path, map_location=self.device))
            self.network.eval()
        
        logger.info(f"Model loaded from {model_dir}")
    
    def _load_tokenizer(self):
        """Load the tokenizer associated with this model.
        
        Attempts to load the specific trained tokenizer if available,
        otherwise falls back to the base tokenizer type.
        """
        if self.trained_tokenizer_name:
            self.tokenizer = Tokenizer.get(self.tokenizer_type, trained_tok_name=self.trained_tokenizer_name)
        else:
            self.tokenizer = Tokenizer.get(self.tokenizer_type)
    
    @classmethod
    def from_config(cls, config):
        """Instantiate the model from a config dictionary.
        
        Args:
            config: Configuration dictionary containing model parameters
            
        Returns:
            FFNN model instance created from the configuration
        """
        trained_model_name = config.get("trained_model_name")
        
        # Create model instance
        model = cls(
            context_size=config.get("context_size", DEFAULT_CONTEXT_SIZE),
            embedding_dim=config.get("embedding_dim", DEFAULT_EMBEDDING_DIM),
            hidden_dim=config.get("hidden_dim", DEFAULT_HIDDEN_DIM),
            num_hidden_layers=config.get("num_hidden_layers", DEFAULT_NUM_HIDDEN_LAYERS),
            activation=config.get("activation", DEFAULT_ACTIVATION),
            dropout=config.get("dropout", DEFAULT_DROPOUT),
            learning_rate=config.get("learning_rate", DEFAULT_LEARNING_RATE),
            tokenizer_type=config.get("tokenizer_type"),
            trained_tokenizer_name=config.get("trained_tokenizer_name"),
            trained_model_name=trained_model_name
        )
        
        # Load the trained model
        model._load()
        
        return model
    
    @classmethod
    def is_available(cls) -> bool:
        """Check if the FFNN model implementation is available.
        
        Returns:
            True if the model class is available, False otherwise
        """
        return True