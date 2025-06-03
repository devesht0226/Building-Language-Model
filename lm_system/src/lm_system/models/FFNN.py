"""Feedforward Neural Network (FFNN) language model implementation.

This module provides the FFNNModel class, which implements a feedforward neural network
for language modeling. The model uses a fixed context window to predict the next word
based on the previous n-1 words using learned embeddings and hidden layers.

The model can be used directly:
>>> from lm_system.models import FFNNModel  
>>> model = FFNNModel(context_size=3, embedding_dim=100, hidden_dim=200)
>>> model.train_model(dataset_name="train", tokenizer=tokenizer)
>>> logits = model(input_ids)

Or loaded from a pre-trained model:
>>> from lm_system.models import Model
>>> model = Model.from_pretrained("ffnn-3-scientific")
>>> logits = model(input_ids)

Features:
- Feedforward neural network with configurable architecture
- Word embeddings for distributed representations  
- Multiple hidden layers with various activation functions
- Compatible with the Model interface for loading from config
- Supports training with backpropagation and various optimizers
"""

import pickle
import json
import yaml
import math
from collections import defaultdict, Counter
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
from lm_system.tokenizer import Tokenizer
from lm_system.models.model import Model
from lm_system.settings import get_logger

# Use centralized logging
logger = get_logger(__name__)

# Constants
DEFAULT_CONTEXT_SIZE = 3
DEFAULT_EMBEDDING_DIM = 100
DEFAULT_HIDDEN_DIM = 200
DEFAULT_NUM_HIDDEN_LAYERS = 1
DEFAULT_ACTIVATION = "tanh"
DEFAULT_DROPOUT = 0.1
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_BATCH_SIZE = 64
DEFAULT_EPOCHS = 10
DEFAULT_MAX_VOCAB_SIZE = 50000
EPSILON = 1e-10  # Small value to avoid log(0)


class FFNNDataset(TorchDataset):
    """PyTorch Dataset for FFNN language modeling.
    
    This dataset creates context-target pairs for training the FFNN model.
    Each sample consists of a context window of n tokens and the target next token.
    """
    
    def __init__(self, token_ids: List[int], context_size: int):
        """Initialize the dataset.
        
        Args:
            token_ids: List of all token IDs from the corpus
            context_size: Size of context window (n in n-gram)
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
        return len(self.samples)
    
    def __getitem__(self, idx):
        context, target = self.samples[idx]
        return torch.tensor(context, dtype=torch.long), torch.tensor(target, dtype=torch.long)


class FFNNNetwork(nn.Module):
    """PyTorch neural network implementation for FFNN language model.
    
    Architecture:
    Input (context) -> Embedding -> Concatenate -> Hidden Layers -> Output -> Softmax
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
        
        # Get embeddings for context tokens
        embeddings = self.embedding(context_ids)  # (batch_size, context_size, embedding_dim)
        
        # Concatenate embeddings to form input vector
        input_vector = embeddings.view(batch_size, -1)  # (batch_size, context_size * embedding_dim)
        
        # Pass through hidden layers
        hidden = input_vector
        for layer in self.hidden_layers:
            hidden = layer(hidden)
            hidden = self.activation(hidden)
            hidden = self.dropout(hidden)
        
        # Output layer (logits)
        logits = self.output_layer(hidden)  # (batch_size, vocab_size)
        
        return logits


class FFNNModel(Model):
    """Feedforward Neural Network language model.
    
    This model implements a feedforward neural network for language modeling.
    It uses a fixed context window to predict the next word based on learned
    embeddings and hidden representations.
    
    Key features:
    - Configurable network architecture (embedding size, hidden layers, etc.)
    - Word embeddings for distributed representations
    - Support for different activation functions and optimization strategies
    - Compatible with the Model interface for integration with the pipeline
    - Handles training with backpropagation and evaluation with perplexity
    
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
        self.vocab_to_idx = {}
        self.idx_to_vocab = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        logger.info(f"Initialized FFNN model with context_size={context_size}, "
                   f"embedding_dim={embedding_dim}, hidden_dim={hidden_dim}, device={self.device}")
    
    def __call__(self, inputs) -> torch.Tensor:
        """Forward pass of the model.
        
        Args:
            inputs: Input can be:
                - str: Text to be tokenized (e.g., "Hello world")
                - torch.Tensor: Token IDs, shape (batch_size, seq_length) or (seq_length,)
        
        Returns:
            Logits tensor of shape (batch_size, sequence_length, vocab_size)
        """
        if isinstance(inputs, str):
            # Handle string input by tokenizing
            tokenized = self.tokenizer(inputs)
            input_ids = tokenized["input_ids"][0]  # Remove batch dimension from tokenizer
        elif isinstance(inputs, torch.Tensor):
            # Handle tensor input
            input_ids = inputs
        else:
            raise TypeError(f"Expected str or torch.Tensor, got {type(inputs)}")
        
        # Ensure proper shape: convert 1D to 2D if needed
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)  # [seq_length] -> [1, seq_length]
        elif input_ids.dim() != 2:
            raise ValueError(f"Expected 1D or 2D tensor, got {input_ids.dim()}D")
        
        return self._forward(input_ids)
    
    def _forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Internal forward pass implementation.
        
        For the FFNN model, we calculate probabilities for each position where we have
        sufficient context. For text generation, the pipeline uses the last position.
        
        Args:
            input_ids: Tensor of shape (batch_size, sequence_length) containing token indices
            
        Returns:
            Logits tensor of shape (batch_size, sequence_length, vocab_size)
        """
        if self.network is None:
            raise RuntimeError("Model must be trained before inference")
        
        batch_size, seq_length = input_ids.shape
        vocab_size = len(self.vocab)
        
        # Create output tensor for logits
        logits = torch.zeros(batch_size, seq_length, vocab_size, device=self.device)
        
        # Move input to device
        input_ids = input_ids.to(self.device)
        
        # Process each sequence in the batch
        for batch_idx in range(batch_size):
            sequence = input_ids[batch_idx]
            
            # For each position where we have enough context
            for pos_idx in range(self.context_size, seq_length):
                # Extract context window
                context_start = pos_idx - self.context_size
                context = sequence[context_start:pos_idx]
                
                # Convert to vocab indices
                context_indices = []
                for token_id in context.tolist():
                    if token_id in self.vocab_to_idx:
                        context_indices.append(self.vocab_to_idx[token_id])
                    else:
                        # Handle unknown tokens (shouldn't happen in practice)
                        context_indices.append(0)  # Use first vocab item
                
                # Prepare input for network
                context_tensor = torch.tensor([context_indices], dtype=torch.long, device=self.device)
                
                # Get logits from network
                with torch.no_grad():
                    network_logits = self.network(context_tensor)  # (1, vocab_size)
                    
                # Store in output tensor
                logits[batch_idx, pos_idx, :] = network_logits.squeeze(0)
        
        return logits
    
    def _build_vocabulary(self, token_ids: List[int], max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE):
        """Build vocabulary from token IDs.
        
        Args:
            token_ids: List of all token IDs from corpus
            max_vocab_size: Maximum vocabulary size
        """
        # Count token frequencies
        token_counts = defaultdict(int)
        for token_id in token_ids:
            token_counts[token_id] += 1
        
        # Sort by frequency and take top tokens
        sorted_tokens = sorted(token_counts.items(), key=lambda x: x[1], reverse=True)
        
        # Build vocabulary
        self.vocab = set()
        for token_id, count in sorted_tokens[:max_vocab_size]:
            self.vocab.add(token_id)
        
        # Create mappings
        vocab_list = sorted(list(self.vocab))
        self.vocab_to_idx = {token: idx for idx, token in enumerate(vocab_list)}
        self.idx_to_vocab = {idx: token for token, idx in self.vocab_to_idx.items()}
        
        logger.info(f"Built vocabulary with {len(self.vocab)} tokens")
    
    def evaluate(self, dataset_name: str, tokenizer: Tokenizer) -> Dict[str, float]:
        """Evaluate the model on a dataset following ngram pattern."""
        if self.network is None:
            raise RuntimeError("Model must be trained before evaluation")
        
        logger.info(f"Evaluating FFNN model on dataset: {dataset_name}")
        
        dataset = Dataset.get(dataset_name)
        total_log_likelihood = 0.0
        total_tokens = 0
        
        # Process each document like ngram does
        for document in dataset:
            encoding = tokenizer(document)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            
            # Skip documents that are too short
            if len(tokens) < self.context_size:
                continue
            
            # Calculate log-likelihood for each position in the document
            for i in range(self.context_size, len(tokens)):
                # Create context from previous tokens
                context_start = i - self.context_size
                context = tokens[context_start:i]
                target_token = tokens[i]
                
                # Skip if target token not in vocabulary
                if target_token not in self.vocab_to_idx:
                    continue
                
                # Convert context to vocab indices
                context_indices = []
                valid_context = True
                for token_id in context:
                    if token_id in self.vocab_to_idx:
                        context_indices.append(self.vocab_to_idx[token_id])
                    else:
                        valid_context = False
                        break
                
                if not valid_context:
                    continue
                
                # Get model prediction
                context_tensor = torch.tensor([context_indices], dtype=torch.long, device=self.device)
                with torch.no_grad():
                    self.network.eval()
                    logits = self.network(context_tensor)  # (1, vocab_size)
                    log_probs = F.log_softmax(logits, dim=-1)
                    
                    # Get log probability of target token
                    target_idx = self.vocab_to_idx[target_token]
                    log_prob = log_probs[0, target_idx].item()
                    
                    total_log_likelihood += log_prob
                    total_tokens += 1
        
        # Calculate metrics
        avg_log_likelihood = total_log_likelihood / max(total_tokens, 1)
        perplexity = math.exp(-avg_log_likelihood)
        
        results = {
            "perplexity": perplexity,
            "avg_log_likelihood": avg_log_likelihood,
            "total_tokens": total_tokens
        }
        
        logger.info(f"Evaluation results: perplexity={perplexity:.4f}")
        return results
    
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
        """Train the FFNN model on the provided dataset following ngram pattern."""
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
        
        dataset = Dataset.get(dataset_name)
        
        # Process each document directly following ngram pattern
        all_token_ids = []
        document_count = 0
        for document in dataset:
            encoding = tokenizer(document)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            all_token_ids.extend(tokens)
            document_count += 1
        logger.info(f"Tokenized {document_count} documents, total {len(all_token_ids)} tokens")
        
        # Read vocabulary size from tokenizer config - the authoritative source
        vocab_size = max_vocab_size  # default fallback
        if hasattr(tokenizer, 'trained_tok_name') and tokenizer.trained_tok_name:
            try:
                from lm_system.tokenizer import SettingX
                cfg_file = SettingX.config_path(tokenizer.trained_tok_name)
                if cfg_file.exists():
                    import yaml
                    with open(cfg_file, 'r', encoding='utf-8') as f:
                        cfg_data = yaml.safe_load(f)
                        vocab_size = cfg_data.get('max_size', max_vocab_size)
                        logger.info(f"Read vocabulary size {vocab_size} from tokenizer config")
                else:
                    logger.warning(f"Tokenizer config file not found: {cfg_file}")
            except Exception as e:
                logger.warning(f"Could not read tokenizer config: {e}, using fallback")
        
        model.vocab = set(range(vocab_size))
        model.vocab_to_idx = {i: i for i in range(vocab_size)}
        model.idx_to_vocab = {i: i for i in range(vocab_size)}
        
        logger.info(f"Using vocabulary with {vocab_size} tokens")
        
        # Filter tokens to be within vocabulary range
        filtered_token_ids = [token_id for token_id in all_token_ids if 0 <= token_id < vocab_size]
        
        # Create dataset
        train_dataset = FFNNDataset(filtered_token_ids, context_size)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        logger.info(f"Created training dataset with {len(train_dataset)} samples")
        
        # Initialize network
        vocab_size = len(model.vocab)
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
        
        # Generate trained model name following exact ngram pattern
        final_vocab_size = len(model.vocab)
        model.trained_model_name = f"{model.model_name}-{context_size}-{dataset_name}-{model.tokenizer_type}-{activation}-{final_vocab_size}"
        
        logger.info("Training completed")
        model._save()
        
        return model
    
    def save(self, path: Optional[str] = None):
        """Save the model to the specified path or default location."""
        self._save()
    
    def load(self, path: Optional[str] = None):
        """Load the model from the specified path or default location."""
        self._load()
    
    def _save(self):
        """Save the model to disk following ngram pattern."""
        if self.trained_model_name is None:
            raise ValueError("Cannot save model without a trained_model_name")
        
        # Save model state following ngram directory structure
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
            "vocab_to_idx": self.vocab_to_idx,
            "idx_to_vocab": self.idx_to_vocab,
            "tokenizer_type": self.tokenizer_type,
            "trained_tokenizer_name": self.trained_tokenizer_name
        }
        
        with open(model_dir / "model_data.pkl", "wb") as f:
            pickle.dump(model_data, f)
        
        # Save network weights
        if self.network is not None:
            torch.save(self.network.state_dict(), model_dir / "network_weights.pth")
        
        # Save configuration following exact ngram pattern
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.trained_model_name}.yaml"
        
        config = {
            'model_type': self.model_name,  # Key change: model_type not model_name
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
        """Load the model from disk following ngram pattern."""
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
        self.vocab_to_idx = model_data["vocab_to_idx"]
        self.idx_to_vocab = model_data["idx_to_vocab"]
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
        """Load the associated tokenizer."""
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
            True if PyTorch is available, False otherwise
        """
        try:
            import torch
            import torch.nn
            return True
        except ImportError:
            return False