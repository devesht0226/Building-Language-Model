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
from torch.utils.data import DataLoader

import lm_system.settings as cfg
<<<<<<< HEAD
from lm_system.processing.dataset import Dataset, StreamingDataset
=======
from lm_system.processing.dataset import Dataset, data_preparation, StreamingDataset
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
from lm_system.processing.tokenizer import Tokenizer
from lm_system.models.model import Model
from lm_system.utility.types import SpecialTokens

# Use centralized logging
logger = cfg.MODULE_LOG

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


<<<<<<< HEAD
# FFNN uses StreamingDataset directly from dataset.py
=======
# FFNNDataset is now implemented in dataset.py as StreamingDataset with mode="ffnn" (Issue #6: ChunkedDataset removed)
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477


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
        model_type: Name of the model ("ffnn")
        context_size: Size of the context window
        embedding_dim: Dimension of word embeddings
        hidden_dim: Dimension of hidden layers
        network: The PyTorch neural network
        vocab: Vocabulary from training
        device: Computing device (CPU/GPU)
    """
    model_type = "ffnn"
    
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
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None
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
            model_name: Name of pre-trained model
            dataset_name: Name of dataset used for training
        """
        # Validate parameters
        if context_size <= 0:
            raise ValueError(f"context_size must be positive, got {context_size}")
            
        # Initialize parent class (sets up timer)
        super().__init__()
        
        # Set basic attributes first
        self.model_name = model_name
        self.dataset_name = dataset_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model components
        self.network = None
        self.vocab = set()
        self.tokenizer = None  # Initialize tokenizer attribute
        
        # If this is a pre-trained model, load it and return early
        if model_name is not None:
            # Set minimal attributes needed for loading
            self.context_size = context_size
            self.embedding_dim = embedding_dim
            self.hidden_dim = hidden_dim
            self.num_hidden_layers = num_hidden_layers
            self.activation = activation
            self.dropout = dropout
            self.learning_rate = learning_rate
            self.tokenizer_type = tokenizer_type
            self.trained_tokenizer_name = trained_tokenizer_name
            
            # Load the pre-trained model (this will overwrite attributes with saved values)
            self.load()
            
            # Load tokenizer if not provided
            if tokenizer is None:
                try:
                    self._load_tokenizer()
                except (ValueError, FileNotFoundError):
                    # Tokenizer may not exist (e.g., test tokenizers), allow None
                    logger.warning(f"Could not load tokenizer {self.trained_tokenizer_name}, model may need tokenizer set manually")
            else:
                self.tokenizer = tokenizer
                
            logger.info(f"Loaded pre-trained FFNN model '{model_name}' with "
                       f"context_size={self.context_size}, embedding_dim={self.embedding_dim}, "
                       f"hidden_dim={self.hidden_dim}, device={self.device}")
            return
        
        # For new models, set up tokenizer first
        if tokenizer is None:
            if tokenizer_type is not None and trained_tokenizer_name is not None:
                try:
                    tokenizer = Tokenizer.from_pretrained(trained_tokenizer_name)
                except (ValueError, FileNotFoundError):
                    # Allow tokenizer to be None if it can't be loaded (e.g., test tokenizers)
                    # The model may be loaded from path later which will handle tokenizer separately
                    pass
            if tokenizer is None and tokenizer_type is None:
                raise ValueError("A tokenizer or tokenizer_type must be provided!")
        
        # Set all attributes for new model
        self.context_size = context_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_hidden_layers = num_hidden_layers
        self.activation = activation
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.tokenizer = tokenizer
        if tokenizer is not None:
            self.tokenizer_type = tokenizer.tokenizer_name
            self.trained_tokenizer_name = getattr(tokenizer, 'tokenizer_name', None)
        else:
            self.tokenizer_type = tokenizer_type
            self.trained_tokenizer_name = trained_tokenizer_name
        
        logger.info(f"Initialized new FFNN model with context_size={context_size}, "
                   f"embedding_dim={embedding_dim}, hidden_dim={hidden_dim}, device={self.device}")
    
    def forward(self, inputs) -> torch.Tensor:
        """Main forward pass of the model with performance timing.
        
        Args:
            inputs: Input can be str (text) or torch.Tensor (token IDs)
        
        Returns:
            Logits tensor of shape (batch_size, vocab_size) for next token prediction
        """
        self.timer.start("forward_total")
        
        # Input preprocessing - handle both string and tensor inputs
        self.timer.start("input_preprocessing")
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
        self.timer.stop("input_preprocessing")
        
        # Model validation
        if self.network is None:
            raise RuntimeError("Model must be trained before inference")
        
        batch_size, seq_length = input_ids.shape
        
        # Context preparation
        self.timer.start("context_preparation")
        # Handle sequences shorter than context_size using PyTorch F.pad
        if seq_length < self.context_size:
            # Get [PAD] token ID, fallback to 0 if not available
            pad_token_id = self.tokenizer.token_to_id.get("[PAD]", 0)
            
            # Calculate padding needed (pad on the left side)
            padding_needed = self.context_size - seq_length
            
            # Use PyTorch F.pad: (pad_left, pad_right) for last dimension
            input_ids = F.pad(input_ids, (padding_needed, 0), value=pad_token_id)
        
        # Extract the last context_size tokens from each sequence
        contexts = input_ids[:, -self.context_size:]  # (batch_size, context_size)
        self.timer.stop("context_preparation")
        
        # Network execution
        self.timer.start("network_computation")
        with torch.no_grad():
            self.network.eval()
            
            # Time embedding lookup
            self.timer.start("embedding_lookup")
            embeddings = self.network.embedding(contexts)
            input_vector = embeddings.view(batch_size, -1)
            input_vector = self.network.dropout(input_vector)
            self.timer.stop("embedding_lookup")
            
            # Time hidden layer computation
            self.timer.start("hidden_layers_computation")
            x = input_vector
            for layer in self.network.hidden_layers:
                x = layer(x)
                x = self.network.activation(x)
                x = self.network.dropout(x)
            self.timer.stop("hidden_layers_computation")
            
            # Time output projection
            self.timer.start("output_projection")
            logits = self.network.output_layer(x)
            self.timer.stop("output_projection")
        self.timer.stop("network_computation")
        
        self.timer.stop("forward_total")
        return logits
    
    def __call__(self, inputs) -> torch.Tensor:
        """Delegate to forward method following PyTorch conventions."""
        return self.forward(inputs)
    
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
              max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE,
              checkpoint_interval: int = 1,
              resume_from_checkpoint: bool = False,
              train_ratio: float = 0.8,
              val_ratio: float = 0.1,
              patience: int = 3,
              seed: int = 42):
        """Train the FFNN model on a dataset using streaming approach.
        
        Args:
            dataset_name: Name of the dataset to train on
            tokenizer: Tokenizer for text processing
            context_size: Size of context window for predictions
            embedding_dim: Dimension of word embeddings
            hidden_dim: Size of hidden layers
            num_hidden_layers: Number of hidden layers
            activation: Activation function ("tanh", "relu", etc.)
            dropout: Dropout rate for regularization
            learning_rate: Learning rate for optimization
            batch_size: Batch size for training
            epochs: Number of training epochs
            max_vocab_size: Maximum vocabulary size
            checkpoint_interval: Save checkpoint every N epochs (default: 1, 0 to disable)
            
        Note:
            Truncation and padding are automatically set to context_size.
            resume_from_checkpoint: Whether to resume from latest checkpoint (default: False)
            train_ratio: Proportion of data for training set (default: 0.8)
            val_ratio: Proportion of data for validation set (default: 0.1)
            patience: Number of epochs to wait for validation improvement before early stopping (default: 3)
            seed: Random seed for reproducibility (default: 42)
            
        Returns:
            Trained FFNN model
        """
        import copy
        
        logger.info(f"Training FFNN model on dataset: {dataset_name}")
        logger.info(f"Training parameters: context_size={context_size}, embedding_dim={embedding_dim}, "
                   f"hidden_dim={hidden_dim}, num_hidden_layers={num_hidden_layers}, "
                   f"activation={activation}, dropout={dropout}, learning_rate={learning_rate}, "
                   f"batch_size={batch_size}, epochs={epochs}, max_vocab_size={max_vocab_size}")
        logger.info(f"Using train/val/test split: {train_ratio:.1%}/{val_ratio:.1%}/{1-train_ratio-val_ratio:.1%}")
        
        # Create model instance
        model = cls(
            context_size=context_size,
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_hidden_layers=num_hidden_layers,
            activation=activation,
            dropout=dropout,
            learning_rate=learning_rate,
            tokenizer=tokenizer,
            dataset_name=dataset_name
        )
        
        # Store tokenizer information
        model.tokenizer_type = tokenizer.tokenizer_name
        model.trained_tokenizer_name = getattr(tokenizer, 'tokenizer_name', None)
        
        # Build vocabulary directly from tokenizer (same logic as data_preparation)
        vocab = tuple(tokenizer.id_to_token.keys())
        vocab_size = len(vocab)
        logger.info(f"Using vocabulary of size {vocab_size}")

        # Store vocabulary on the model
        model.vocab = vocab

        train_stream = StreamingDataset(
            dataset_name=dataset_name,
<<<<<<< HEAD
            tokenizer=tokenizer,
            split="train",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            truncation=context_size,
            padding=context_size + 1,
            input_length=context_size,
            target_length=1,
        )

        val_stream = StreamingDataset(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            split="val",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            truncation=context_size,
            padding=context_size + 1,
            input_length=context_size,
            target_length=1,
        )

        # Wrap in DataLoaders for efficient batching
        train_loader = DataLoader(train_stream, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(val_stream, batch_size=batch_size, shuffle=False)
=======
            tokenizer=tokenizer, 
            model_type="ffnn",
            context_size=context_size,
            batch_size=batch_size,
            max_vocab_size=max_vocab_size,
            chunk_size=chunk_size,
            split='train',
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed
        )
        
        # Store vocabulary
        model.vocab = vocab        
        
        # Prepare validation data (using same vocabulary) - only if val_ratio > 0
        if val_ratio > 0:
            try:
                val_loader, _, _ = data_preparation(
                    dataset_name=dataset_name,
                    tokenizer=tokenizer, 
                    model_type="ffnn",
                    context_size=context_size,
                    batch_size=batch_size,
                    max_vocab_size=max_vocab_size,
                    chunk_size=chunk_size,
                    split='val',
                    train_ratio=train_ratio,
                    val_ratio=val_ratio,
                    seed=seed,
                    vocab=vocab  # Use same vocab as training
                )
            except ValueError as e:
                if "num_samples=0" in str(e):
                    logger.warning(f"No validation data available (val_ratio={val_ratio}), using training data for validation")
                    val_loader = train_loader
                else:
                    raise e
        else:
            # For small datasets with no validation data, use training data for validation
            logger.warning(f"No validation data available (val_ratio={val_ratio}), using training data for validation")
            val_loader = train_loader
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
        
        # Generate a trained model name following the pattern: model-context-dataset-tokenizer-activation-vocabsize
        tokenizer_name = getattr(tokenizer, 'tokenizer_name', None) or tokenizer.tokenizer_name
        model.model_name = f"{model.model_type}-{context_size}-{dataset_name}-{tokenizer_name}-{activation}-{vocab_size}"
        # Keep a backward-compatible alias expected by tooling/CLIs
        model.trained_model_name = model.model_name
        
        # Setup checkpoint directory and file
        checkpoint_dir = Path(cfg.MODEL_PATH) / model.model_type / "checkpoints"
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = checkpoint_dir / f"{model.model_name}_latest.pt"
        
        # Variables for training
        start_epoch = 0
        total_loss = 0
        best_val_loss = float('inf')
        best_model_state = None
        epochs_without_improvement = 0
        
        # Check for existing checkpoint
        if resume_from_checkpoint and checkpoint_path.exists():
            logger.info(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=model.device)
            
            # Initialize network with the right dimensions
            model.network = FFNNNetwork(
                vocab_size=vocab_size,
                context_size=context_size,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                activation=activation,
                dropout=dropout
            ).to(model.device)
            
            # Load saved weights and optimizer state
            model.network.load_state_dict(checkpoint['model_state_dict'])
            optimizer = optim.Adam(model.network.parameters(), lr=learning_rate)
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            # Resume from next epoch
            start_epoch = checkpoint['epoch'] + 1
            # If available, restore the accumulated loss
            if 'total_loss' in checkpoint:
                total_loss = checkpoint['total_loss']
            
            logger.info(f"Resuming training from epoch {start_epoch}/{epochs}")
        else:
            # Initialize network with determined vocabulary size
            model.network = FFNNNetwork(
                vocab_size=vocab_size,
                context_size=context_size,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_hidden_layers=num_hidden_layers,
                activation=activation,
                dropout=dropout
            ).to(model.device)
            
            # Setup optimizer
            optimizer = optim.Adam(model.network.parameters(), lr=learning_rate)
        
        # Training loop
        for epoch in range(start_epoch, epochs):
            # Training phase
            model.network.train()
            epoch_loss = 0
<<<<<<< HEAD
            num_batches = 0
=======
            num_batches = 0  # Count batches as we iterate (IterableDataset doesn't support len())
>>>>>>> ea6b8da3f2308e2eefd06be605922369ab1cc477
            
            for batch_idx, (contexts, targets) in enumerate(train_loader):
                contexts = contexts.to(model.device)
                targets = targets.to(model.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                logits = model.network(contexts)
                loss = F.cross_entropy(logits, targets)
                
                # Backward pass
                loss.backward()
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                
                if batch_idx % 100 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}, "
                               f"Loss: {loss.item():.4f}")
            
            avg_epoch_loss = epoch_loss / num_batches if num_batches > 0 else 0.0
            total_loss += avg_epoch_loss
            logger.info(f"Epoch {epoch+1}/{epochs} completed. Average train loss: {avg_epoch_loss:.4f}")
            
            # Validation phase
            model.network.eval()
            val_metrics = model.validate(val_loader, model_type='ffnn')
            avg_val_loss = val_metrics["val_loss"]
            logger.info(f"Validation loss: {avg_val_loss:.4f}, Perplexity: {val_metrics['val_perplexity']:.4f}")
            
            # Early stopping check
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_model_state = copy.deepcopy(model.network.state_dict())
                epochs_without_improvement = 0
                logger.info(f"New best validation loss: {avg_val_loss:.4f}")
            else:
                epochs_without_improvement += 1
                logger.info(f"No improvement for {epochs_without_improvement} epochs")
                
                if patience > 0 and epochs_without_improvement >= patience:
                    logger.info(f"Early stopping triggered after {epoch+1}/{epochs} epochs")
                    break
            
            # Save checkpoint if interval reached and checkpointing is enabled
            if checkpoint_interval > 0 and (epoch + 1) % checkpoint_interval == 0:
                checkpoint = {
                    'epoch': epoch,
                    'model_state_dict': model.network.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': avg_epoch_loss,
                    'val_loss': avg_val_loss,
                    'total_loss': total_loss,
                    # Include configuration for reference
                    'context_size': context_size,
                    'embedding_dim': embedding_dim,
                    'hidden_dim': hidden_dim,
                    'num_hidden_layers': num_hidden_layers,
                    'activation': activation,
                    'dropout': dropout
                }
                
                # Save checkpoint
                torch.save(checkpoint, checkpoint_path)
                logger.info(f"Checkpoint saved at epoch {epoch+1}")
        
        avg_training_loss = total_loss / (epoch + 1 - start_epoch)
        logger.info(f"Training completed. Average training loss: {avg_training_loss:.4f}")
        
        # Load the best model state before saving the final model
        if best_model_state is not None:
            logger.info(f"Loading best model state with validation loss: {best_val_loss:.4f}")
            model.network.load_state_dict(best_model_state)
        
        # Save the trained model
        model.save()
        logger.info(f"Best model saved with name: {model.model_name}")
        
        return model
        
    def get_token_probabilities_for_document(self, tokens: list) -> list:
        """Return a list of probabilities for each token position in the document (batched FFNN logic)."""
        if len(tokens) < self.context_size + 1:
            return []
        contexts = []
        targets = []
        for i in range(self.context_size, len(tokens)):
            contexts.append(tokens[i - self.context_size:i])
            targets.append(tokens[i])
        if not contexts:
            return []
        context_tensor = torch.tensor(contexts, dtype=torch.long).to(self.device)
        target_tensor = torch.tensor(targets, dtype=torch.long).to(self.device)
        self.network.eval()
        with torch.no_grad():
            logits = self.network(context_tensor)
            probs = torch.softmax(logits, dim=-1)
            chosen_probs = probs[range(len(targets)), target_tensor]
            return chosen_probs.cpu().numpy().tolist()
    
    def save(self, path=None):
        """Save the model to disk with all necessary components.
        
        Saves the model parameters, network weights, and configuration files
        to the appropriate directories.
        
        Raises:
            ValueError: If model_name is not set
        """
        if self.model_name is None:
            raise ValueError("Cannot save model without a model_name")
        
        # Create directory structure for model storage
        if path is not None:
            model_dir = Path(path)
        else:
            model_dir = Path(cfg.MODEL_PATH) / self.model_type / self.model_name
        
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Save complete model state (needed for full model reconstruction)
        # This includes the full vocabulary which is essential for loading
        model_data = {
            "model_name": self.model_name,  # Include model_name for loading
            "context_size": self.context_size,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "num_hidden_layers": self.num_hidden_layers,
            "activation": self.activation,
            "dropout": self.dropout,
            "learning_rate": self.learning_rate,
            "vocab": list(self.vocab),  # Essential: full vocabulary needed for model loading
            "tokenizer_type": self.tokenizer_type,
            "trained_tokenizer_name": self.trained_tokenizer_name,
            "dataset_name": self.dataset_name
        }
        
        with open(model_dir / "model_data.pkl", "wb") as f:
            pickle.dump(model_data, f)
        
        # Save network weights
        if self.network is not None:
            torch.save(self.network.state_dict(), model_dir / "network_weights.pth")
        
        # Create lightweight configuration file for model discovery and AutoModel
        # This is separate from model_data.pkl because it serves different purposes
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.model_name}.yaml"
        
        config = {
            'model_type': self.model_type,
            'model_name': self.model_name,
            'context_size': self.context_size,
            'embedding_dim': self.embedding_dim,
            'hidden_dim': self.hidden_dim,
            'num_hidden_layers': self.num_hidden_layers,
            'activation': self.activation,
            'dropout': self.dropout,
            'learning_rate': self.learning_rate,
            'tokenizer_type': self.tokenizer_type,
            'trained_tokenizer_name': self.trained_tokenizer_name,
            'vocab_size': len(self.vocab),  # Only size, not full vocab (keeps config lightweight)
            'dataset_name': self.dataset_name
        }
        
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        logger.info(f"Model saved to {model_dir}")
        logger.info(f"Config saved to {config_path}")
    
    def load(self):
        """Load the model from disk and restore all components.
        
        Restores the model parameters, initializes the network architecture,
        and loads the trained weights.
        
        Raises:
            ValueError: If model_name is not set
            FileNotFoundError: If model directory does not exist
        """
        if self.model_name is None:
            raise ValueError("Cannot load model without a model_name")
        
        model_dir = Path(cfg.MODEL_PATH) / self.model_type / self.model_name
        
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
        self.dataset_name = model_data.get("dataset_name", None)  # Backwards compatibility
        self.trained_model_name = self.model_name  # Ensure trained_model_name is set
        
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

    @classmethod
    def load_from_path(cls, path: Union[str, Path]) -> 'FFNNModel':
        """Load a model from a specific directory path."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model path not found: {path}")
            
        # Load model parameters
        with open(path / "model_data.pkl", "rb") as f:
            model_data = pickle.load(f)
            
        # Create instance
        # We need to handle potential mismatch if arguments changed, but passing kwargs is safest if init accepts them
        keys = [
            "context_size", "embedding_dim", "hidden_dim", "num_hidden_layers",
            "activation", "dropout", "learning_rate"
        ]
        kwargs = {k: model_data[k] for k in keys if k in model_data}
        
        # Handle tokenizer - try to load, but allow fallback for test tokenizers
        tokenizer = None
        trained_tokenizer_name = model_data.get("trained_tokenizer_name")
        if trained_tokenizer_name:
            try:
                tokenizer = Tokenizer.from_pretrained(trained_tokenizer_name)
            except (ValueError, FileNotFoundError):
                # For test tokenizers that aren't saved, we'll create a fallback
                logger.warning(f"Could not load tokenizer {trained_tokenizer_name}, model may need tokenizer set manually")
        
        # Get model_name - prefer from model_data, fallback to path name
        model_name = model_data.get("model_name") or model_data.get("trained_model_name")
        if model_name is None:
            # Extract from path if not in model_data
            model_name = path.name if path.is_dir() else path.parent.name
        
        model = cls(
            model_name=model_name, 
            dataset_name=model_data.get("dataset_name"),
            tokenizer_type=model_data.get("tokenizer_type"),
            trained_tokenizer_name=trained_tokenizer_name,
            tokenizer=tokenizer,
            **kwargs
        )
        
        # Ensure trained_model_name is set from model_name
        model.trained_model_name = model.model_name or model_name
        
        # Manually set vocab and network since they aren't fully set by init for existing model unless we call load()
        model.vocab = set(model_data["vocab"])
        
        # Initialize network
        vocab_size = len(model.vocab)
        model.network = FFNNNetwork(
            vocab_size=vocab_size,
            context_size=model.context_size,
            embedding_dim=model.embedding_dim,
            hidden_dim=model.hidden_dim,
            num_hidden_layers=model.num_hidden_layers,
            activation=model.activation,
            dropout=model.dropout
        ).to(model.device)
        
        # Load weights
        network_weights_path = path / "network_weights.pth"
        if network_weights_path.exists():
            model.network.load_state_dict(torch.load(network_weights_path, map_location=model.device))
        
        model.network.eval()
        # Ensure trained_model_name is set (same as model_name for loaded models)
        model.trained_model_name = model.model_name
        return model

    def _load_tokenizer(self):
        """Load the tokenizer associated with this model.
        
        Attempts to load the specific trained tokenizer if available,
        otherwise falls back to the base tokenizer type.
        """
        self.tokenizer = Tokenizer.from_pretrained(self.trained_tokenizer_name)
    
    @classmethod
    def from_config(cls, config):
        """Instantiate the model from a config dictionary.
        
        Args:
            config: Configuration dictionary containing model parameters
            
        Returns:
            FFNN model instance created from the configuration
        """
        return cls(
            context_size=config.get("context_size", DEFAULT_CONTEXT_SIZE),
            embedding_dim=config.get("embedding_dim", DEFAULT_EMBEDDING_DIM),
            hidden_dim=config.get("hidden_dim", DEFAULT_HIDDEN_DIM),
            num_hidden_layers=config.get("num_hidden_layers", DEFAULT_NUM_HIDDEN_LAYERS),
            activation=config.get("activation", DEFAULT_ACTIVATION),
            dropout=config.get("dropout", DEFAULT_DROPOUT),
            learning_rate=config.get("learning_rate", DEFAULT_LEARNING_RATE),
            tokenizer_type=config.get("tokenizer_type"),
            trained_tokenizer_name=config.get("trained_tokenizer_name"),
            model_name=config.get("model_name"),
            dataset_name=config.get("dataset_name")
        )
    
    @classmethod
    def is_available(cls) -> bool:
        """Check if the FFNN model implementation is available.
        
        Returns:
            True if the model class is available, False otherwise
        """
        return True

    def score_sentence(self, input_ids: torch.Tensor) -> float:
        """ Estimate the likelihood for the given input sequence """
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
        
        if len(input_ids) <= self.context_size:
            return float('inf')  # Not enough tokens to score
        
        # Get probabilities for each position
        probs = self.get_token_probabilities_for_document(input_ids)
        
        # Calculate log probabilities and sum them (matching NGram style)
        log_probs = np.asarray([np.log(prob) if prob > 0 else -float('inf') for prob in probs])
        return -np.sum(log_probs)
