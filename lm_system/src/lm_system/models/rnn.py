"""Recurrent Neural Network (RNN) language model implementation.

This module provides the RNNModel class for language modeling using a recurrent
neural network with sequential inputs and learned embeddings.

Example usage:
>>> from lm_system.models import RNNModel  
>>> model = RNNModel(hidden_dim=256, embedding_dim=128, num_layers=2)
>>> RNNModel.train(dataset_name="train", tokenizer=tokenizer)
>>> logits = model(input_ids)

Or load from pre-trained model:
>>> from lm_system.models import Model
>>> model = Model.from_pretrained("rnn-shakespeare-whitespace-256")
>>> logits = model(input_ids)

Features:
- Recurrent neural network with configurable architecture
- Word embeddings for distributed representations  
- Multiple layers and activation functions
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
from lm_system.processing.dataset import Dataset, StreamingDataset
from lm_system.processing.tokenizer import Tokenizer
from lm_system.models.model import Model
from lm_system.utility.types import SpecialTokens

# Use centralized logging
logger = cfg.MODULE_LOG

# Constants
DEFAULT_EMBEDDING_DIM = 128
DEFAULT_HIDDEN_DIM = 256
DEFAULT_NUM_LAYERS = 1
DEFAULT_ACTIVATION = "tanh"
DEFAULT_DROPOUT = 0.2
DEFAULT_LEARNING_RATE = 0.001
DEFAULT_BATCH_SIZE = 32
DEFAULT_SEQ_LENGTH = 20
DEFAULT_EPOCHS = 5
DEFAULT_MAX_VOCAB_SIZE = 50000
DEFAULT_RNN_TYPE = "gru"  # Options: "gru", "lstm", "simple"


# RNN uses StreamingDataset directly from dataset.py


class RNNNetwork(nn.Module):
    """PyTorch neural network implementation for RNN language model.
    
    Architecture: Input -> Embedding -> RNN Layers -> Output -> Softmax
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int, 
                 hidden_dim: int, num_layers: int = 1, 
                 rnn_type: str = "gru", dropout: float = 0.2):
        """Initialize the neural network.
        
        Args:
            vocab_size: Size of vocabulary
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden layers
            num_layers: Number of recurrent layers
            rnn_type: Type of RNN cell ("simple", "gru", "lstm")
            dropout: Dropout probability
        """
        super(RNNNetwork, self).__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type
        
        # Embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # RNN layers
        if rnn_type == "simple":
            self.rnn = nn.RNN(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True
            )
        elif rnn_type == "gru":
            self.rnn = nn.GRU(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True
            )
        elif rnn_type == "lstm":
            self.rnn = nn.LSTM(
                input_size=embedding_dim,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                dropout=dropout if num_layers > 1 else 0,
                batch_first=True
            )
        else:
            raise ValueError(f"Unsupported RNN type: {rnn_type}")
        
        # Output layer
        self.output_layer = nn.Linear(hidden_dim, vocab_size)

        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)

        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize network weights using Xavier initialization."""
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
        # Initialize embeddings
        nn.init.uniform_(self.embedding.weight, -0.1, 0.1)
    
    def forward(self, input_seq: torch.Tensor, hidden=None) -> Tuple[torch.Tensor, Any]:
        """Forward pass of the network.
        
        Args:
            input_seq: Tensor of shape (batch_size, seq_length) with token IDs
            hidden: Initial hidden state (optional)
            
        Returns:
            Tuple of (logits, final_hidden_state)
            - logits: Tensor of shape (batch_size, seq_length, vocab_size)
            - final_hidden_state: Hidden state for continued generation
        """
        batch_size, seq_length = input_seq.size()
        
        # Extract word embeddings for each token in the sequence
        embeddings = self.embedding(input_seq)  # (batch_size, seq_length, embedding_dim)
        embeddings = self.dropout(embeddings)
        
        # Process through RNN layers
        rnn_output, hidden = self.rnn(embeddings, hidden)  # rnn_output: (batch_size, seq_length, hidden_dim)
        
        # Apply dropout to RNN output
        rnn_output = self.dropout(rnn_output)
        
        # Generate logits for each position in the sequence
        logits = self.output_layer(rnn_output)  # (batch_size, seq_length, vocab_size)
        
        return logits, hidden


class RNNModel(Model):
    """Recurrent Neural Network language model.
    
    Implements a recurrent neural network for language modeling using sequential
    processing and hidden state for context.
    
    Attributes:
        model_type: Name of the model ("rnn")
        embedding_dim: Dimension of word embeddings
        hidden_dim: Dimension of hidden layers
        num_layers: Number of recurrent layers
        rnn_type: Type of RNN cell
        network: The PyTorch neural network
        vocab: Vocabulary from training
        device: Computing device (CPU/GPU)
    """
    model_type = "rnn"
    
    def __init__(
        self,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        hidden_dim: int = DEFAULT_HIDDEN_DIM,
        num_layers: int = DEFAULT_NUM_LAYERS,
        rnn_type: str = DEFAULT_RNN_TYPE,
        dropout: float = DEFAULT_DROPOUT,
        learning_rate: float = DEFAULT_LEARNING_RATE,
        seq_length: int = DEFAULT_SEQ_LENGTH,
        tokenizer: Optional[Tokenizer] = None,
        tokenizer_type: Optional[str] = None,
        trained_tokenizer_name: Optional[str] = None,
        model_name: Optional[str] = None,
        dataset_name: Optional[str] = None
    ):
        """Initialize the RNN model.
        
        Args:
            embedding_dim: Dimension of word embeddings
            hidden_dim: Dimension of hidden layers
            num_layers: Number of recurrent layers
            rnn_type: Type of RNN cell ("simple", "gru", "lstm")
            dropout: Dropout probability
            learning_rate: Learning rate for optimization
            seq_length: Length of sequences for training
            tokenizer: Tokenizer instance
            tokenizer_type: Type of tokenizer to create
            trained_tokenizer_name: Name of pre-trained tokenizer
            model_name: Name of pre-trained model
            dataset_name: Name of dataset used for training
        """
        # Validate parameters
        if rnn_type not in ["simple", "gru", "lstm"]:
            raise ValueError(f"Unsupported RNN type: {rnn_type}")
            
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
            self.embedding_dim = embedding_dim
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.rnn_type = rnn_type
            self.dropout = dropout
            self.learning_rate = learning_rate
            self.seq_length = seq_length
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
                
            logger.info(f"Loaded pre-trained RNN model '{model_name}' with "
                       f"embedding_dim={self.embedding_dim}, hidden_dim={self.hidden_dim}, "
                       f"num_layers={self.num_layers}, rnn_type={self.rnn_type}, device={self.device}")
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
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.rnn_type = rnn_type
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.seq_length = seq_length
        self.tokenizer = tokenizer
        if tokenizer is not None:
            self.tokenizer_type = tokenizer.tokenizer_name
            self.trained_tokenizer_name = getattr(tokenizer, 'tokenizer_name', None)
        else:
            self.tokenizer_type = tokenizer_type
            self.trained_tokenizer_name = trained_tokenizer_name
        
        logger.info(f"Initialized new RNN model with embedding_dim={embedding_dim}, "
                   f"hidden_dim={hidden_dim}, num_layers={num_layers}, rnn_type={rnn_type}, device={self.device}")
    
    def forward(self, inputs, hidden=None) -> Tuple[torch.Tensor, Any]:
        """Main forward pass of the model with performance timing.
        
        Args:
            inputs: Input can be str (text) or torch.Tensor (token IDs)
            hidden: Optional initial hidden state
        
        Returns:
            Tuple of (logits, final_hidden_state)
            - logits: Tensor of shape (batch_size, vocab_size) for next token prediction
            - final_hidden_state: Hidden state for continued generation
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
        
        # Process through network
        self.timer.start("network_computation")
        with torch.no_grad():
            self.network.eval()
            
            # Time embedding lookup
            self.timer.start("embedding_lookup")
            embeddings = self.network.embedding(input_ids)
            embeddings = self.network.dropout(embeddings)
            self.timer.stop("embedding_lookup")
            
            # Time RNN computation
            self.timer.start("rnn_computation")
            rnn_output, final_hidden = self.network.rnn(embeddings, hidden)
            rnn_output = self.network.dropout(rnn_output)
            self.timer.stop("rnn_computation")
            
            # Time output projection
            self.timer.start("output_projection")
            logits = self.network.output_layer(rnn_output)
            self.timer.stop("output_projection")
        self.timer.stop("network_computation")
        
        # For compatibility with other models, only return logits for the last token
        self.timer.start("final_processing")
        last_token_logits = logits[:, -1, :]
        self.timer.stop("final_processing")
        
        self.timer.stop("forward_total")
        return last_token_logits, final_hidden
    
    def __call__(self, inputs) -> torch.Tensor:
        """Delegate to forward method following PyTorch conventions.
        
        Implements the Model abstract method interface by returning only logits.
        This ensures compatibility with the base Model class and other framework components.
        """
        logits, _ = self.forward(inputs)
        return logits
    
    @classmethod
    def train(cls, dataset_name: str, tokenizer: Tokenizer, 
              embedding_dim: int = DEFAULT_EMBEDDING_DIM,
              hidden_dim: int = DEFAULT_HIDDEN_DIM,
              num_layers: int = DEFAULT_NUM_LAYERS,
              rnn_type: str = DEFAULT_RNN_TYPE,
              dropout: float = DEFAULT_DROPOUT,
              learning_rate: float = DEFAULT_LEARNING_RATE,
              batch_size: int = DEFAULT_BATCH_SIZE,
              seq_length: int = DEFAULT_SEQ_LENGTH,
              epochs: int = DEFAULT_EPOCHS,
              max_vocab_size: int = DEFAULT_MAX_VOCAB_SIZE,
              checkpoint_interval: int = 1,
              resume_from_checkpoint: bool = False,
              train_ratio: float = 0.8,
              val_ratio: float = 0.1,
              patience: int = 3,
              seed: int = 42):
        """Train the RNN model on a dataset using streaming approach.
        
        Args:
            dataset_name: Name of the dataset to train on
            tokenizer: Tokenizer for text processing
            embedding_dim: Dimension of word embeddings
            hidden_dim: Size of hidden layers
            num_layers: Number of recurrent layers
            rnn_type: Type of RNN cell ("simple", "gru", "lstm")
            dropout: Dropout rate for regularization
            learning_rate: Learning rate for optimization
            batch_size: Batch size for training
            seq_length: Length of sequences for training (used for truncation and padding)
            epochs: Number of training epochs
            max_vocab_size: Maximum vocabulary size
            checkpoint_interval: Save checkpoint every N epochs (default: 1, 0 to disable)
            
        Note:
            Truncation and padding are automatically set to seq_length.
            resume_from_checkpoint: Whether to resume from latest checkpoint (default: False)
            train_ratio: Proportion of data for training set (default: 0.8)
            val_ratio: Proportion of data for validation set (default: 0.1)
            patience: Number of epochs to wait for validation improvement before early stopping (default: 3)
            seed: Random seed for reproducibility (default: 42)
            
        Returns:
            Trained RNN model
        """
        import copy
        
        logger.info(f"Training RNN model on dataset: {dataset_name}")
        logger.info(f"Training parameters: embedding_dim={embedding_dim}, hidden_dim={hidden_dim}, "
                   f"num_layers={num_layers}, rnn_type={rnn_type}, "
                   f"dropout={dropout}, learning_rate={learning_rate}, "
                   f"batch_size={batch_size}, seq_length={seq_length}, "
                   f"epochs={epochs}, max_vocab_size={max_vocab_size}")
        logger.info(f"Using train/val/test split: {train_ratio:.1%}/{val_ratio:.1%}/{1-train_ratio-val_ratio:.1%}")
        
        # Create model instance
        model = cls(
            embedding_dim=embedding_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            rnn_type=rnn_type,
            dropout=dropout,
            learning_rate=learning_rate,
            seq_length=seq_length,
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
            tokenizer=tokenizer,
            split="train",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            truncation=None,
            padding=seq_length + 1,
            input_length=seq_length,
            target_length=seq_length,
        )

        val_stream = StreamingDataset(
            dataset_name=dataset_name,
            tokenizer=tokenizer,
            split="val",
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            seed=seed,
            truncation=None,
            padding=seq_length + 1,
            input_length=seq_length,
            target_length=seq_length,
        )

        # Wrap in DataLoaders; for RNN we keep sequential order (no shuffle)
        train_loader = DataLoader(train_stream, batch_size=batch_size, shuffle=False)
        val_loader = DataLoader(val_stream, batch_size=batch_size, shuffle=False)

        # Ensure dataset yields at least one training batch
        try:
            _first_batch = next(iter(train_loader), None)
            if _first_batch is None:
                raise ValueError(
                    f"Dataset '{dataset_name}' produced no training batches. "
                    "Ensure the dataset has enough documents and tokenizable content for the train split."
                )
        except StopIteration:
            raise ValueError(
                f"Dataset '{dataset_name}' produced no training batches. "
                "Ensure the dataset has enough documents and tokenizable content for the train split."
            )
        
        # Generate a trained model name following the pattern: model-hidden-dataset-tokenizer-rnntype-vocabsize
        tokenizer_name = getattr(tokenizer, 'tokenizer_name', None) or tokenizer.tokenizer_name
        model.model_name = f"{model.model_type}-{hidden_dim}-{dataset_name}-{tokenizer_name}-{rnn_type}-{vocab_size}"
        # Keep a backward-compatible alias expected by CLI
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
            model.network = RNNNetwork(
                vocab_size=vocab_size,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                rnn_type=rnn_type,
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
            model.network = RNNNetwork(
                vocab_size=vocab_size,
                embedding_dim=embedding_dim,
                hidden_dim=hidden_dim,
                num_layers=num_layers,
                rnn_type=rnn_type,
                dropout=dropout
            ).to(model.device)
            
            # Setup optimizer
            optimizer = optim.Adam(model.network.parameters(), lr=learning_rate)
        
        # Training loop
        for epoch in range(start_epoch, epochs):
            # Training phase
            model.network.train()
            epoch_loss = 0
            num_batches = 0  # Count batches as we iterate (IterableDataset doesn't support len())
            
            for batch_idx, (input_seq, target_seq) in enumerate(train_loader):
                input_seq = input_seq.to(model.device)
                target_seq = target_seq.to(model.device)
                
                optimizer.zero_grad()
                
                # Forward pass
                logits, _ = model.network(input_seq)
                
                # Reshape for cross entropy
                logits = logits.view(-1, vocab_size)
                targets = target_seq.view(-1)
                
                # Calculate loss
                loss = F.cross_entropy(logits, targets)
                
                # Backward pass
                loss.backward()
                
                # Clip gradients to prevent exploding gradients (common in RNNs)
                torch.nn.utils.clip_grad_norm_(model.network.parameters(), max_norm=5.0)
                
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
            val_metrics = model.validate(val_loader, model_type='rnn')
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
                    'embedding_dim': embedding_dim,
                    'hidden_dim': hidden_dim,
                    'num_layers': num_layers,
                    'rnn_type': rnn_type,
                    'dropout': dropout,
                    'seq_length': seq_length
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
        """Return a list of probabilities for each token position in the document.
        
        Uses a standard RNN evaluation approach with chunked processing and hidden state
        propagation between chunks to efficiently handle documents of any length without
        redundant computation.
        
        Args:
            tokens: List of token IDs representing the document
            
        Returns:
            list: Probabilities for each token position (from position 1 onward)
        """
        if len(tokens) < 2:
            return []
        
        # Standard chunk size for efficient processing
        chunk_size = 512
        probs = []
        
        # Initial hidden state
        hidden = None
        
        # Process document in chunks, maintaining hidden state between chunks
        for chunk_start in range(0, len(tokens) - 1, chunk_size):
            # Determine end of current chunk
            chunk_end = min(chunk_start + chunk_size + 1, len(tokens))
            
            # Get tokens for this chunk (include one extra for target)
            chunk_tokens = tokens[chunk_start:chunk_end]
            
            # Convert to tensor with batch dimension
            input_tensor = torch.tensor([chunk_tokens[:-1]], dtype=torch.long).to(self.device)
            target_tensor = torch.tensor(chunk_tokens[1:], dtype=torch.long).to(self.device)
            
            # Process through network, carrying forward hidden state
            self.network.eval()
            with torch.no_grad():
                logits, hidden = self.network(input_tensor, hidden)
                
                # Get probabilities for each position
                logits_squeezed = logits.squeeze(0)  # Remove batch dimension
                probs_tensor = torch.softmax(logits_squeezed, dim=-1)
                
                # Extract probability of actual next token for each position
                chunk_probs = probs_tensor[range(len(target_tensor)), target_tensor].cpu().numpy().tolist()
                probs.extend(chunk_probs)
                
                # Detach hidden state to prevent memory issues
                if isinstance(hidden, tuple):  # LSTM returns (hidden, cell)
                    hidden = tuple(h.detach() for h in hidden)
                else:
                    hidden = hidden.detach()
        
        return probs
    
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
        
        try:
            # Save complete model state (needed for full model reconstruction)
            model_data = {
                "model_name": self.model_name,  # Include model_name for loading
                "embedding_dim": self.embedding_dim,
                "hidden_dim": self.hidden_dim,
                "num_layers": self.num_layers,
                "rnn_type": self.rnn_type,
                "dropout": self.dropout,
                "learning_rate": self.learning_rate,
                "seq_length": self.seq_length,
                "vocab": list(self.vocab),  # Essential: full vocabulary needed for model loading
                "tokenizer_type": self.tokenizer_type,
                "trained_tokenizer_name": self.trained_tokenizer_name,
                "dataset_name": self.dataset_name
            }
        except AttributeError as e:
            print(f"DEBUG: Save failed with AttributeError: {e}")
            print(f"DEBUG: Available attributes: {dir(self)}")
            raise e
        
        with open(model_dir / "model_data.pkl", "wb") as f:
            pickle.dump(model_data, f)
        
        # Save network weights
        if self.network is not None:
            torch.save(self.network.state_dict(), model_dir / "network_weights.pth")
        
        # Create lightweight configuration file for model discovery and AutoModel
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.model_name}.yaml"
        
        config = {
            'model_type': self.model_type,
            'model_name': self.model_name,
            'embedding_dim': self.embedding_dim,
            'hidden_dim': self.hidden_dim,
            'num_layers': self.num_layers,
            'rnn_type': self.rnn_type,
            'dropout': self.dropout,
            'learning_rate': self.learning_rate,
            'seq_length': self.seq_length,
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
        
        self.embedding_dim = model_data["embedding_dim"]
        self.hidden_dim = model_data["hidden_dim"]
        self.num_layers = model_data["num_layers"]
        self.rnn_type = model_data["rnn_type"]
        self.dropout = model_data["dropout"]
        self.learning_rate = model_data["learning_rate"]
        self.seq_length = model_data["seq_length"]
        self.vocab = set(model_data["vocab"])
        self.tokenizer_type = model_data["tokenizer_type"]
        self.trained_tokenizer_name = model_data["trained_tokenizer_name"]
        self.dataset_name = model_data.get("dataset_name", None)  # Backwards compatibility
        self.trained_model_name = self.model_name  # Ensure trained_model_name is set
        
        # Initialize and load network
        vocab_size = len(self.vocab)
        self.network = RNNNetwork(
            vocab_size=vocab_size,
            embedding_dim=self.embedding_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            rnn_type=self.rnn_type,
            dropout=self.dropout
        ).to(self.device)
        
        # Load network weights
        network_weights_path = model_dir / "network_weights.pth"
        if network_weights_path.exists():
            self.network.load_state_dict(torch.load(network_weights_path, map_location=self.device))
            self.network.eval()
        
        logger.info(f"Model loaded from {model_dir}")
    
        logger.info(f"Model loaded from {model_dir}")

    @classmethod
    def load_from_path(cls, path: Union[str, Path]) -> 'RNNModel':
        """Load a model from a specific directory path."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Model path not found: {path}")
            
        # Load model parameters
        with open(path / "model_data.pkl", "rb") as f:
            model_data = pickle.load(f)
            
        # Create instance
        # RNNModel init parameters checking
        keys = [
            "embedding_dim", "hidden_dim", "num_layers",
            "rnn_type", "dropout", "learning_rate", "seq_length"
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
        model.network = RNNNetwork(
            vocab_size=vocab_size,
            embedding_dim=model.embedding_dim,
            hidden_dim=model.hidden_dim,
            num_layers=model.num_layers,
            rnn_type=model.rnn_type,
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
            RNN model instance created from the configuration
        """
        return cls(
            embedding_dim=config.get("embedding_dim", DEFAULT_EMBEDDING_DIM),
            hidden_dim=config.get("hidden_dim", DEFAULT_HIDDEN_DIM),
            num_layers=config.get("num_layers", DEFAULT_NUM_LAYERS),
            rnn_type=config.get("rnn_type", DEFAULT_RNN_TYPE),
            dropout=config.get("dropout", DEFAULT_DROPOUT),
            learning_rate=config.get("learning_rate", DEFAULT_LEARNING_RATE),
            seq_length=config.get("seq_length", DEFAULT_SEQ_LENGTH),
            tokenizer_type=config.get("tokenizer_type"),
            trained_tokenizer_name=config.get("trained_tokenizer_name"),
            model_name=config.get("model_name"),
            dataset_name=config.get("dataset_name")
        )
    
    @classmethod
    def is_available(cls) -> bool:
        """Check if the RNN model implementation is available.
        
        Returns:
            True if the model class is available, False otherwise
        """
        return True

    def score_sentence(self, input_ids: torch.Tensor) -> float:
        """ Estimate the likelihood for the given input sequence """
        if isinstance(input_ids, torch.Tensor):
            input_ids = input_ids.tolist()
        
        if len(input_ids) < 2:
            return float('inf')  # Not enough tokens to score
        
        # Get probabilities for each position
        probs = self.get_token_probabilities_for_document(input_ids)
        
        # Calculate log probabilities and sum them (matching NGram style)
        log_probs = np.asarray([np.log(prob) if prob > 0 else -float('inf') for prob in probs])
        return -np.sum(log_probs)