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
from torch.utils.data import DataLoader, Dataset as TorchDataset

import lm_system.settings as cfg
from lm_system.dataset import Dataset, prepare_model_data
from lm_system.tokenizer import Tokenizer
from lm_system.settings import SettingX
from lm_system.models.model import Model
from lm_system.settings import get_logger

# Use centralized logging
logger = get_logger(__name__)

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


class RNNDataset(TorchDataset):
    """PyTorch Dataset for RNN language modeling.
    
    Creates sequence pairs for training. Each sample consists of a sequence of tokens
    and the shifted sequence for next token prediction.
    """
    
    def __init__(self, token_ids: List[int], seq_length: int):
        """Initialize the dataset.
        
        Args:
            token_ids: List of all token IDs from the corpus
            seq_length: Length of sequences for prediction
        """
        self.token_ids = token_ids
        self.seq_length = seq_length
        
        # Create input-target sequence pairs
        self.samples = []
        for i in range(0, len(token_ids) - seq_length, 1):
            # Input sequence
            input_seq = token_ids[i:i + seq_length]
            # Target sequence (shifted by one for next token prediction)
            target_seq = token_ids[i + 1:i + seq_length + 1]
            self.samples.append((input_seq, target_seq))

    def __len__(self):
        """Return the number of sequence pairs available for training."""
        return len(self.samples)

    def __getitem__(self, idx):
        """Get a single training sample.
        
        Args:
            idx: Index of the sample to retrieve
            
        Returns:
            tuple: (input_tensor, target_tensor)
        """
        input_seq, target_seq = self.samples[idx]
        return torch.tensor(input_seq, dtype=torch.long), torch.tensor(target_seq, dtype=torch.long)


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
        model_name: Name of the model ("rnn")
        embedding_dim: Dimension of word embeddings
        hidden_dim: Dimension of hidden layers
        num_layers: Number of recurrent layers
        rnn_type: Type of RNN cell
        network: The PyTorch neural network
        vocab: Vocabulary from training
        device: Computing device (CPU/GPU)
    """
    model_name = "rnn"
    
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
        trained_model_name: Optional[str] = None,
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
            trained_model_name: Name of pre-trained model
            dataset_name: Name of dataset used for training
        """
        # Set basic attributes first
        self.trained_model_name = trained_model_name
        self.dataset_name = dataset_name
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model components
        self.network = None
        self.vocab = set()
        
        # If this is a pre-trained model, load it and return early
        if trained_model_name is not None:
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
                self._load_tokenizer()
            else:
                self.tokenizer = tokenizer
                
            logger.info(f"Loaded pre-trained RNN model '{trained_model_name}' with "
                       f"embedding_dim={self.embedding_dim}, hidden_dim={self.hidden_dim}, "
                       f"num_layers={self.num_layers}, rnn_type={self.rnn_type}, device={self.device}")
            return
        
        # For new models, set up tokenizer first
        if tokenizer is None:
            if tokenizer_type is not None:
                tokenizer = Tokenizer.get(tokenizer_type, trained_tok_name=trained_tokenizer_name)
            else:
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
        self.tokenizer_type = tokenizer.tokenizer_name
        self.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        logger.info(f"Initialized new RNN model with embedding_dim={embedding_dim}, "
                   f"hidden_dim={hidden_dim}, num_layers={num_layers}, rnn_type={rnn_type}, device={self.device}")
    
    def forward(self, inputs, hidden=None) -> Tuple[torch.Tensor, Any]:
        """Main forward pass of the model with RNN-specific functionality.
        
        Args:
            inputs: Input can be str (text) or torch.Tensor (token IDs)
            hidden: Optional initial hidden state
        
        Returns:
            Tuple of (logits, final_hidden_state)
            - logits: Tensor of shape (batch_size, vocab_size) for next token prediction
            - final_hidden_state: Hidden state for continued generation
        """
        # Input preprocessing - handle both string and tensor inputs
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
        
        # Model validation
        if self.network is None:
            raise RuntimeError("Model must be trained before inference")
        
        # Process through network
        with torch.no_grad():
            self.network.eval()
            logits, final_hidden = self.network(input_ids, hidden)
        
        # For compatibility with other models, only return logits for the last token
        # This matches the behavior in the _get_token_probability method
        last_token_logits = logits[:, -1, :]
        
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
              chunk_size: int = 100):
        """Train the RNN model on a dataset.
        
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
            seq_length: Length of sequences for training
            epochs: Number of training epochs
            max_vocab_size: Maximum vocabulary size
            chunk_size: Number of documents to process per chunk (default: 100)
            
        Returns:
            Trained RNN model
        """
        
        logger.info(f"Training RNN model on dataset: {dataset_name}")
        logger.info(f"Training parameters: embedding_dim={embedding_dim}, hidden_dim={hidden_dim}, "
                   f"num_layers={num_layers}, rnn_type={rnn_type}, dropout={dropout}, "
                   f"learning_rate={learning_rate}, batch_size={batch_size}, seq_length={seq_length}, "
                   f"epochs={epochs}, max_vocab_size={max_vocab_size}")
        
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
        model.trained_tokenizer_name = getattr(tokenizer, 'trained_tok_name', None)
        
        # Prepare data with chunking support
        train_loader, vocab_size = model._prepare_data(
            dataset_name=dataset_name,
            tokenizer=tokenizer, 
            seq_length=seq_length,
            batch_size=batch_size,
            max_vocab_size=max_vocab_size,
            chunk_size=chunk_size
        )
        
        # Generate a trained model name following the pattern: model-hiddensize-dataset-tokenizer-rnntype
        tokenizer_name = getattr(tokenizer, 'trained_tok_name', None) or tokenizer.tokenizer_name
        model.trained_model_name = f"{model.model_name}-{hidden_dim}-{dataset_name}-{tokenizer_name}-{rnn_type}"
        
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
        model.network.train()
        total_loss = 0
        num_batches = len(train_loader)
        
        for epoch in range(epochs):
            epoch_loss = 0
            
            for batch_idx, (inputs, targets) in enumerate(train_loader):
                inputs = inputs.to(model.device)
                targets = targets.to(model.device)
                
                optimizer.zero_grad()
                
                # Forward pass - start fresh for each batch (standard approach)
                logits, _ = model.network(inputs, hidden=None)
                
                # Reshape for loss calculation
                logits_flat = logits.view(-1, vocab_size)
                targets_flat = targets.view(-1)
                
                # Calculate loss
                loss = F.cross_entropy(logits_flat, targets_flat)
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping to prevent explosion
                torch.nn.utils.clip_grad_norm_(model.network.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                epoch_loss += loss.item()
                
                if batch_idx % 100 == 0:
                    logger.info(f"Epoch {epoch+1}/{epochs}, Batch {batch_idx}/{num_batches}, "
                               f"Loss: {loss.item():.4f}")
            
            avg_epoch_loss = epoch_loss / num_batches
            total_loss += avg_epoch_loss
            logger.info(f"Epoch {epoch+1}/{epochs} completed. Average loss: {avg_epoch_loss:.4f}")
        
        avg_training_loss = total_loss / epochs
        logger.info(f"Training completed. Average training loss: {avg_training_loss:.4f}")
        
        # Save the trained model
        model.save()
        logger.info(f"Model saved with name: {model.trained_model_name}")
        
        return model
    
    def _prepare_data(self, dataset_name: str, tokenizer: Tokenizer, 
                      seq_length: int, batch_size: int, max_vocab_size: int,
                      chunk_size: int = 100):
        """Prepare training data for RNN model.
        
        Args:
            dataset_name: Name of dataset to use
            tokenizer: Tokenizer for text processing
            seq_length: Length of sequences for training
            batch_size: Batch size for training
            max_vocab_size: Maximum vocabulary size
            chunk_size: Number of documents to process per chunk
            
        Returns:
            Tuple of (DataLoader, vocab_size)
        """
        # Use the existing prepare_model_data function for tokenization and vocabulary building
        filtered_token_ids, vocab_size, vocab = prepare_model_data(
            dataset_name=dataset_name, 
            tokenizer=tokenizer, 
            max_vocab_size=max_vocab_size,
            chunk_size=chunk_size
        )
        
        # Create RNN dataset from the tokenized data
        train_dataset = RNNDataset(filtered_token_ids, seq_length)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        self.vocab = vocab
        return train_loader, vocab_size
    
    def get_token_probabilities_for_document(self, tokens: list) -> list:
        """Return a list of probabilities for each token position in the document (batched RNN logic)."""
        if len(tokens) < 2:
            return []
        input_seqs = []
        target_seqs = []
        for i in range(1, len(tokens)):
            input_seqs.append(tokens[:i])
            target_seqs.append(tokens[i])
        if not input_seqs:
            return []
        max_len = max(len(seq) for seq in input_seqs)
        padded_inputs = [([0] * (max_len - len(seq)) + seq) for seq in input_seqs]
        input_tensor = torch.tensor(padded_inputs, dtype=torch.long).to(self.device)
        target_tensor = torch.tensor(target_seqs, dtype=torch.long).to(self.device)
        self.network.eval()
        with torch.no_grad():
            logits, _ = self.network(input_tensor)
            last_logits = logits[range(len(target_seqs)), -1, :]
            probs = torch.softmax(last_logits, dim=-1)
            chosen_probs = probs[range(len(target_seqs)), target_tensor]
            return chosen_probs.cpu().numpy().tolist()
    
    def save(self):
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
        
        # Save complete model state (needed for full model reconstruction)
        model_data = {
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
        
        with open(model_dir / "model_data.pkl", "wb") as f:
            pickle.dump(model_data, f)
        
        # Save network weights
        if self.network is not None:
            torch.save(self.network.state_dict(), model_dir / "network_weights.pth")
        
        # Create lightweight configuration file for model discovery and AutoModel
        config_dir = Path(cfg.MODEL_PATH) / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        config_path = config_dir / f"{self.trained_model_name}.yaml"
        
        config = {
            'model_type': self.model_name,
            'trained_model_name': self.trained_model_name,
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
            trained_model_name=config.get("trained_model_name"),
            dataset_name=config.get("dataset_name")
        )
    
    @classmethod
    def is_available(cls) -> bool:
        """Check if the RNN model implementation is available.
        
        Returns:
            True if the model class is available, False otherwise
        """
        return True

    def _batched_evaluate(self, dataset_name: str, tokenizer: Tokenizer) -> Dict[str, float]:
        """Efficient batched evaluation for RNN models."""
        dataset = Dataset.get(dataset_name)
        total_log_likelihood = 0.0
        total_tokens = 0
        for document in dataset:
            encoding = tokenizer(document)
            ids = encoding['input_ids'].tolist()
            tokens = ids[0] if isinstance(ids[0], list) else ids
            if len(tokens) < 2:
                continue
            input_seqs = []
            target_seqs = []
            for i in range(1, len(tokens)):
                input_seqs.append(tokens[:i])
                target_seqs.append(tokens[i])
            if not input_seqs:
                continue
            # Pad input sequences to the same length
            max_len = max(len(seq) for seq in input_seqs)
            padded_inputs = [([0] * (max_len - len(seq)) + seq) for seq in input_seqs]
            input_tensor = torch.tensor(padded_inputs, dtype=torch.long).to(self.device)
            target_tensor = torch.tensor(target_seqs, dtype=torch.long).to(self.device)
            self.network.eval()
            with torch.no_grad():
                logits, _ = self.network(input_tensor)
                # Only use the last output for each sequence
                last_logits = logits[range(len(target_seqs)), -1, :]
                probs = F.softmax(last_logits, dim=-1)
                chosen_probs = probs[range(len(target_seqs)), target_tensor]
                total_log_likelihood += torch.log(chosen_probs + 1e-10).sum().item()
                total_tokens += len(target_seqs)
        if total_tokens == 0:
            return {"perplexity": float('inf'), "avg_log_likelihood": 0.0, "total_tokens": 0}
        avg_log_likelihood = total_log_likelihood / total_tokens
        perplexity = np.exp(-avg_log_likelihood)
        return {
            'perplexity': perplexity,
            'avg_log_likelihood': avg_log_likelihood,
            'total_tokens': total_tokens
        }