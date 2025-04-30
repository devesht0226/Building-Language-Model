import lm_system.settings as cfg
from typing import List, Dict, Optional, Any
from abc import ABC, abstractmethod
import torch
import numpy as np
import re


class Sampling(ABC):
    """Baseclass for sampling from probability distributions
    """
    @classmethod
    def get(cls, sampling_name) -> 'Sampling':
        """ Getter. Return a new instance of the `Sampling` subclass
        with the matching `sampling_name`
        """
        for sampling in cls.__subclasses__():
            if sampling_name == sampling.sampling_name: 
                return sampling()
        raise ValueError(f"No registered sampling method with the name {sampling_name}")

    @classmethod
    def get_class(cls, sampling_name) -> type:
        """ Getter. Return the `Sampling` subclass with the matching `sampling_name`
        """
        for sampling in cls.__subclasses__():
            if sampling_name == sampling.sampling_name: 
                return sampling
        raise ValueError(f"No registered sampling method with the name {sampling_name}")

    @classmethod
    def available(cls) -> List[str]:
        """Returns a list of available sampling methods"""
        return [sampling.sampling_name 
                for sampling in cls.__subclasses__()
                if sampling.is_available()]
    
    @abstractmethod
    def __call__(self, logits: torch.Tensor) -> int:
        """Sample a token index from the logits
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The selected token index
        """
        pass
    
    @classmethod
    def is_available(cls) -> bool:
        """Check if the sampling method is available"""
        return True


class GreedyDecoding(Sampling):
    """Greedy decoding always selects the token with the highest probability"""
    sampling_name = "greedy"
    
    def __init__(self):
        """Initialize the greedy decoding"""
        pass
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Select the token with the highest probability
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The token index with the highest probability
        """
        # Check for empty or invalid logits
        if logits.numel() == 0 or torch.all(torch.isnan(logits)):
            return 0  # Default to first token (usually [UNK])
            
        # Get the index of the highest value in logits
        return torch.argmax(logits).item()
    
    @classmethod
    def is_available(cls) -> bool:
        """Greedy decoding is always available"""
        return True


class RandomSampling(Sampling):
    """Sample from the probability distribution defined by the logits"""
    sampling_name = "random"
    
    def __init__(self, temperature: float = 1.0):
        """Initialize random sampling
        
        Args:
            temperature: Controls the randomness of predictions. Lower means more deterministic.
                         As temperature approaches 0, this becomes equivalent to greedy decoding.
        """
        self.temperature = temperature
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Sample a token based on its probability distribution
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The sampled token index
        """
        # Check for empty or invalid logits
        if logits.numel() == 0 or torch.all(torch.isnan(logits)):
            return 0  # Default to first token (usually [UNK])
            
        if self.temperature == 0:
            # If temperature is 0, fall back to greedy decoding
            return torch.argmax(logits).item()
        
        # Apply temperature to logits
        logits = logits / self.temperature
        
        # Convert to probabilities
        probs = torch.softmax(logits, dim=0)
        
        # Convert to numpy for sampling
        probs_np = probs.detach().cpu().numpy()
        
        # Check if probabilities are valid for sampling
        if len(probs_np) == 0 or np.isclose(np.sum(probs_np), 0.0):
            # If all probabilities are zero or array is empty, use uniform distribution
            return np.random.randint(0, len(probs_np) if len(probs_np) > 0 else 1)
        
        # Ensure probabilities sum to 1 (handle numerical issues)
        probs_np = probs_np / np.sum(probs_np)
        
        # Sample from the distribution
        token_id = np.random.choice(len(probs_np), p=probs_np)
        
        return token_id
    
    @classmethod
    def is_available(cls) -> bool:
        """Random sampling is always available"""
        return True


class TopKSampling(Sampling):
    """Sample from the top-k most likely tokens"""
    sampling_name = "top-k"
    
    def __init__(self, k: int = 5, temperature: float = 1.0):
        """Initialize top-k sampling
        
        Args:
            k: Number of highest probability tokens to consider for sampling
            temperature: Controls the randomness of predictions
        """
        self.k = k
        self.temperature = temperature
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Sample from the top-k tokens
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The sampled token index
        """
        # Apply temperature
        logits = logits / self.temperature
        
        # Handle empty or all-zero logits
        if len(logits) == 0 or torch.all(torch.isclose(logits, torch.tensor(0.0))):
            # Return a random token ID
            return np.random.randint(0, len(logits) if len(logits) > 0 else 1)
        
        # Get the top-k logits and corresponding indices
        top_k_logits, top_k_indices = torch.topk(logits, min(self.k, len(logits)))
        
        # Convert top-k logits to probabilities
        top_k_probs = torch.softmax(top_k_logits, dim=0)
        
        # Sample from the top-k distribution
        top_k_probs_np = top_k_probs.detach().cpu().numpy()
        top_k_indices_np = top_k_indices.detach().cpu().numpy()
        
        # Check if probabilities are valid for sampling
        if len(top_k_probs_np) == 0 or np.isclose(np.sum(top_k_probs_np), 0.0):
            # If all probabilities are zero or array is empty, randomly select from top-k
            if len(top_k_indices_np) > 0:
                return top_k_indices_np[np.random.randint(0, len(top_k_indices_np))]
            return 0  # Fallback to first token
        
        # Ensure probabilities sum to 1 (handle numerical issues)
        top_k_probs_np = top_k_probs_np / np.sum(top_k_probs_np)
        
        # Sample the index within the top-k
        sampled_index = np.random.choice(len(top_k_probs_np), p=top_k_probs_np)
        
        # Get the actual token index
        return top_k_indices_np[sampled_index]
    