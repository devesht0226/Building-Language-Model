"""Decoding strategies for text generation in the lm_system package.

This module provides different decoding strategies to generate text from language models.
The strategies are organized into conceptual categories based on the lecture framework:

1. Sampling Methods: How to select tokens from probability distributions
2. Scoring Methods: How to modify probabilities before sampling  
3. Individual Strategies: Beam Search and Contrastive Search

Usage examples:
>>> from lm_system.decoding.decoding import Decoder
>>> decoder = Decoder.get("greedy")
>>> next_token_id = decoder(logits)
"""

import torch
import torch.nn.functional as F
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple, Dict, Union



# BASE CLASSES


class Decoder(ABC):
    """Base class for all decoding strategies."""
    
    @classmethod
    def get(cls, method_name: str, **kwargs):
        """Get a decoding strategy by name.
        
        Args:
            method_name: Name of the decoding strategy to use
            **kwargs: Additional arguments for the decoding strategy
            
        Returns:
            An instance of the requested decoding strategy
            
        Raises:
            ValueError: If no decoding strategy with the given name exists
        """
        # Search through all decoder subclasses
        all_decoder_classes = (
            SamplingMethod.__subclasses__() + 
            ScoringMethod.__subclasses__() + 
            [BeamSearch, ContrastiveSearch]  # Individual strategies
        )
        
        for decoder_class in all_decoder_classes:
            if hasattr(decoder_class, 'sampling_name') and method_name == decoder_class.sampling_name:
                return decoder_class(**kwargs)
        raise ValueError(f"No registered decoding strategy with name '{method_name}'")
    
    @abstractmethod
    def __call__(self, logits: torch.Tensor) -> int:
        """Decode the next token from logits.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The selected token ID
        """
        pass


class SamplingMethod(Decoder):
    """Base class for pure sampling strategies."""
    pass


class ScoringMethod(Decoder):
    """Base class for scoring strategies."""
    pass



# SAMPLING METHODS


class GreedySampling(SamplingMethod):
    """Greedy sampling strategy.
    
    Always selects the token with highest probability.
    """
    sampling_name = "greedy"
    
    def __init__(self):
        """Initialize greedy sampling."""
        pass
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Select the token with highest probability.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The token ID with highest probability
        """
        # Handle empty logits tensor (no vocabulary)
        if logits.numel() == 0:
            print("Warning: Empty logits tensor, returning default token ID 0")
            return 0
            
        return torch.argmax(logits).item()


# SCORING METHODS


class TemperatureSampling(ScoringMethod):
    """Temperature-based sampling strategy.
    
    Adjusts the probability distribution using a temperature parameter,
    then samples from the distribution.
    
    Higher temperature (>1.0) makes the distribution more uniform (more random).
    Lower temperature (<1.0) makes the distribution more peaked (less random).
    """
    sampling_name = "temperature"
    
    def __init__(self, temperature: float = 1.0):
        """Initialize temperature sampling.
        
        Args:
            temperature: Temperature parameter (default: 1.0)
        """
        self.temperature = temperature
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Sample a token using temperature scaling.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The sampled token ID
        """
        # Handle empty logits tensor (no vocabulary)
        if logits.numel() == 0:
            print("Warning: Empty logits tensor, returning default token ID 0")
            return 0
            
        # Apply temperature
        scaled_logits = logits / max(self.temperature, 1e-8)  # Avoid division by zero
        
        # Convert to probabilities
        probs = F.softmax(scaled_logits, dim=-1)
        
        # Sample from the distribution
        try:
            next_token_id = torch.multinomial(probs, num_samples=1).item()
        except RuntimeError:
            # If probs are all zeros or NaNs, fall back to argmax
            print("Warning: Sampling failed, falling back to argmax")
            next_token_id = torch.argmax(logits).item()
            
        return next_token_id


class TopKSampling(ScoringMethod):
    """Top-K sampling strategy.
    
    Samples from the top K most likely tokens.
    """
    sampling_name = "top_k"
    
    def __init__(self, k: int = 50, temperature: float = 1.0):
        """Initialize Top-K sampling.
        
        Args:
            k: Number of top tokens to consider (default: 50)
            temperature: Optional temperature parameter (default: 1.0)
        """
        self.k = k
        self.temperature = temperature
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Sample a token using Top-K sampling.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The sampled token ID
        """
        # Handle empty logits tensor (no vocabulary)
        if logits.numel() == 0:
            print("Warning: Empty logits tensor, returning default token ID 0")
            return 0
            
        # Apply temperature
        scaled_logits = logits / max(self.temperature, 1e-8)
        
        # Get top-k logits and indices
        k = min(self.k, len(scaled_logits))
        if k == 0:
            return 0  # No tokens to sample from
            
        top_k_logits, top_k_indices = torch.topk(scaled_logits, k)
        
        # Convert to probabilities
        top_k_probs = F.softmax(top_k_logits, dim=-1)
        
        # Sample from the top-k distribution
        try:
            sampled_index = torch.multinomial(top_k_probs, num_samples=1).item()
            next_token_id = top_k_indices[sampled_index].item()
        except RuntimeError:
            # If probs are all zeros or NaNs, fall back to argmax
            print("Warning: Sampling failed, falling back to argmax")
            next_token_id = torch.argmax(logits).item()
            
        return next_token_id


class TopPSampling(ScoringMethod):
    """Top-P (Nucleus) sampling strategy.
    
    Samples from the smallest set of tokens whose cumulative probability
    exceeds the threshold P.
    """
    sampling_name = "top_p"
    
    def __init__(self, p: float = 0.9, temperature: float = 1.0):
        """Initialize Top-P sampling.
        
        Args:
            p: Probability threshold (default: 0.9)
            temperature: Optional temperature parameter (default: 1.0)
        """
        self.p = p
        self.temperature = temperature
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Sample a token using Top-P sampling.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The sampled token ID
        """
        # Handle empty logits tensor (no vocabulary)
        if logits.numel() == 0:
            print("Warning: Empty logits tensor, returning default token ID 0")
            return 0
            
        # Apply temperature
        scaled_logits = logits / max(self.temperature, 1e-8)
        
        # Convert to probabilities
        probs = F.softmax(scaled_logits, dim=-1)
        
        # Sort probabilities in descending order
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        
        # Compute cumulative probabilities
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        
        # Find indices where cumulative probability exceeds p
        nucleus_indices = cumulative_probs <= self.p
        
        # Include the first token that exceeds p if any tokens are selected
        if torch.sum(nucleus_indices) > 0:
            last_included = torch.nonzero(nucleus_indices)[-1].item()
            if last_included + 1 < len(nucleus_indices):
                nucleus_indices[last_included + 1] = True
        
        # Get the top-p tokens
        top_p_indices = sorted_indices[nucleus_indices]
        top_p_probs = sorted_probs[nucleus_indices]
        
        # Handle the case where no tokens are selected
        if len(top_p_indices) == 0:
            print("Warning: No tokens selected in top-p sampling, falling back to argmax")
            return torch.argmax(logits).item()
        
        # Renormalize probabilities
        top_p_probs = top_p_probs / top_p_probs.sum()
        
        # Sample from the top-p distribution
        try:
            sampled_index = torch.multinomial(top_p_probs, num_samples=1).item()
            next_token_id = top_p_indices[sampled_index].item()
        except RuntimeError:
            # If probs are all zeros or NaNs, fall back to argmax
            print("Warning: Sampling failed, falling back to argmax")
            next_token_id = torch.argmax(logits).item()
            
        return next_token_id



# STRATEGY: BEAM SEARCH


class BeamSearch(Decoder):
    """Beam Search strategy.
    
    Maintains multiple candidate sequences and selects the most promising ones.
    
    Note: This implementation is simplified and designed for the Pipeline class.
    It's a stateful sampler that needs to be reset between generation sessions.
    """
    sampling_name = "beam_search"
    
    def __init__(self, beam_width: int = 3, max_length: int = 50):
        """Initialize Beam Search.
        
        Args:
            beam_width: Number of beams to maintain (default: 3)
            max_length: Maximum sequence length (default: 50)
        """
        self.beam_width = beam_width
        self.max_length = max_length
        self.initialized = False
        self.finished_beams = []
        self.live_beams = []
        self.current_beam_index = 0
        self.current_token_index = 0
        self.model = None
        self.tokenizer = None
        
    def initialize(self, initial_ids: List[int], model=None, tokenizer=None):
        """Initialize beam search with starting sequence.
        
        Args:
            initial_ids: Initial token IDs (usually the prompt)
            model: The language model to use
            tokenizer: The tokenizer to use
        """
        self.initialized = True
        self.model = model
        self.tokenizer = tokenizer
        self.finished_beams = []
        self.live_beams = [(initial_ids, 0.0)]  # (sequence, score)
        self.current_beam_index = 0
        self.current_token_index = 0
        
    def reset(self):
        """Reset the beam search state."""
        self.initialized = False
        self.finished_beams = []
        self.live_beams = []
        self.current_beam_index = 0
        self.current_token_index = 0
        self.model = None
        self.tokenizer = None
        
    def is_finished(self):
        """Check if beam search is finished."""
        return len(self.live_beams) == 0
    
    def get_best_sequence(self):
        """Get the best finished sequence."""
        if not self.finished_beams:
            # If no finished beams, return the best live beam
            if self.live_beams:
                return self.live_beams[0][0]
            return []
            
        # Sort finished beams by score (normalized by length)
        sorted_beams = sorted(self.finished_beams, 
                             key=lambda x: x[1] / max(len(x[0]), 1), 
                             reverse=True)
        return sorted_beams[0][0]
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Perform one step of beam search.
        
        This is a simplified version for the Pipeline class.
        In practice, beam search would be implemented at a higher level.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The next token ID to add to the current sequence
        """
        # Handle empty logits tensor (no vocabulary)
        if logits.numel() == 0:
            print("Warning: Empty logits tensor, returning default token ID 0")
            return 0
            
        # For simple interface compatibility, just do greedy decoding
        return torch.argmax(logits).item()



# STRATEGY: CONTRASTIVE SEARCH


class ContrastiveSearch(Decoder):
    """Contrastive Search sampling strategy.
    
    Balances between model confidence and a degeneration penalty to avoid repetition.
    The algorithm selects tokens by maximizing:
        (1 - alpha) * log_prob(token) - alpha * max_similarity(token, previous_tokens)
    
    Where:
    - alpha controls the balance between model confidence and diversity
    - similarity is measured using cosine similarity between token embeddings
    """
    sampling_name = "contrastive"
    
    def __init__(self, alpha: float = 0.6, history_size: int = 20, embeddings: Optional[torch.Tensor] = None):
        """Initialize contrastive search.
        
        Args:
            alpha: Weight for the degeneration penalty (0-1)
                  Higher values encourage more diversity, lower values prioritize model confidence
            history_size: Number of previous tokens to consider for similarity calculation
            embeddings: Optional pre-computed token embeddings matrix of shape (vocab_size, embed_dim)
                       If None, will use one-hot encodings for tokens (less effective but works)
        """
        self.alpha = alpha
        self.history_size = history_size
        self.embeddings = embeddings
        # Keep track of previously generated tokens (their embeddings)
        self.generated_token_embeddings = []
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Sample a token using contrastive search.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The selected token ID
        """
        # Handle edge cases
        if logits.numel() == 0:
            print("Warning: Empty logits tensor, returning default token ID 0")
            return 0
        
        # Get vocabulary size
        vocab_size = logits.size(0)
        
        # Convert logits to probabilities (log_probs for numerical stability)
        log_probs = F.log_softmax(logits, dim=-1)
        
        # If we don't have any history yet, just do greedy sampling
        if len(self.generated_token_embeddings) == 0:
            next_token_id = torch.argmax(log_probs).item()
            self._update_history(next_token_id, vocab_size)
            return next_token_id
        
        # Get token scores based on log probabilities
        token_scores = log_probs.clone()
        
        # Apply a stronger diversity penalty
        diversity_scale = 2.0  # Amplify the diversity penalty
        
        # Calculate similarity penalty for each token
        for token_id in range(vocab_size):
            # Get token embedding
            token_embedding = self._get_token_embedding(token_id, vocab_size)
            
            # Calculate maximum similarity with previous tokens
            max_similarity = self._max_similarity(token_embedding)
            
            # Apply contrastive formula with stronger diversity penalty:
            # (1-alpha)*log_prob - alpha*diversity_scale*max_similarity
            token_scores[token_id] = (1 - self.alpha) * token_scores[token_id] - self.alpha * diversity_scale * max_similarity
        
        # Select the token with highest score
        next_token_id = torch.argmax(token_scores).item()
        
        # Update history with the new token
        self._update_history(next_token_id, vocab_size)
        
        return next_token_id
    
    def _max_similarity(self, token_embedding: torch.Tensor) -> float:
        """Calculate maximum similarity between a token and previously generated tokens.
        
        Args:
            token_embedding: Embedding of the token to compare
            
        Returns:
            float: Maximum similarity score
        """
        if not self.generated_token_embeddings:
            return 0.0
        
        # Stack all history embeddings
        history_embeddings = torch.stack(self.generated_token_embeddings)
        
        # Calculate cosine similarity
        similarities = F.cosine_similarity(token_embedding.unsqueeze(0), history_embeddings, dim=1)
        
        # Return maximum similarity
        return torch.max(similarities).item()
    
    def _get_token_embedding(self, token_id: int, vocab_size: int) -> torch.Tensor:
        """Get embedding for a token.
        
        Args:
            token_id: ID of the token
            vocab_size: Size of the vocabulary
            
        Returns:
            torch.Tensor: Token embedding
        """
        if self.embeddings is not None:
            # Use provided embeddings if available
            return self.embeddings[token_id]
        else:
            # Fall back to one-hot encoding
            one_hot = torch.zeros(vocab_size)
            one_hot[token_id] = 1.0
            return one_hot
    
    def _update_history(self, token_id: int, vocab_size: int):
        """Update history with a new token.
        
        Args:
            token_id: ID of the token to add to history
            vocab_size: Size of the vocabulary
        """
        # Get token embedding
        token_embedding = self._get_token_embedding(token_id, vocab_size)
        
        # Add to history
        self.generated_token_embeddings.append(token_embedding)
        
        # Limit history size
        if len(self.generated_token_embeddings) > self.history_size:
            self.generated_token_embeddings.pop(0)
    
    def reset(self):
        """Reset the history of generated tokens.
        
        This should be called between different generation sessions.
        """
        self.generated_token_embeddings = []



# BACKWARD COMPATIBILITY

# For backward compatibility, create an alias with the old name
class Sampling(Decoder):
    """Backward compatibility class - use Decoder.get() instead."""
    pass