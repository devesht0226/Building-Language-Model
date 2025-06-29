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
from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any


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
        all_decoder_classes = []
        all_decoder_classes.extend(SamplingMethod.__subclasses__())
        all_decoder_classes.extend(ScoringMethod.__subclasses__())
        all_decoder_classes.extend([BeamSearch, ContrastiveSearch, AdaptiveGreedyContrastive])

        for decoder_class in all_decoder_classes:
            if hasattr(decoder_class, 'name') and method_name == decoder_class.name:
                return decoder_class(**kwargs)
        raise ValueError(f"No registered decoding strategy with name '{method_name}'")
    
    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """Get all available decoding strategies.
        
        Returns:
            List of dictionaries with strategy names and descriptions
        """
        return {
            "strategies": SamplingMethod.available(),
            "scoring": ScoringMethod.available(),
        }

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
    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """Get all available sampling methods.

        Returns:
            List of dictionaries with sampling method names and descriptions
        """
        return [
            {"name": subclass.name, "description": subclass.__doc__, 'parameters': subclass.parameters}
            for subclass in cls.__subclasses__()
        ]


class ScoringMethod(Decoder):
    """Base class for scoring strategies."""
    @classmethod
    def available(cls) -> List[Dict[str, Any]]:
        """Get all available sampling methods.

        Returns:
            List of dictionaries with sampling method names and descriptions
        """
        return [
            {"name": subclass.name, "description": subclass.__doc__, 'parameters': subclass.parameters}
            for subclass in cls.__subclasses__()
        ]


# SAMPLING METHODS
class GreedySampling(SamplingMethod):
    """Greedy sampling strategy.
    
    Always selects the token with highest probability.
    """
    name = "greedy"
    parameters = {}
    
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
    name = "temperature"
    parameters = [
        {"name": "max_length", "default": 20, "min": 10, "max": 200},  # TODO this is just hacked in for lack of a better place
        {"name": "temperature", "default": 1, "min": 0, "max": 3},
        ]
    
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
    name = "top_k"
    parameters = [
        {"name": "k", "default": 200, "min": 0, "max": 200},
        ]
    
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
    name = "top_p"
    parameters = [
        {"name": "p", "default": 1, "min": 0, "max": 1},
        ]
    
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
class BeamSearch(SamplingMethod):
    """Beam Search strategy.
    
    Maintains multiple candidate sequences and selects the most promising ones.
    
    Note: This implementation is simplified and designed for the Pipeline class.
    It's a stateful sampler that needs to be reset between generation sessions.
    """
    name = "beam_search"
    parameters = [
        {"name": "beam_width", "default": 2, "min": 2, "max": 10},
        {"name": "max_length", "default": 1, "min": 1, "max": 100},
        ]
    
    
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
class ContrastiveSearch(SamplingMethod):
    """Contrastive Search sampling strategy.
    
    Balances between model confidence and a degeneration penalty to avoid repetition.
    The algorithm selects tokens by maximizing:
        (1 - alpha) * log_prob(token) - alpha * max_similarity(token, previous_tokens)
    
    Where:
    - alpha controls the balance between model confidence and diversity
    - similarity is measured using cosine similarity between token embeddings
    """
    name = "contrastive"
    parameters = [
        {"name": "alpha", "default": 0, "min": 0, "max": 1},
        {"name": "history_size", "default": 20, "min": 0, "max": 100},
        ]
    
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

# STRATEGY: ADAPTIVE GREEDY-CONTRASTIVE
class AdaptiveGreedyContrastive(Decoder):
    """Adaptive Greedy-Contrastive strategy.
    
    Intelligently switches between greedy and contrastive search based on repetition detection.
    
    Algorithm:
    1. Start with greedy decoding for coherent text
    2. Monitor recent tokens for repetition patterns
    3. Switch to contrastive search when repetition detected
    4. Return to greedy when diversity is restored
    
    This combines the coherence of greedy decoding with the diversity of contrastive search.
    """
    name = "adaptive_greedy_contrastive"
    parameters = [
        {"name": "alpha", "default": 0, "min": 0, "max": 1},
        {"name": "history_size", "default": 20, "min": 0, "max": 100},
        {"name": 'repetition_window', "default": 8, "min": 1, "max": 10},
        {"name": 'repetition_threshold', "default": 2, "min": 1, "max": 10},
        {"name": 'contrastive_duration', "default": 5, "min": 1, "max": 10},
        {"name": 'return_patience', "default": 3, "min": 1, "max": 10},
        ]

    def __init__(self, 
                 repetition_window: int = 8,
                 repetition_threshold: int = 2, 
                 contrastive_duration: int = 5,
                 return_patience: int = 3,
                 alpha: float = 0.6,
                 history_size: int = 20,
                 embeddings: Optional[torch.Tensor] = None):
        """Initialize adaptive greedy-contrastive search.
        
        Args:
            repetition_window: How far back to look for repetition (default: 8)
            repetition_threshold: How many repeats trigger switch to contrastive (default: 2)
            contrastive_duration: Minimum tokens to stay in contrastive mode (default: 5)
            return_patience: Tokens without repetition before returning to greedy (default: 3)
            alpha: Weight for the degeneration penalty in contrastive search (default: 0.6)
            history_size: Number of previous tokens for similarity calculation (default: 20)
            embeddings: Optional pre-computed token embeddings for contrastive search
        """
        self.repetition_window = repetition_window
        self.repetition_threshold = repetition_threshold
        self.contrastive_duration = contrastive_duration
        self.return_patience = return_patience
        self.alpha = alpha
        self.history_size = history_size
        self.embeddings = embeddings
        
        # State tracking
        self.generated_tokens = []  # History of all generated tokens
        self.current_mode = "greedy"  # Current strategy: "greedy" or "contrastive"
        self.contrastive_tokens_count = 0  # How long we've been in contrastive mode
        self.tokens_since_last_repetition = 0  # Tokens generated since last detected repetition
        
        # Initialize sub-strategies
        self.greedy_sampler = GreedySampling()
        self.contrastive_sampler = ContrastiveSearch(
            alpha=self.alpha, 
            history_size=self.history_size, 
            embeddings=self.embeddings
        )
    
    def __call__(self, logits: torch.Tensor) -> int:
        """Sample a token using adaptive greedy-contrastive search.
        
        Args:
            logits: Tensor of shape (vocab_size,) containing token logits/scores
            
        Returns:
            int: The selected token ID
        """
        # Handle edge cases
        if logits.numel() == 0:
            print("Warning: Empty logits tensor, returning default token ID 0")
            return 0
        
        # Apply the selected strategy
        if self.current_mode == "greedy":
            next_token_id = self.greedy_sampler(logits)
        else:  # contrastive mode
            next_token_id = self.contrastive_sampler(logits)
            self.contrastive_tokens_count += 1
        
        # Update history and state AFTER generating the token
        self._update_history(next_token_id)
        
        # Now check if we should change strategy for the NEXT token
        self._update_strategy()
        
        return next_token_id
    
    def _update_strategy(self):
        """Decide which strategy to use based on current state and repetition detection."""
        
        if self.current_mode == "greedy":
            # Currently in greedy mode - check if we should switch to contrastive
            if self._detect_repetition():
                print(f"Repetition detected! Switching to contrastive mode.")
                self.current_mode = "contrastive"
                self.contrastive_tokens_count = 0
                self.tokens_since_last_repetition = 0
        
        else:  # Currently in contrastive mode
            # Check if we should return to greedy
            if self._should_return_to_greedy():
                print(f"Returning to greedy mode after {self.contrastive_tokens_count} contrastive tokens.")
                self.current_mode = "greedy"
                self.contrastive_tokens_count = 0
    
    def _detect_repetition(self) -> bool:
        """Detect repetition patterns in recently generated tokens.
        
        Returns:
            bool: True if repetition is detected, False otherwise
        """
        # Need enough tokens to detect repetition
        if len(self.generated_tokens) < 2:
            return False
        
        # Look at recent tokens within the repetition window
        recent_tokens = self.generated_tokens[-self.repetition_window:]
        
        # Count occurrences of the most recent token in the window
        last_token = self.generated_tokens[-1]
        repetition_count = recent_tokens.count(last_token)
        
        # Trigger switch if repetition threshold exceeded
        if repetition_count >= self.repetition_threshold:
            return True
        
        # Also check for simple alternating patterns (A-B-A-B)
        if len(self.generated_tokens) >= 4:
            # Check for A-B-A-B pattern in the full history (not just recent window)
            if (self.generated_tokens[-1] == self.generated_tokens[-3] and 
                self.generated_tokens[-2] == self.generated_tokens[-4] and
                self.generated_tokens[-1] != self.generated_tokens[-2]):
                return True
        
        return False
    
    def _should_return_to_greedy(self) -> bool:
        """Check if we should return to greedy mode from contrastive.
        
        Returns:
            bool: True if should return to greedy, False otherwise
        """
        # Must stay in contrastive mode for minimum duration
        if self.contrastive_tokens_count < self.contrastive_duration:
            return False
        
        # Return if we've gone long enough without repetition
        if self.tokens_since_last_repetition >= self.return_patience:
            return True
        
        return False
    
    def _update_history(self, token_id: int):
        """Update the token history and repetition tracking.
        
        Args:
            token_id: The token ID that was just generated
        """
        # Add to history
        self.generated_tokens.append(token_id)
        
        # Check if this token creates repetition
        if len(self.generated_tokens) >= 2:
            recent_window = self.generated_tokens[-self.repetition_window:]
            if recent_window.count(token_id) >= 2:
                self.tokens_since_last_repetition = 0
            else:
                self.tokens_since_last_repetition += 1
        else:
            self.tokens_since_last_repetition += 1
        
        # Limit history size to prevent memory issues - but use a much larger limit
        max_history = max(self.repetition_window * 10, 200)  # Increased from 50 to 200
        if len(self.generated_tokens) > max_history:
            # Keep the most recent tokens
            tokens_to_keep = max_history - 50  # Keep a buffer
            self.generated_tokens = self.generated_tokens[-tokens_to_keep:]
    
    def reset(self):
        """Reset the strategy state for a new generation session."""
        self.generated_tokens = []
        self.current_mode = "greedy"
        self.contrastive_tokens_count = 0
        self.tokens_since_last_repetition = 0
        
        # Reset sub-strategies
        if hasattr(self.contrastive_sampler, 'reset'):
            self.contrastive_sampler.reset()
    
    def get_current_mode(self) -> str:
        """Get the current active strategy mode.
        
        Returns:
            str: Current mode ("greedy" or "contrastive")
        """
        return self.current_mode
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistics about the adaptive strategy performance.
        
        Returns:
            Dict[str, Any]: Statistics including mode switches, repetition detection, etc.
        """
        return {
            "current_mode": self.current_mode,
            "total_tokens_generated": len(self.generated_tokens),
            "contrastive_tokens_count": self.contrastive_tokens_count,
            "tokens_since_last_repetition": self.tokens_since_last_repetition,
            "recent_tokens": self.generated_tokens[-10:] if self.generated_tokens else []
        }
