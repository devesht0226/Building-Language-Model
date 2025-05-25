"""Pipeline implementations for various NLP tasks in the lm_system package.

This module provides different pipeline classes for working with language models:
1. TextGenerationPipeline - For generating text from a prompt

Usage examples:
>>> from lm_system.pipeline import TextGenerationPipeline
>>> from lm_system.models import Model
>>> tokenizer = Tokenizer.from_pretrained("whitespace-scientific")
>>> model = Model.from_pretrained("ngram-2-scientific")
>>> pipeline = TextGenerationPipeline(model, tokenizer)
>>> text = pipeline("The cat", max_length=10)
"""

from typing import List, Dict, Any, Optional, Union
import torch
import json
from pathlib import Path

from lm_system.models.model import Model
from lm_system.tokenizer import Tokenizer
from lm_system.preprocessor import Preprocessor
from lm_system.decoding.sampling import Sampling, GreedySampling, TopKSampling, TopPSampling, BeamSearch
import lm_system.settings as cfg
from lm_system.settings import get_logger

# Initialize preprocessor - updated to use "input" instead of "input_preprocessor"
PREPROCESSOR = Preprocessor.get("input")

# Use centralized logging
logger = get_logger(__name__)


class Pipeline:
    """Base class for all NLP pipelines.
    
    This class defines the common interface for all pipeline implementations.
    Subclasses should implement the __call__ method to provide specific functionality.
    """
    
    def __init__(self, model: Model, tokenizer: Optional[Tokenizer] = None):
        """Initialize the pipeline with a model and optional tokenizer.
        
        :param model: A language model instance
        :type model: Model
        :param tokenizer: Optional tokenizer instance. If None, will use model's methods
        :type tokenizer: Optional[Tokenizer]
        """
        self.model = model
        self.tokenizer = tokenizer
    
    def __call__(self, *args, **kwargs):
        """Execute the pipeline.
        
        This method should be implemented by subclasses.
        
        :raises NotImplementedError: If the subclass does not implement this method
        """
        raise NotImplementedError("Subclasses must implement __call__")


class TextGenerationPipeline(Pipeline):
    """Pipeline for text generation tasks.
    
    This pipeline takes a text prompt and generates additional text using the model.
    It handles tokenization and text generation in a single call.
    """
    
    def _tokenize(self, text: str) -> List[int]:
        """Tokenize text using either the explicit tokenizer or model's method, returning token IDs."""
        if self.tokenizer is not None:
            tokens = self.tokenizer.tokenize(text)
            # Convert tokens (strings) to token IDs (ints)
            if hasattr(self.tokenizer, "token_to_id"):
                return [self.tokenizer.token_to_id.get(tok, self.tokenizer.token_to_id.get("[UNK]", 0)) for tok in tokens]
            else:
                raise ValueError("Tokenizer does not have a token_to_id mapping.")
        elif hasattr(self.model, 'tokenize'):
            return self.model.tokenize(text)
        else:
            raise ValueError("No tokenizer available. Provide a tokenizer or use a model with tokenize method.")
    
    def _decode(self, tokens: List[int]) -> str:
        """Decode tokens using either the explicit tokenizer or model's method.
        
        :param tokens: List of token IDs to decode
        :type tokens: List[int]
        :return: Decoded text
        :rtype: str
        :raises ValueError: If no decoding method is available
        """
        if self.tokenizer is not None:
            # Pass list of token IDs directly, not a BatchEncoding
            if hasattr(self.tokenizer, 'decode'):
                return self.tokenizer.decode(tokens)
            else:
                raise ValueError("Tokenizer does not have a decode method.")
        elif hasattr(self.model, 'decode'):
            return self.model.decode(tokens)
        else:
            raise ValueError("No decoder available. Provide a tokenizer or use a model with decode method.")
    
    def __call__(self, text: str, max_length: int = 20, temperature: float = 1.0, 
                top_k: Optional[int] = None, top_p: Optional[float] = None,
                sampling: str = "greedy", num_beams: Optional[int] = None,
                repetition_penalty: float = 1.0, no_repeat_ngram_size: int = 0,
                early_stopping: bool = False, alpha: float = 0.6, 
                history_size: int = 20, **kwargs) -> str:
        """Generate text based on the provided prompt.
        
        :param text: The text prompt to continue from
        :type text: str
        :param max_length: Maximum number of new tokens to generate
        :type max_length: int
        :param temperature: Controls randomness (1.0 = normal, <1.0 = more deterministic)
        :type temperature: float
        :param top_k: Parameter for top-k sampling
        :type top_k: Optional[int]
        :param top_p: Parameter for nucleus sampling (top-p)
        :type top_p: Optional[float]
        :param sampling: Sampling strategy to use ('greedy', 'top_k', 'top_p', 'beam_search', 'contrastive')
        :type sampling: str
        :param num_beams: Number of beams for beam search
        :type num_beams: Optional[int]
        :param repetition_penalty: Penalty for repeating tokens (1.0 = no penalty)
        :type repetition_penalty: float
        :param no_repeat_ngram_size: Size of n-grams that should not repeat
        :type no_repeat_ngram_size: int
        :param early_stopping: Whether to stop beam search early (for beam search only)
        :type early_stopping: bool
        :param alpha: Weight for the degeneration penalty in contrastive search (0-1)
        :type alpha: float
        :param history_size: Number of previous tokens to consider for similarity in contrastive search
        :type history_size: int
        :return: The generated text including the original prompt
        :rtype: str
        """
        # Check if model has built-in generation with all needed parameters
        if hasattr(self.model, 'generate'):
            generation_config = {
                'max_length': max_length,
                'temperature': temperature,
                'top_k': top_k,
                'top_p': top_p,
                'sampling': sampling,
                'num_beams': num_beams,
                'repetition_penalty': repetition_penalty,
                'no_repeat_ngram_size': no_repeat_ngram_size,
                'early_stopping': early_stopping,
                'alpha': alpha,
                'history_size': history_size,
                'tokenizer': self.tokenizer  # Pass tokenizer to model if it supports it
            }
            return self.model.generate(text, **generation_config)
        
        # Fallback implementation for models without built-in generation
        logger.info(f"Using fallback text generation with {max_length} tokens and {sampling} sampling")
        
        # Tokenize the prompt
        tokens = self._tokenize(text)
        original_length = len(tokens)
        input_tensor = None
        
        # Track generated tokens to apply repetition penalty if needed
        generated_token_history = []
        
        # Initialize appropriate sampler based on parameters
        if sampling == "greedy":
            sampler = GreedySampling()
        elif sampling == "top_k" and top_k is not None:
            sampler = TopKSampling(k=top_k, temperature=temperature)
        elif sampling == "top_p" and top_p is not None:
            sampler = TopPSampling(p=top_p, temperature=temperature)
        elif sampling == "beam_search" and num_beams is not None:
            sampler = BeamSearch(beam_width=num_beams, max_length=max_length)
            # Initialize beam search with current tokens and model
            sampler.initialize(tokens, model=self.model, tokenizer=self.tokenizer)
            return self._generate_with_beam_search(sampler, tokens, max_length, early_stopping)
        elif sampling == "contrastive":
            from lm_system.decoding.sampling import ContrastiveSearch
            # Try to load embeddings if available
            embeddings = kwargs.get('embeddings', None)
            sampler = ContrastiveSearch(alpha=alpha, history_size=history_size, embeddings=embeddings)
        else:
            # Default to temperature sampling
            sampler = Sampling.get("temperature", temperature=temperature)
        
        # Generate tokens one by one
        for _ in range(max_length):
            # Prepare input for model
            input_tensor = torch.tensor([tokens])
            
            # Get logits for next token
            with torch.no_grad():
                outputs = self.model(input_tensor)
            
            if len(outputs.shape) == 3:  # [batch, seq_len, vocab]
                next_token_logits = outputs[0, -1, :]
            else:  # [batch, vocab]
                next_token_logits = outputs[0, :]
            
            # Apply repetition penalty if needed
            if repetition_penalty != 1.0 and len(generated_token_history) > 0:
                for token_id in set(generated_token_history):
                    next_token_logits[token_id] /= repetition_penalty
            
            # Apply n-gram repetition prevention if needed
            if no_repeat_ngram_size > 0 and len(tokens) >= no_repeat_ngram_size:
                self._prevent_ngram_repetition(tokens, next_token_logits, no_repeat_ngram_size)
            
            # Sample next token
            next_token_id = sampler(next_token_logits)
            
            # Add to generated sequence
            tokens.append(next_token_id)
            generated_token_history.append(next_token_id)
            
            # Check for EOS token or other stopping criteria
            if hasattr(self.model, 'eos_token_id') and next_token_id == self.model.eos_token_id:
                break
            elif self.tokenizer is not None and hasattr(self.tokenizer, 'eos_token_id') and next_token_id == self.tokenizer.eos_token_id:
                break
        
        # Reset sampler state if it has a reset method (for stateful samplers)
        if hasattr(sampler, 'reset'):
            sampler.reset()
        
        # Decode the full sequence
        return self._decode(tokens)
    
    def _prevent_ngram_repetition(self, tokens: List[int], logits: torch.Tensor, n: int):
        """Prevent repeating n-grams by setting their probabilities to -inf.
        
        :param tokens: List of current tokens
        :param logits: Logits tensor to modify
        :param n: Size of n-grams to prevent
        """
        if len(tokens) < n:
            return
            
        # Get all n-grams from the token sequence
        current_ngrams = {}
        for i in range(len(tokens) - n + 1):
            ngram = tuple(tokens[i:i+n-1])
            if ngram in current_ngrams:
                current_ngrams[ngram].append(tokens[i+n-1])
            else:
                current_ngrams[ngram] = [tokens[i+n-1]]
                
        # Check if generating any token would create a repeating n-gram
        if len(tokens) >= n - 1:
            last_ngram = tuple(tokens[-(n-1):])
            if last_ngram in current_ngrams:
                for token_id in current_ngrams[last_ngram]:
                    logits[token_id] = float('-inf')
    
    def _generate_with_beam_search(self, beam_search, initial_tokens, max_length, early_stopping=False):
        """Helper method for beam search generation.
        
        :param beam_search: Initialized beam search sampler
        :param initial_tokens: Initial token sequence
        :param max_length: Maximum generation length
        :param early_stopping: Whether to stop when all beams are finished
        :return: Generated text
        """
        # First step is already done in the initialization
        
        # Continue until max length or until beam search is finished
        for _ in range(max_length):
            if beam_search.is_finished() and early_stopping:
                break
                
            # Generate next step
            next_token_id = beam_search()
            
            # If beam search returns None, it means it's finished
            if next_token_id is None:
                break
        
        # Get the best sequence
        best_sequence = beam_search.get_best_sequence()
        
        # Reset beam search state
        beam_search.reset()
        
        # Decode the best sequence
        return self._decode(best_sequence)


if __name__ == "__main__":
    pass