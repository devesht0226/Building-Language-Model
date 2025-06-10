"""Pipeline implementations for various NLP tasks in the lm_system package.

This module provides different pipeline classes for working with language models:
1. TextGenerationPipeline - For generating text from a prompt

Usage examples:
>>> from lm_system.pipeline import TextGenerationPipeline
>>> from lm_system.models import Model
>>> model = Model.from_pretrained("ngram-2-scientific")
>>> pipeline = TextGenerationPipeline(model)
>>> text = pipeline("The cat", max_length=10)

Category-based usage:
>>> # Users can choose by category + strategy
>>> text = pipeline("Hello", category="sampling", strategy="greedy")
>>> text = pipeline("Hello", category="scoring", strategy="temperature", temperature=0.8)
>>> text = pipeline("Hello", category="scoring", strategy="top_k", top_k=40)
>>> text = pipeline("Hello", category="beam_search", strategy="beam_search", num_beams=3)
>>> text = pipeline("Hello", category="contrastive", strategy="contrastive", alpha=0.6)
>>> text = pipeline("Hello", category="hybrid", strategy="adaptive_greedy_contrastive", 
...                 repetition_window=8, repetition_threshold=2)

Discovery methods:
>>> categories = TextGenerationPipeline.get_available_categories()
>>> strategies = TextGenerationPipeline.get_available_strategies("scoring")
"""

from typing import List, Dict, Any, Optional, Union
import torch
import json
from pathlib import Path

from lm_system.models.model import Model
from lm_system.tokenizer import Tokenizer
from lm_system.preprocessor import Preprocessor
from lm_system.decoding.decoding import Decoder, GreedySampling, TopKSampling, TopPSampling, BeamSearch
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
    
    def __init__(self, model: Model):
        """Initialize the pipeline with a model.
        
        :param model: A language model instance that knows its tokenizer
        :type model: Model
        """
        self.model = model
    
    def __call__(self, *args, **kwargs):
        """Execute the pipeline.
        
        This method should be implemented by subclasses.
        
        :raises NotImplementedError: If the subclass does not implement this method
        """
        raise NotImplementedError("Subclasses must implement __call__")


class TextGenerationPipeline(Pipeline):
    """Pipeline for text generation tasks.
    
    This pipeline takes a text prompt and generates additional text using the model.
    It handles tokenization and text generation in a single call with category-based
    decoding strategy selection.
    """
    
    def __call__(self, text: str, max_length: int = 20, temperature: float = 1.0, 
                top_k: Optional[int] = None, top_p: Optional[float] = None,
                category: str = "sampling", strategy: str = "greedy", 
                num_beams: Optional[int] = None, repetition_penalty: float = 1.0, 
                no_repeat_ngram_size: int = 0, early_stopping: bool = False, 
                alpha: float = 0.6, history_size: int = 20,
                # Hybrid strategy parameters
                repetition_window: int = 8, repetition_threshold: int = 2,
                contrastive_duration: int = 5, return_patience: int = 3,
                embeddings: Optional[torch.Tensor] = None,
                # Backward compatibility
                sampling: Optional[str] = None, **kwargs) -> str:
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
        :param category: Decoding category ('sampling', 'scoring', 'beam_search', 'contrastive', 'hybrid')
        :type category: str
        :param strategy: Strategy within the category 
                        - sampling: 'greedy'
                        - scoring: 'temperature', 'top_k', 'top_p'  
                        - beam_search: 'beam_search'
                        - contrastive: 'contrastive'
                        - hybrid: 'adaptive_greedy_contrastive'
        :type strategy: str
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
        :param repetition_window: How far back to look for repetition in adaptive strategy (default: 8)
        :type repetition_window: int
        :param repetition_threshold: How many repeats trigger switch to contrastive in adaptive strategy (default: 2)
        :type repetition_threshold: int
        :param contrastive_duration: Minimum tokens to stay in contrastive mode in adaptive strategy (default: 5)
        :type contrastive_duration: int
        :param return_patience: Tokens without repetition before returning to greedy in adaptive strategy (default: 3)
        :type return_patience: int
        :param embeddings: Optional pre-computed token embeddings for contrastive/hybrid strategies
        :type embeddings: Optional[torch.Tensor]
        :param sampling: [DEPRECATED] Use category + strategy instead. For backward compatibility only.
        :type sampling: Optional[str]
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
                'category': category,
                'strategy': strategy,
                'num_beams': num_beams,
                'repetition_penalty': repetition_penalty,
                'no_repeat_ngram_size': no_repeat_ngram_size,
                'early_stopping': early_stopping,
                'alpha': alpha,
                'history_size': history_size,
                'repetition_window': repetition_window,
                'repetition_threshold': repetition_threshold,
                'contrastive_duration': contrastive_duration,
                'return_patience': return_patience,
                'embeddings': embeddings
            }
            return self.model.generate(text, **generation_config)
        
        # Handle backward compatibility
        if sampling is not None:
            # Map old sampling parameter to new category + strategy
            category, strategy = self._map_legacy_sampling(sampling)
        
        # Validate category and strategy combination
        self._validate_category_strategy(category, strategy)
        
        # Fallback implementation for models without built-in generation
        logger.info(f"Using fallback text generation with {max_length} tokens, category='{category}', strategy='{strategy}'")
        
        # Tokenize the prompt without special tokens (consistent with training)
        tokenized = self.model.tokenizer(text, add_special_tokens=False)
        tokens = tokenized["input_ids"][0].tolist()  # Convert to list of integers
        
        # No special tokens added - use the prompt tokens directly
        # This ensures training-inference consistency since models were trained without [START]/[END]
        original_length = len(tokens)
        input_tensor = None
        
        # Track generated tokens to apply repetition penalty if needed
        generated_token_history = []
        
        # Initialize appropriate sampler based on category and strategy
        sampler = self._get_sampler(category, strategy, temperature, top_k, top_p, 
                                  num_beams, max_length, alpha, history_size, 
                                  repetition_window, repetition_threshold, 
                                  contrastive_duration, return_patience, embeddings, **kwargs)
        
        # Handle beam search separately (it needs special initialization)
        if category == "beam_search" and strategy == "beam_search":
            sampler.initialize(tokens, model=self.model, tokenizer=None)
            return self._generate_with_beam_search(sampler, tokens, max_length, early_stopping)
        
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
            end_token_id = self.model.tokenizer.token_to_id.get("[END]", -1)
            if (hasattr(self.model, 'eos_token_id') and next_token_id == self.model.eos_token_id) or \
               (end_token_id != -1 and next_token_id == end_token_id):
                break
        
        # Reset sampler state if it has a reset method (for stateful samplers)
        if hasattr(sampler, 'reset'):
            sampler.reset()
        
        # Decode the full sequence - tokenizer decode method can handle list of token IDs directly
        return self.model.tokenizer.decode(tokens)
    
    def _map_legacy_sampling(self, sampling: str) -> tuple:
        """Map legacy sampling parameter to new category + strategy.
        
        :param sampling: Legacy sampling parameter
        :type sampling: str
        :return: Tuple of (category, strategy)
        :rtype: tuple
        """
        legacy_mapping = {
            "greedy": ("sampling", "greedy"),
            "temperature": ("scoring", "temperature"), 
            "top_k": ("scoring", "top_k"),
            "top_p": ("scoring", "top_p"),
            "beam_search": ("beam_search", "beam_search"),
            "contrastive": ("contrastive", "contrastive"),
            "adaptive": ("hybrid", "adaptive_greedy_contrastive")  # New mapping
        }
        
        if sampling in legacy_mapping:
            return legacy_mapping[sampling]
        else:
            logger.warning(f"Unknown legacy sampling method '{sampling}', defaulting to greedy")
            return ("sampling", "greedy")
    
    def _validate_category_strategy(self, category: str, strategy: str):
        """Validate that the category and strategy combination is valid.
        
        :param category: Selected category
        :type category: str  
        :param strategy: Selected strategy
        :type strategy: str
        :raises ValueError: If combination is invalid
        """
        valid_combinations = {
            "sampling": ["greedy"],
            "scoring": ["temperature", "top_k", "top_p"],
            "beam_search": ["beam_search"], 
            "contrastive": ["contrastive"],
            "hybrid": ["adaptive_greedy_contrastive"]  # New category
        }
        
        if category not in valid_combinations:
            raise ValueError(f"Invalid category '{category}'. Valid categories: {list(valid_combinations.keys())}")
        
        if strategy not in valid_combinations[category]:
            raise ValueError(f"Invalid strategy '{strategy}' for category '{category}'. Valid strategies: {valid_combinations[category]}")
    
    def _get_sampler(self, category: str, strategy: str, temperature: float = 1.0,
                    top_k: Optional[int] = None, top_p: Optional[float] = None,
                    num_beams: Optional[int] = None, max_length: int = 50,
                    alpha: float = 0.6, history_size: int = 20,
                    repetition_window: int = 8, repetition_threshold: int = 2,
                    contrastive_duration: int = 5, return_patience: int = 3,
                    embeddings: Optional[torch.Tensor] = None, **kwargs):
        """Get the appropriate sampler based on category and strategy.
        
        :param category: Decoding category
        :type category: str
        :param strategy: Strategy within category  
        :type strategy: str
        :param temperature: Temperature parameter
        :type temperature: float
        :param top_k: Top-k parameter
        :type top_k: Optional[int]
        :param top_p: Top-p parameter
        :type top_p: Optional[float]
        :param num_beams: Number of beams
        :type num_beams: Optional[int]
        :param max_length: Maximum length
        :type max_length: int
        :param alpha: Alpha parameter for contrastive search
        :type alpha: float
        :param history_size: History size for contrastive search
        :type history_size: int
        :param repetition_window: How far back to look for repetition in adaptive strategy
        :type repetition_window: int
        :param repetition_threshold: How many repeats trigger switch to contrastive in adaptive strategy
        :type repetition_threshold: int
        :param contrastive_duration: Minimum tokens to stay in contrastive mode in adaptive strategy
        :type contrastive_duration: int
        :param return_patience: Tokens without repetition before returning to greedy in adaptive strategy
        :type return_patience: int
        :param embeddings: Optional pre-computed token embeddings
        :type embeddings: Optional[torch.Tensor]
        :return: Configured sampler instance
        """
        if category == "sampling":
            if strategy == "greedy":
                return GreedySampling()
                
        elif category == "scoring":
            if strategy == "temperature":
                return Decoder.get("temperature", temperature=temperature)
            elif strategy == "top_k":
                if top_k is None:
                    top_k = 50  # Default value
                return TopKSampling(k=top_k, temperature=temperature)
            elif strategy == "top_p":
                if top_p is None:
                    top_p = 0.9  # Default value
                return TopPSampling(p=top_p, temperature=temperature)
                
        elif category == "beam_search":
            if strategy == "beam_search":
                if num_beams is None:
                    num_beams = 3  # Default value
                return BeamSearch(beam_width=num_beams, max_length=max_length)
                
        elif category == "contrastive":
            if strategy == "contrastive":
                from lm_system.decoding.decoding import ContrastiveSearch
                return ContrastiveSearch(alpha=alpha, history_size=history_size, embeddings=embeddings)
        
        elif category == "hybrid":
            if strategy == "adaptive_greedy_contrastive":
                from lm_system.decoding.decoding import AdaptiveGreedyContrastive
                return AdaptiveGreedyContrastive(
                    repetition_window=repetition_window,
                    repetition_threshold=repetition_threshold,
                    contrastive_duration=contrastive_duration,
                    return_patience=return_patience,
                    alpha=alpha,
                    history_size=history_size,
                    embeddings=embeddings
                )
        
        # Fallback to greedy if nothing matches
        logger.warning(f"No sampler found for category='{category}', strategy='{strategy}'. Using greedy.")
        return GreedySampling()
    
    @staticmethod
    def get_available_categories():
        """Get list of available decoding categories.
        
        :return: List of available categories
        :rtype: List[str]
        """
        return ["sampling", "scoring", "beam_search", "contrastive", "hybrid"]
    
    @staticmethod  
    def get_available_strategies(category: str):
        """Get list of available strategies for a given category.
        
        :param category: Category name
        :type category: str
        :return: List of available strategies for the category
        :rtype: List[str]
        :raises ValueError: If category is invalid
        """
        strategies = {
            "sampling": ["greedy"],
            "scoring": ["temperature", "top_k", "top_p"],
            "beam_search": ["beam_search"],
            "contrastive": ["contrastive"],
            "hybrid": ["adaptive_greedy_contrastive"]
        }
        
        if category not in strategies:
            raise ValueError(f"Invalid category '{category}'. Valid categories: {list(strategies.keys())}")
        
        return strategies[category]
    
    def _prevent_ngram_repetition(self, tokens: List[int], logits: torch.Tensor, n: int):
        """Prevent repeating n-grams by setting their probabilities to -inf.
        
        :param tokens: List of current tokens
        :type tokens: List[int]
        :param logits: Logits tensor to modify
        :type logits: torch.Tensor
        :param n: Size of n-grams to prevent
        :type n: int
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
        :type beam_search: BeamSearch
        :param initial_tokens: Initial token sequence
        :type initial_tokens: List[int]
        :param max_length: Maximum generation length
        :type max_length: int
        :param early_stopping: Whether to stop when all beams are finished
        :type early_stopping: bool
        :return: Generated text
        :rtype: str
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
        return self.model.tokenizer.decode(best_sequence)


if __name__ == "__main__":
    pass