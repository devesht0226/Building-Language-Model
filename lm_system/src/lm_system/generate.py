"""Pipeline implementations for various NLP tasks in the lm_system package.

This module provides different pipeline classes for working with language models:
1. TextGenerationPipeline - For generating text from a prompt

Usage examples:
>>> from lm_system.pipeline import TextGenerationPipeline
>>> from lm_system.models import Model
>>> pipeline = TextGenerationPipeline("ngram-2-scientific")
>>> text = pipeline("The cat", generationConfig(max_length=10))

Category-based usage:
>>> # Users can choose by category + strategy
>>> text = pipeline("Hello", category="sampling", strategy="greedy")
>>> text = pipeline("Hello", generationConfig=generationConfig(temperature=0.8), category="scoring", strategy="temperature")
>>> text = pipeline("Hello", generationConfig=generationConfig(k=40), category="scoring", strategy="k")
>>> text = pipeline("Hello", generationConfig=generationConfig(num_beams=3), category="beam_search")
>>> text = pipeline("Hello", generationConfig=generationConfig(alpha=0.6), category="contrastive", strategy="contrastive")
>>> text = pipeline("Hello", generationConfig=generationConfig(repetition_window=8, repetition_threshold=2), category="hybrid", strategy="adaptive_greedy_contrastive")

Discovery methods:
>>> categories = TextGenerationPipeline.get_available_categories()
>>> strategies = TextGenerationPipeline.get_available_strategies("scoring")
"""

from typing import List, Dict, Any, Optional, Union
import torch
import json
from pathlib import Path
from pydantic import BaseModel

from lm_system.models.model import Model
from lm_system.tokenizer import Tokenizer
from lm_system.preprocessor import Preprocessor
from lm_system.decoding import (
    Decoder, 
    GreedySampling, 
    TopKSampling, 
    TopPSampling, 
    BeamSearch, 
    ContrastiveSearch, 
    AdaptiveGreedyContrastive
    ) 
import lm_system.settings as cfg
from lm_system.settings import get_logger

# Initialize preprocessor - updated to use "input" instead of "input_preprocessor"
PREPROCESSOR = Preprocessor.get("input")

# Use centralized logging
logger = get_logger(__name__)


class GenerationConfig(BaseModel):
    """Configuration model for text generation parameters.
    # TODO at some point, all viable I/O parameters should be managed via the pydantic models (instead of class variables)
    # TODO switch to using the sampling parameter from this class 
    # TODO use repetition penalty as scoring parameters
    :param max_length: Maximum number of new tokens to generate
    :param temperature: Controls randomness (1.0 = normal, <1.0 = more deterministic)
    :param k: Parameter for top-k sampling
    :param p: Parameter for nucleus sampling (top-p)
    :param sampling: Sampling strategy to use (Greedy, Ancestral, BeamSearch, AdaptiveGreedyContrastive?)
    :param num_beams: Number of beams for beam search
    :param repetition_penalty: Penalty for repeating tokens (1.0 = no penalty)
    :param no_repeat_ngram_size: Size of n-grams that should not repeat
    :param early_stopping: Whether to stop beam search early (for beam search only)
    :param alpha: Weight for the degeneration penalty in contrastive search (0-1)
    :param history_size: Number of previous tokens to consider for similarity in contrastive search
    :param repetition_window: How far back to look for repetition in adaptive strategy (default: 8)
    :param repetition_threshold: How many repeats trigger switch to contrastive in adaptive strategy (default: 2)
    :param contrastive_duration: Minimum tokens to stay in contrastive mode in adaptive strategy (default: 5)
    :param return_patience: Tokens without repetition before returning to greedy in adaptive strategy (default: 3)
    """
    max_length: int = 20
    temperature: float = 1.0
    k: int = 200
    p: float = 1
    sampling: str = "greedy"
    num_beams: int = 1
    repetition_penalty: float = 1.0
    no_repeat_ngram_size: Optional[int] = 0
    alpha: float = 0.6 
    history_size: int = 20
    repetition_window: int = 8
    epetition_threshold: int = 2
    contrastive_duration: int = 5 
    return_patience: int = 3
                

class TextGenerationPipeline():
    """Pipeline for text generation tasks.
    
    This pipeline takes a text prompt and generates additional text using the model.
    It handles tokenization and text generation in a single call with category-based
    decoding strategy selection.
    """
    def __init__(self, trained_model_name: str):
        """Initialize the pipeline with a model.
        
        :param model: A language model instance that knows its tokenizer
        :type model: Model
        """
        self.model = Model.from_pretrained(trained_model_name)
    
    def __call__(self, 
                 prompt: str, 
                 generation_config: GenerationConfig,
                 embeddings: Optional[torch.Tensor] = None,
                 category: str = "sampling", 
                 strategy: str = "greedy", 
                 **kwargs) -> str:
        """Generate text based on the provided prompt.
        
        :param text: The text prompt to continue from
        :param category: Decoding category ('sampling', 'scoring', 'beam_search', 'contrastive', 'hybrid')
        :param strategy: Strategy within the category 
                        - sampling: 'greedy'
                        - scoring: 'temperature', 'top_k', 'top_p'  
                        - beam_search: 'beam_search'
                        - contrastive: 'contrastive'
                        - hybrid: 'adaptive_greedy_contrastive'
        :param embeddings: Optional pre-computed token embeddings for contrastive/hybrid strategies
        :return: The generated text including the original prompt
        """ 
        # Validate category and strategy combination
        self._validate_category_strategy(category, strategy)
        
        # Fallback implementation for models without built-in generation
        logger.info(f"Using fallback text generation with {generation_config.max_length} tokens, category='{category}', strategy='{strategy}'")
        
        # Tokenize the prompt without special tokens (consistent with training)
        tokenized = self.model.tokenizer(prompt, add_special_tokens=False)
        tokens = tokenized["input_ids"][0].tolist()  # Convert to list of integers
        
        # No special tokens added - use the prompt tokens directly
        # This ensures training-inference consistency since models were trained without [START]/[END]
        original_length = len(tokens)
        input_tensor = None
        
        # Track generated tokens to apply repetition penalty if needed
        generated_token_history = []
        
        # Initialize appropriate sampler based on category and strategy
        sampler = self._get_sampler(
            category, 
            strategy, 
            generation_config, 
            embeddings, 
            **kwargs)
        
        # Handle beam search separately (it needs special initialization)
        if category == "beam_search" and strategy == "beam_search":
            sampler.initialize(tokens, model=self.model, tokenizer=None)
            return self._generate_with_beam_search(
                sampler, 
                tokens, 
                generation_config.max_length, 
                generation_config.early_stopping)
        
        # Generate tokens one by one
        for _ in range(generation_config.max_length):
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
            if (generation_config.repetition_penalty != 1.0 and 
                len(generated_token_history) > 0):
                for token_id in set(generated_token_history):
                    next_token_logits[token_id] /= generation_config.repetition_penalty
            
            # Apply n-gram repetition prevention if needed
            if generation_config.no_repeat_ngram_size > 0 and len(tokens) >= generation_config.no_repeat_ngram_size:
                self._prevent_ngram_repetition(tokens, next_token_logits, generation_config.no_repeat_ngram_size)
            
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
    
    def _get_sampler(self, 
                     category: str, 
                     strategy: str, 
                     generation_config: GenerationConfig,
                     embeddings: Optional[torch.Tensor] = None, 
                     **kwargs):
        """Get the appropriate sampler based on category and strategy.
        
        :param category: Decoding category
        :param strategy: Strategy within category  
        :param strategy: Strategy within category  
        :param generationConfig: BaseModel with generation parameters
        :param embeddings: Optional pre-computed token embeddings
        :return: Configured sampler instance
        """
        if category == "sampling":
            if strategy == "greedy":
                return GreedySampling()
                
        elif category == "scoring":
            if strategy == "temperature":
                return Decoder.get("temperature", temperature=generation_config.temperature)
            elif strategy == "k":
                return TopKSampling(k=generation_config.k, temperature=generation_config.temperature)
            elif strategy == "p":
                return TopPSampling(p=generation_config.p, temperature=generation_config.temperature)
                
        elif category == "beam_search":
            if strategy == "beam_search":
                return BeamSearch(beam_width=generation_config.num_beams, max_length=generation_config.max_length)
                
        elif category == "contrastive":
            if strategy == "contrastive":
                return ContrastiveSearch(
                    alpha=generation_config.alpha, 
                    history_size=generation_config.history_size, 
                    embeddings=embeddings)
        
        elif category == "hybrid":
            if strategy == "adaptive_greedy_contrastive":
                return AdaptiveGreedyContrastive(
                    repetition_window=generation_config.repetition_window,
                    repetition_threshold=generation_config.repetition_threshold,
                    contrastive_duration=generation_config.contrastive_duration,
                    return_patience=generation_config.return_patience,
                    alpha=generation_config.alpha,
                    history_size=generation_config.history_size,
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
            "scoring": ["temperature", "k", "p"],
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
