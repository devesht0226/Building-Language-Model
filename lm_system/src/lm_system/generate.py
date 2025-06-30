"""Pipeline implementations for various NLP tasks in the lm_system package.

This module provides different pipeline classes for working with language models:
1. TextGenerationPipeline - For generating text from a prompt

Usage examples:
>>> from lm_system.pipeline import TextGenerationPipeline
>>> from lm_system.models import Model
>>> pipeline = TextGenerationPipeline("ngram-2-scientific")
>>> text = pipeline("The cat", GenerationConfig(max_length=10))

Category-based usage:
>>> # Users can choose by category + strategy
>>> text = pipeline("Hello", category="sampling", strategy="greedy")
>>> text = pipeline("Hello", generationConfig=GenerationConfig(temperature=0.8), category="scoring", strategy="temperature")
>>> text = pipeline("Hello", generationConfig=GenerationConfig(k=40), category="scoring", strategy="k")
>>> text = pipeline("Hello", generationConfig=GenerationConfig(num_beams=3), category="beam_search")
>>> text = pipeline("Hello", generationConfig=GenerationConfig(alpha=0.6), category="contrastive", strategy="contrastive")
>>> text = pipeline("Hello", generationConfig=GenerationConfig(repetition_window=8, repetition_threshold=2), category="hybrid", strategy="adaptive_greedy_contrastive")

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
from lm_system.decoding import (
    Decoder, 
    GenerationConfig,
    ScoringMethod,
    GreedySampling, 
    AncestralSampling, 
    BeamSearch, 
    ContrastiveSearch, 
    AdaptiveGreedyContrastive
    ) 
import lm_system.settings as cfg
from lm_system.settings import get_logger


# Use centralized logging
logger = get_logger(__name__)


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
        self.preprocessor = Preprocessor.get("input")
    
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
        # # Validate category and strategy combination
        # self._validate_category_strategy(category, strategy)
        
        # # Fallback implementation for models without built-in generation
        # logger.info(f"Using fallback text generation with {generation_config.max_length} tokens, category='{category}', strategy='{strategy}'")
        prompt = self.preprocessor(prompt)

        # Tokenize the prompt without special tokens (consistent with training)
        tokenized_text = self.model.tokenizer(prompt, add_special_tokens=False)
        logger.info(tokenized_text)
        # TODO Textbook says we alwyas start and end with one of these special tokens. 
        # No special tokens added - use the prompt tokens directly
        # This ensures training-inference consistency since models were trained without [START]/[END]
        prompt_length = len(tokenized_text['input_ids'][0])

        if generation_config.sampling == 'beam_search':
            sampler = BeamSearch(
                model=self.model, 
                generation_config=generation_config)
        elif generation_config.sampling == 'contrastive':
            sampler = ContrastiveSearch(
                alpha=generation_config.alpha, 
                history_size=generation_config.history_size, 
                embeddings=embeddings)
        elif generation_config.sampling == 'hybrid':
            sampler = AdaptiveGreedyContrastive(
                repetition_window=generation_config.repetition_window,
                repetition_threshold=generation_config.repetition_threshold,
                contrastive_duration=generation_config.contrastive_duration,
                return_patience=generation_config.return_patience,
                alpha=generation_config.alpha,
                history_size=generation_config.history_size,
                embeddings=embeddings
            )
        elif generation_config.sampling == 'ancestral':
            sampler = AncestralSampling(
                model=self.model, 
                generation_config=generation_config)
        else:
            sampler = GreedySampling(
                model=self.model, 
                generation_config=generation_config)
        
        output = sampler(tokenized_text)
        logger.info(f"OUTPUT: {output}")
        return self.model.tokenizer.decode(output)

    # TODO: check if this has a positive effect -> move to decoding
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
    

if __name__ == "__main__":
    pass
    # pipeline = TextGenerationPipeline("ngram-2-harry-potter-whitespace-stupid_backoff-11844")
    # text = pipeline("The cat was", GenerationConfig(
    #     max_length=10,
    #     num_beams=2,
    #     sampling='beam_search'))
    # print(text)
