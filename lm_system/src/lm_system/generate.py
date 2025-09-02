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

from typing import List, Dict, Any, Optional, Union, AsyncGenerator
import torch
import asyncio

from lm_system.models.model import Model
from lm_system.preprocessor import Preprocessor
from lm_system.decoding import (
    GenerationConfig,
    DecodingHistory,
    GreedySampling, 
    AncestralSampling, 
    BeamSearch, 
    ContrastiveSearch, 
    AdaptiveGreedyContrastive,
    ScoringMethod
    ) 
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
        prompt = self.preprocessor(prompt)

        # Tokenize the prompt without special tokens (consistent with training)
        logger.info(prompt)
        tokenized_text = self.model.tokenizer(prompt, add_special_tokens=False)
        history = DecodingHistory(encodings=tokenized_text)

        # TODO Textbook says we alwyas start and end with one of these special tokens. 
        # No special tokens added - use the prompt tokens directly
        # This ensures training-inference consistency since models were trained without [START]/[END]
        # prompt_length = len(tokenized_text['input_ids'][0])

        # Get smoothing parameters from generation config if available
        smoothing_method = getattr(generation_config, 'smoothing_method', None)
        smoothing_params = getattr(generation_config, 'smoothing_params', {})

        if generation_config.strategy == 'beam_search':
            sampler = BeamSearch(
                model=self.model, 
                generation_config=generation_config)
        elif generation_config.strategy == 'contrastive':
            history.init_embeddings(self.model.tokenizer)
            sampler = ContrastiveSearch(
                model=self.model, 
                generation_config=generation_config)
        elif generation_config.strategy == 'hybrid':
            # TODO
            sampler = AdaptiveGreedyContrastive(
                repetition_window=generation_config.repetition_window,
                repetition_threshold=generation_config.repetition_threshold,
                contrastive_duration=generation_config.contrastive_duration,
                return_patience=generation_config.return_patience,
                alpha=generation_config.alpha,
                history_size=generation_config.history_size,
                embeddings=embeddings
            )
        elif generation_config.strategy == 'ancestral':
            logger.info("greedy sampling")
            sampler = AncestralSampling(
                model=self.model, 
                generation_config=generation_config)
        else:
            sampler = GreedySampling(
                model=self.model, 
                generation_config=generation_config,
                smoothing_method=smoothing_method,  # Pass smoothing method
                smoothing_params=smoothing_params   # Pass smoothing params
                )
        
        output: DecodingHistory = sampler(history)
        out_tokens = self.model.tokenizer.decode(output.encodings["input_ids"][0])
        # logger.info(f"OUTPUT: {output}")
        return " ".join(out_tokens)
        
    async def generate_tokens(self, 
                       prompt: str, 
                       generation_config: GenerationConfig,
                       embeddings: Optional[torch.Tensor] = None) -> AsyncGenerator[str, None]:
        """Generate text token by token based on the provided prompt.
        
        This is an async generator that yields tokens as they are generated.
        
        :param prompt: The text prompt to continue from
        :param generation_config: Configuration for generation
        :param embeddings: Optional pre-computed token embeddings for contrastive/hybrid strategies
        :yield: Tokens one by one as they are generated
        """
        # First, generate the complete text using the standard method
        full_text = self(prompt, generation_config, embeddings)
        
        # Split the text into words for a more natural typing effect
        words = full_text.split()
        
        # Yield each word followed by a space
        for i, word in enumerate(words):
            # Add appropriate spacing and punctuation
            if i < len(words) - 1 and word[-1] not in ['.', ',', '!', '?', ';', ':', '"', "'", ')', ']', '}']:
                yield word + " "
            else:
                yield word
                
            # Add a small delay between words to simulate typing
            await asyncio.sleep(0.05)
    

if __name__ == "__main__":
    pass
    # pipeline = TextGenerationPipeline("ngram-2-harry-potter-whitespace-stupid_backoff-11844")
    # text = pipeline("The cat was", GenerationConfig(
    #     strategy='greedy'))
    # print(text)
    # text = pipeline("The cat was", 
    #                 GenerationConfig(alpha=0.1, strategy='contrastive'))
    # print(text)
