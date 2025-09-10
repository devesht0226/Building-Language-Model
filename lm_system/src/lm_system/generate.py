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
import time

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
from lm_system.timing import ModelTimer


# Use centralized logging
logger = get_logger(__name__)


class TextGenerationPipeline():
    """Pipeline for text generation tasks with performance timing.
    
    This pipeline takes a text prompt and generates additional text using the model.
    It handles tokenization and text generation in a single call with category-based
    decoding strategy selection, and can measure performance of different components.
    """
    def __init__(self, trained_model_name: str, enable_timing=True, save_timing_to_file=False):
        """Initialize the pipeline with a model and timing configuration.
        
        Args:
            trained_model_name: Name of the pretrained model to use
            enable_timing: Whether to enable performance timing
            save_timing_to_file: Whether to save timing data to JSON files
        """
        self.model = Model.from_pretrained(trained_model_name)
        self.preprocessor = Preprocessor.get("input")
        
        # Configure timing
        self.enable_timing = enable_timing
        
        # Defensive check: ensure model has a timer attribute
        if not hasattr(self.model, 'timer'):
            from lm_system.timing import ModelTimer
            self.model.timer = ModelTimer()
            
        # Configure model timer
        self.model.timer.save_to_file = save_timing_to_file
        self.model.timer.filename_prefix = f"model_{trained_model_name}"
        
        # Create pipeline timer
        self.timer = ModelTimer(
            save_to_file=save_timing_to_file,
            filename_prefix=f"pipeline_{trained_model_name}"
        )
    
    def __call__(self, 
                 prompt: str, 
                 generation_config: GenerationConfig,
                 embeddings: Optional[torch.Tensor] = None) -> str:
        """Generate text based on the provided prompt with performance timing.
        
        Args:
            prompt: The text prompt to continue from
            generation_config: Configuration for text generation
            embeddings: Optional pre-computed token embeddings for contrastive/hybrid strategies
            
        Returns:
            The generated text including the original prompt
        """
        if not self.enable_timing:
            # Skip timing if disabled
            return self._generate_without_timing(prompt, generation_config, embeddings)
        
        # Start overall timing
        self.timer.start("total_generation")
        
        # Preprocessing & tokenization
        self.timer.start("preprocessing")
        prompt = self.preprocessor(prompt)
        logger.info(prompt)
        tokenized_text = self.model.tokenizer(prompt, add_special_tokens=False)
        history = DecodingHistory(encodings=tokenized_text)
        self.timer.stop("preprocessing")

        # Get smoothing parameters from generation config if available
        smoothing_method = getattr(generation_config, 'smoothing_method', None)
        smoothing_params = getattr(generation_config, 'smoothing_params', {})
        
        # Setup sampler based on strategy
        self.timer.start("sampler_setup")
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
            logger.info("ancestral sampling")
            sampler = AncestralSampling(
                model=self.model, 
                generation_config=generation_config)
        else:
            sampler = GreedySampling(
                model=self.model, 
                generation_config=generation_config
            )
        self.timer.stop("sampler_setup")
        
        # Generate tokens
        self.timer.start("token_generation")
        output: DecodingHistory = sampler(history)
        self.timer.stop("token_generation")
        
        # Decode output
        self.timer.start("decoding")
        out_tokens = self.model.tokenizer.decode(output.encodings["input_ids"][0])
        final_text = " ".join(out_tokens)
        self.timer.stop("decoding")
        
        # Calculate total time and tokens generated
        total_time = self.timer.stop("total_generation")
        tokens_generated = len(output.encodings["input_ids"][0]) - len(tokenized_text["input_ids"][0])
        
        # Store tokens_generated for access by API endpoints
        self.tokens_generated = tokens_generated
        
        # Get model name
        model_name = getattr(self.model, "trained_model_name", type(self.model).__name__)
        
        # Log performance reports to console
        self.timer.log_report(
            model_name=model_name, 
            tokens_generated=tokens_generated
        )
        
        # Log model-specific report to console
        self.model.timer.log_report(
            model_name=model_name,
            tokens_generated=tokens_generated
        )
        
        # If file saving is enabled, save a combined report
        if self.timer.save_to_file:
            self.timer.save_combined_report(
                model_timer=self.model.timer,
                model_name=model_name
            )
        
        return final_text
    
    def _generate_without_timing(self, prompt: str, generation_config: GenerationConfig, embeddings: Optional[torch.Tensor] = None) -> str:
        """Original generation method without timing."""
        prompt = self.preprocessor(prompt)
        logger.info(prompt)
        tokenized_text = self.model.tokenizer(prompt, add_special_tokens=False)
        history = DecodingHistory(encodings=tokenized_text)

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
            logger.info("ancestral sampling")
            sampler = AncestralSampling(
                model=self.model, 
                generation_config=generation_config)
        else:
            sampler = GreedySampling(
                model=self.model, 
                generation_config=generation_config
            )
        
        output: DecodingHistory = sampler(history)
        out_tokens = self.model.tokenizer.decode(output.encodings["input_ids"][0])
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
