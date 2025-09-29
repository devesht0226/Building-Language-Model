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
        self.preprocessor = Preprocessor.get("unified")
        
        # Configure timing
        self.enable_timing = enable_timing
        
        # Defensive check: ensure model has a timer attribute
        if not hasattr(self.model, 'timer'):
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
        tokenized_text = self.model.tokenizer(prompt)
        history = DecodingHistory(encodings=tokenized_text)
        self.timer.stop("preprocessing")

        # Get smoothing parameters from generation config if available
        smoothing_method = getattr(generation_config, 'smoothing_method', None)
        smoothing_params = {}
        if smoothing_method:
            if smoothing_method == "laplace":
                smoothing_params = {"alpha": generation_config.smoothing_alpha}
            elif smoothing_method == "stupid_backoff":
                smoothing_params = {"lambda": generation_config.smoothing_lambda}
            elif smoothing_method == "good_turing":
                smoothing_params = {"threshold": generation_config.smoothing_threshold}
        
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
        tokenized_text = self.model.tokenizer(prompt)
        history = DecodingHistory(encodings=tokenized_text)

        # Get smoothing parameters from generation config if available
        smoothing_method = getattr(generation_config, 'smoothing_method', None)
        smoothing_params = {}
        if smoothing_method:
            if smoothing_method == "laplace":
                smoothing_params = {"alpha": generation_config.smoothing_alpha}
            elif smoothing_method == "stupid_backoff":
                smoothing_params = {"lambda": generation_config.smoothing_lambda}
            elif smoothing_method == "good_turing":
                smoothing_params = {"threshold": generation_config.smoothing_threshold}
                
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
        
        This is an async generator that yields tokens as they are generated in real-time.
        
        :param prompt: The text prompt to continue from
        :param generation_config: Configuration for generation
        :param embeddings: Optional pre-computed token embeddings for contrastive/hybrid strategies
        :yield: Tokens one by one as they are generated
        """
        # Check for beam search strategy first - use simulated streaming
        if generation_config.strategy == 'beam_search':
            # Use non-streaming approach for beam search
            full_text = self(prompt, generation_config, embeddings)
            
            # Stream the entire text character by character with 2ms delay
            for char in full_text:
                yield char
                await asyncio.sleep(0.002)  # 2ms delay
            
            return
        
        
        # Preprocessing & tokenization
        prompt = self.preprocessor(prompt)
        logger.info(prompt)
        tokenized_text = self.model.tokenizer(prompt)
        history = DecodingHistory(encodings=tokenized_text)
        
        # Setup sampler based on strategy
        if generation_config.strategy == 'contrastive':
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
        
        # Track the initial length to calculate generated tokens
        initial_length = history.encodings['input_ids'].shape[1]
        
        # Keep track of all tokens (prompt + generated) to handle spacing consistently
        # Start with prompt tokens to match non-streaming behavior
        prompt_tokens = self.model.tokenizer.decode(tokenized_text["input_ids"][0])
        tokens_generated_so_far = prompt_tokens.copy()
        
        # Yield the entire prompt first before starting token generation
        prompt_text = " ".join(tokens_generated_so_far)
        yield prompt_text
        previous_text = prompt_text
        
        # Generate tokens one by one
        for _ in range(generation_config.max_length):
            # Get logits for next token
            with torch.no_grad():
                # Check if this is an NGramModel that can use smoothing parameters
                if hasattr(self.model, 'smoothing_method'):
                    # Pass smoothing parameters from generation config to model
                    smoothing_method = getattr(generation_config, 'smoothing_method', None)
                    smoothing_params = getattr(generation_config, 'smoothing_params', {})
                    outputs = self.model(history.encodings['input_ids'], 
                                       smoothing_method=smoothing_method,
                                       smoothing_params=smoothing_params)
                else:
                    # For other models (FFNN, RNN, etc.) that don't use smoothing
                    outputs = self.model(history.encodings['input_ids'])

            # Handle different output formats
            if len(outputs.shape) == 3:  # [batch, seq_len, vocab]
                next_token_logits = outputs[0, -1, :]
            else:  # [batch, vocab]
                next_token_logits = outputs[0, :]

            scored_logits = ScoringMethod.score(
                next_token_logits, 
                generation_config=generation_config)
            
            # Sample next token
            next_token_id = sampler._next(scored_logits)
            history.add_token_id(next_token_id)
            
            # Decode the new token with safe access
            token_tensor = torch.tensor([next_token_id.item()])
            decoded_tokens = self.model.tokenizer.decode(token_tensor)
            new_token = decoded_tokens[0] if decoded_tokens else ""  # Safe access with default
            tokens_generated_so_far.append(new_token)
            
            # Get the text with proper spacing as it would appear in non-streaming mode
            current_text = " ".join(tokens_generated_so_far)
            
            # Yield just the new part (the difference from the previous state)
            if previous_text:
                new_part = current_text[len(previous_text):]
                yield new_part
            else:
                yield new_token
                
            previous_text = current_text
            
            # Calculate how many tokens we've generated so far
            current_length = history.encodings['input_ids'].shape[1]
            generated_tokens = current_length - initial_length
                        
            # Check for EOS token or other stopping criteria
            # Only allow stopping if we've reached the minimum length
            if (next_token_id == self.model.tokenizer.eos_token_id and 
                generated_tokens >= generation_config.min_length):
                break
    

if __name__ == "__main__":
    pass
    # pipeline = TextGenerationPipeline("ngram-2-harry-potter-whitespace-stupid_backoff-11844")
    # text = pipeline("The cat was", GenerationConfig(
    #     strategy='greedy'))
    # print(text)
    # text = pipeline("The cat was", 
    #                 GenerationConfig(alpha=0.1, strategy='contrastive'))
    # print(text)
