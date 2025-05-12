# lm_system/src/lm_system/pipeline.py

from typing import List, Dict, Any, Optional, Union
import torch
import os
import click
import json
import logging

from lm_system.models.model import Model
from lm_system.tokenizer import Tokenizer
from lm_system.preprocessor import Preprocessor
from lm_system.decoding.sampling import Sampling
import lm_system.settings as cfg

# Initialize preprocessor - updated to use "input" instead of "input_preprocessor"
PREPROCESSOR = Preprocessor.get("input")

# Set up module-level logger
logger = logging.getLogger(__name__)


class Pipeline:
    """Base class for all NLP pipelines.
    
    This class defines the common interface for all pipeline implementations.
    Subclasses should implement the __call__ method to provide specific functionality.
    """
    
    def __init__(self, model: Model):
        """Initialize the pipeline with a model.
        
        :param model: A language model instance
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
    It handles tokenization and text generation in a single call.
    """
    
    def __call__(self, text: str, max_length: int = 20, temperature: float = 1.0, **kwargs) -> str:
        """Generate text based on the provided prompt.
        
        :param text: The text prompt to continue from
        :type text: str
        :param max_length: Maximum number of new tokens to generate
        :type max_length: int
        :param temperature: Controls randomness (1.0 = normal, <1.0 = more deterministic)
        :type temperature: float
        :return: The generated text including the original prompt
        :rtype: str
        """
        # Check if model has built-in generation
        if hasattr(self.model, 'generate'):
            return self.model.generate(text, max_length=max_length, temperature=temperature, **kwargs)
        
        # Fallback implementation for models without built-in generation
        logger.info(f"Using fallback text generation with {max_length} tokens")
        
        # Ensure model has tokenizer
        if not hasattr(self.model, 'tokenize') or not hasattr(self.model, 'decode'):
            raise ValueError("Model must have tokenize and decode methods for text generation")
        
        # Tokenize the prompt
        tokens = self.model.tokenize(text)
        
        # Generate new tokens
        for _ in range(max_length):
            # Prepare input for model
            input_tensor = self.model(tokens)
            
            # Get probabilities for next token
            next_token_logits = input_tensor[0, -1]
            
            # Apply temperature if needed
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
                probs = torch.softmax(next_token_logits, dim=0)
                next_token_id = torch.multinomial(probs, 1).item()
            else:
                next_token_id = torch.argmax(next_token_logits).item()
            
            # Add to generated sequence
            tokens.append(next_token_id)
            
            # Check for EOS token or other stopping criteria if needed
            # (implementation would be model-specific)
        
        # Decode the full sequence
        return self.model.decode(tokens)


class TextCompletionPipeline(Pipeline):
    """Pipeline for text completion tasks.
    
    This pipeline predicts the next word or token given a context.
    """
    
    def __call__(self, text: str, num_completions: int = 1, **kwargs) -> Union[str, List[str]]:
        """Predict the next word or token after the provided text.
        
        :param text: The text context to complete
        :type text: str
        :param num_completions: Number of different completions to return
        :type num_completions: int
        :return: The predicted completion(s)
        :rtype: Union[str, List[str]]
        """
        if hasattr(self.model, 'predict_next_word'):
            if num_completions == 1:
                return self.model.predict_next_word(text)
            else:
                # If model doesn't support multiple completions directly,
                # we would need to implement this based on token probabilities
                raise NotImplementedError("Multiple completions not yet supported")
        else:
            raise ValueError("Model must have predict_next_word method for completion tasks")


class PerplexityPipeline(Pipeline):
    """Pipeline for calculating perplexity of text.
    
    This pipeline evaluates how well the model predicts a given text.
    """
    
    def __call__(self, text: str, **kwargs) -> Dict[str, float]:
        """Calculate perplexity and related metrics for the provided text.
        
        :param text: The text to evaluate
        :type text: str
        :return: Dictionary of metrics including perplexity
        :rtype: Dict[str, float]
        """
        import torch
        import numpy as np
        
        # Tokenize the text
        if not hasattr(self.model, 'tokenize'):
            raise ValueError("Model must have tokenize method for perplexity calculation")
            
        tokens = self.model.tokenize(text)
        if len(tokens) < 2:
            logger.warning("Text is too short for meaningful perplexity calculation")
            return {"perplexity": float('nan'), "log_likelihood": 0.0, "num_tokens": len(tokens)}
        
        # Get model predictions
        input_ids = tokens[:-1]  # All but last token
        target_ids = tokens[1:]  # All but first token
        
        # Get log probabilities from model
        input_tensor = torch.tensor([input_ids])
        logits = self.model(input_tensor)
        
        # Calculate log likelihood
        log_likelihood = 0.0
        for i, target_id in enumerate(target_ids):
            token_logits = logits[0, i]
            token_log_prob = token_logits[target_id].item()  # Log probability of the actual next token
            log_likelihood += token_log_prob
        
        # Calculate perplexity
        avg_log_likelihood = log_likelihood / len(target_ids)
        perplexity = np.exp(-avg_log_likelihood)
        
        return {
            "perplexity": perplexity,
            "log_likelihood": log_likelihood,
            "avg_log_likelihood": avg_log_likelihood,
            "num_tokens": len(target_ids)
        }


if __name__ == "__main__":
    pass