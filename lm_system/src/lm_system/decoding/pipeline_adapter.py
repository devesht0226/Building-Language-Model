# src/lm_system/decoding/pipeline_adapter.py
from typing import List, Dict, Any, Optional
import torch

from lm_system.decoding.decoding_pipeline import DecodingPipeline

class DecodingAdapter:
    """Adapter that allows the DecodingPipeline to be used with the main Pipeline
    
    This adapter ensures that your decoding implementation can be easily
    integrated with the rest of the system while allowing independent development.
    """
    
    def __init__(self, decoding_pipeline: DecodingPipeline):
        """Initialize the adapter with a decoding pipeline
        
        Args:
            decoding_pipeline: An instance of DecodingPipeline
        """
        self.decoding_pipeline = decoding_pipeline
    
    def __call__(self, logits: torch.Tensor, **kwargs) -> List[int]:
        """Interface expected by the main pipeline
        
        Args:
            logits: Model logits
            **kwargs: Additional parameters (temperature, etc.)
            
        Returns:
            List of token IDs
        """
        return self.decoding_pipeline.next_token_from_logits(
            logits=logits,
            temperature=kwargs.get("temperature")
        )