# src/lm_system/decoding/decoder.py
from typing import List, Dict, Any, Optional, Union
import torch
from transformers import AutoModelForCausalLM, PreTrainedTokenizer, GenerationConfig

class Decoder:
    """Base class for decoding strategies using HuggingFace's generation capabilities"""
    
    def __init__(self):
        self.strategy = "greedy"  # default strategy
        self.params = {}
    
    def configure(self, strategy: str, params: Optional[Dict[str, Any]] = None):
        """Configure the decoder with a specific strategy and parameters"""
        self.strategy = strategy
        self.params = params or {}
        
    def __call__(self, 
                model: AutoModelForCausalLM, 
                tokenizer: PreTrainedTokenizer, 
                input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                num_outputs: int = 1) -> List[str]:
        """Generate text using the configured decoding strategy
        
        Args:
            model: HuggingFace model
            tokenizer: HuggingFace tokenizer
            input_ids: Input token IDs
            attention_mask: Attention mask (optional)
            num_outputs: Number of outputs to generate
            
        Returns:
            List of generated text strings
        """
        generation_config = self._get_generation_config(num_outputs)
        
        generated_ids = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
            **self._get_generate_kwargs()
        )
        
        # If num_outputs > 1, generated_ids has shape [num_outputs, sequence_length]
        # Otherwise, it has shape [1, sequence_length]
        if num_outputs > 1:
            # Decode each sequence separately
            return [tokenizer.decode(ids, skip_special_tokens=True) 
                   for ids in generated_ids]
        else:
            # For a single output
            return [tokenizer.decode(generated_ids[0], skip_special_tokens=True)]
    
    def _get_generation_config(self, num_outputs: int) -> GenerationConfig:
        """Create a GenerationConfig object based on the decoding strategy"""
        config = GenerationConfig(
            num_return_sequences=num_outputs,
            pad_token_id=50256,  # Default for GPT-2, adjust as needed
            eos_token_id=50256,  # Default for GPT-2, adjust as needed
        )
        
        if self.strategy == "greedy":
            config.do_sample = False
            
        elif self.strategy == "sampling":
            config.do_sample = True
            config.temperature = self.params.get("temperature", 1.0)
            
        elif self.strategy == "top_k":
            config.do_sample = True
            config.temperature = self.params.get("temperature", 1.0)
            config.top_k = self.params.get("k", 50)
            
        elif self.strategy == "top_p":
            config.do_sample = True
            config.temperature = self.params.get("temperature", 1.0)
            config.top_p = self.params.get("p", 0.9)
            
        else:
            raise ValueError(f"Unknown decoding strategy: {self.strategy}")
            
        return config
    
    def _get_generate_kwargs(self) -> Dict[str, Any]:
        """Additional keyword arguments for model.generate()"""
        kwargs = {
            "max_new_tokens": self.params.get("max_new_tokens", 50),
        }
        return kwargs