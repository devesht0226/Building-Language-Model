# src/lm_system/decoding/decoding_pipeline.py
from typing import List, Dict, Any, Optional, Union, Callable
import torch
from transformers import PreTrainedModel, PreTrainedTokenizer, GenerationConfig

class DecodingPipeline:
    """A standalone pipeline that handles the decoding stage of language model generation
    
    This pipeline is designed to work independently of the main pipeline, allowing
    for modular development in a group project setting.
    """
    
    def __init__(self, model: PreTrainedModel, tokenizer: PreTrainedTokenizer):
        """Initialize the decoding pipeline with a model and tokenizer
        
        Args:
            model: HuggingFace model
            tokenizer: HuggingFace tokenizer
        """
        self.model = model
        self.tokenizer = tokenizer
        self.strategy = "greedy"
        self.params = {}
    
    def set_decoder(self, strategy: str, params: Optional[Dict[str, Any]] = None):
        """Set the decoding strategy and parameters
        
        Args:
            strategy: Name of the decoding strategy (greedy, sampling, top_k, top_p)
            params: Parameters for the strategy
        
        Returns:
            Self for method chaining
        """
        valid_strategies = ["greedy", "sampling", "top_k", "top_p"]
        if strategy not in valid_strategies:
            raise ValueError(f"Strategy must be one of {valid_strategies}, got {strategy}")
            
        self.strategy = strategy
        self.params = params or {}
        return self
    
    def _get_generation_config(self, num_outputs: int) -> GenerationConfig:
        """Create a generation config based on the current strategy and parameters
        
        Args:
            num_outputs: Number of outputs to generate
            
        Returns:
            HuggingFace GenerationConfig
        """
        # Start with default configuration
        config = GenerationConfig(
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            max_new_tokens=self.params.get("max_new_tokens", 50),
        )
        
        # Multiple outputs require sampling, so force do_sample=True if num_outputs > 1
        if num_outputs > 1:
            config.do_sample = True
            config.num_return_sequences = num_outputs
        else:
            config.num_return_sequences = 1
        
        # Apply strategy-specific configurations
        if self.strategy == "greedy" and num_outputs <= 1:
            config.do_sample = False
            
        elif self.strategy == "sampling" or num_outputs > 1:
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
        
        return config
        
    def generate(self, 
                input_ids: torch.Tensor, 
                attention_mask: Optional[torch.Tensor] = None,
                num_outputs: int = 1) -> List[str]:
        """Generate text using the configured decoding strategy
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask (optional)
            num_outputs: Number of outputs to generate
            
        Returns:
            List of generated text strings
        """
        # Create generation config based on current strategy
        generation_config = self._get_generation_config(num_outputs)
        
        # Generate outputs
        generated_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=generation_config,
        )
        
        # Decode outputs
        if num_outputs > 1:
            # For multiple outputs, reshape if needed
            if generated_ids.shape[0] == input_ids.shape[0] * num_outputs:
                # If the batch dimension is multiplied by num_outputs
                return [self.tokenizer.decode(ids, skip_special_tokens=True) 
                       for ids in generated_ids]
            else:
                # If we have a 3D tensor [batch, num_outputs, seq_len]
                return [self.tokenizer.decode(ids, skip_special_tokens=True) 
                       for ids in generated_ids.view(-1, generated_ids.shape[-1])]
        else:
            # For a single output
            return [self.tokenizer.decode(ids, skip_special_tokens=True) 
                   for ids in generated_ids]
    
    def generate_from_text(self, 
                          text: str, 
                          num_outputs: int = 1) -> List[str]:
        """Generate continuations from input text
        
        Args:
            text: Input text to continue from
            num_outputs: Number of outputs to generate
            
        Returns:
            List of generated text strings
        """
        # Tokenize the input text
        inputs = self.tokenizer(text, return_tensors="pt", padding=True)
        
        # Move inputs to the device the model is on
        device = next(self.model.parameters()).device
        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)
        
        # Generate using the decode method
        return self.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            num_outputs=num_outputs,
        )
    
    def next_token_from_logits(self, 
                              logits: torch.Tensor, 
                              temperature: float = None) -> List[int]:
        """Sample next tokens from logits based on current strategy
        
        This is useful for custom generation loops or for educational purposes
        to demonstrate how different decoding strategies work.
        
        Args:
            logits: Logits from the model [batch_size, vocab_size]
            temperature: Optional temperature override
            
        Returns:
            List of token IDs
        """
        # Use last token's logits if we have a sequence
        if len(logits.shape) > 2:
            logits = logits[:, -1, :]
            
        # Apply strategy-specific sampling
        if self.strategy == "greedy":
            # For greedy, just take the argmax
            next_token_ids = torch.argmax(logits, dim=-1)
            
        elif self.strategy == "sampling":
            # Apply temperature and sample
            temp = temperature if temperature is not None else self.params.get("temperature", 1.0)
            probs = torch.nn.functional.softmax(logits / temp, dim=-1)
            next_token_ids = torch.multinomial(probs, num_samples=1).squeeze(-1)
            
        elif self.strategy == "top_k":
            # Apply top-k filtering, temperature, and sample
            temp = temperature if temperature is not None else self.params.get("temperature", 1.0)
            k = self.params.get("k", 50)
            
            # Get top-k values and indices
            top_k_values, top_k_indices = torch.topk(logits, k, dim=-1)
            
            # Apply temperature and convert to probabilities
            probs = torch.nn.functional.softmax(top_k_values / temp, dim=-1)
            
            # Sample from top-k distribution
            sample_indices = torch.multinomial(probs, num_samples=1).squeeze(-1)
            
            # Map back to vocabulary indices
            next_token_ids = torch.gather(top_k_indices, -1, sample_indices.unsqueeze(-1)).squeeze(-1)
            
        elif self.strategy == "top_p":
            # Apply nucleus (top-p) sampling
            temp = temperature if temperature is not None else self.params.get("temperature", 1.0)
            p = self.params.get("p", 0.9)
            
            # Apply temperature and convert to probabilities
            probs = torch.nn.functional.softmax(logits / temp, dim=-1)
            
            # Sort probabilities in descending order
            sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
            
            # Compute cumulative probabilities
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            
            # Create mask for probabilities < p
            nucleus_mask = cumulative_probs < p
            
            # Add the token with highest probability if all are filtered
            nucleus_mask = torch.cat([torch.ones_like(nucleus_mask[:, :1]), nucleus_mask[:, :-1]], dim=-1)
            
            # Apply the mask
            sorted_probs = sorted_probs * nucleus_mask.float()
            
            # Renormalize probabilities
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            
            # Sample from filtered distribution
            sample_indices = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
            
            # Map back to vocabulary indices
            next_token_ids = torch.gather(sorted_indices, -1, sample_indices.unsqueeze(-1)).squeeze(-1)
        
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
            
        return next_token_ids.tolist()
    
    def custom_generation_loop(self,
                              input_ids: torch.Tensor,
                              max_new_tokens: int = 50,
                              stopping_criteria: Optional[Callable[[List[int]], bool]] = None) -> List[str]:
        """Run a custom generation loop using the current decoding strategy
        
        This demonstrates how to implement a generation loop manually,
        which can be useful for educational purposes or specialized use cases.
        
        Args:
            input_ids: Starting token IDs
            max_new_tokens: Maximum number of new tokens to generate
            stopping_criteria: Optional function that takes a list of token IDs and returns
                              True if generation should stop
                              
        Returns:
            Generated text
        """
        device = next(self.model.parameters()).device
        input_ids = input_ids.to(device)
        batch_size = input_ids.shape[0]
        
        # Lists to store generated sequences
        all_sequences = [input_ids[i].tolist() for i in range(batch_size)]
        
        # Generate tokens one by one
        for _ in range(max_new_tokens):
            # Get model output for current tokens
            with torch.no_grad():
                outputs = self.model(input_ids)
                logits = outputs.logits
            
            # Sample next tokens
            next_tokens = self.next_token_from_logits(logits)
            
            # Append new tokens to sequences
            for i in range(batch_size):
                all_sequences[i].append(next_tokens[i])
                
            # Update input_ids for next iteration
            input_ids = torch.cat([input_ids, torch.tensor(next_tokens).unsqueeze(1).to(device)], dim=1)
            
            # Check stopping criteria
            if stopping_criteria and all(stopping_criteria(seq) for seq in all_sequences):
                break
                
            # Check for EOS tokens
            if all(self.tokenizer.eos_token_id in seq for seq in all_sequences):
                break
        
        # Decode final sequences
        return [self.tokenizer.decode(seq, skip_special_tokens=True) for seq in all_sequences]