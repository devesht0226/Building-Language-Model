# import lm_system.settings as cfg
# from typing import List
# from abc import ABC
# import re


# class Sampling(ABC):
#     """Baseclass for sampling from probability distributions
#     """
#     @classmethod
#     def get(cls, sampling_name) -> List[str]:
#         """ Getter. Return a new instance of the `Sampling` subclass
#         with the matching `sampling_name`
#         """
#         for sampling in cls.__subclasses__():
#             if sampling_name == sampling.sampling_name: 
#                 return sampling()
#         raise ValueError(f"No registered sampling method with the name {sampling_name}")

#     @classmethod
#     def available(cls) -> bool:
#         return [sampling.sampling_name 
#                 for sampling in cls.__subclasses__()
#                 if sampling.is_available()]
    

# class GreedyDecoding(Sampling):
#     """TODO"""
#     sampling_name = "greedy"

from typing import List, Dict, Any, Optional, Union, Callable
import numpy as np

def _greedy_sample(logits: np.ndarray) -> int:
    pass

class Decoder:
    """Base decoder class that all decoders should inherit from"""
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def __call__(self, logits: np.ndarray, generated_tokens: List[int],
                 scoring_param_1, scoring_param_2, sampling_method='greedy') -> int:
        """
        Generate next token given logits and previously generated tokens
        :param logits: Raw model logits for next token prediction (shape: [vocab_size])
        :param generated_tokens: List of tokens generated so far
        :return: Token ID for the next token
        """
        # modify the logits according to scoring parameter
        modifified_logit = scaling * logits

        # sampling
        if sampling_method == 'greedy':
            _greedy_sample(modifified_logit) = token
        
        raise NotImplementedError("Decoders must implement __call__")

class GreedyDecoder(Decoder):
    """Simple greedy decoder that selects the token with highest probability"""
    def __call__(self, logits: np.ndarray, generated_tokens: List[int]) -> int:
        return int(np.argmax(logits))

class SamplingDecoder(Decoder):
    """Decoder that samples from the distribution with optional temperature"""
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.temperature = config.get("temperature", 1.0)
    
    def __call__(self, logits: np.ndarray, generated_tokens: List[int]) -> int:
        # Apply temperature
        if self.temperature != 1.0:
            logits = logits / self.temperature
        
        # Convert to probabilities
        probs = np.exp(logits) / np.sum(np.exp(logits))
        
        # Sample from the distribution
        return int(np.random.choice(len(probs), p=probs))

class TopKDecoder(Decoder):
    """Decoder that samples from top-k logits"""
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.k = config.get("k", 50)
        self.temperature = config.get("temperature", 1.0)
    
    def __call__(self, logits: np.ndarray, generated_tokens: List[int]) -> int:
        # Apply temperature
        if self.temperature != 1.0:
            logits = logits / self.temperature
            
        # Get top-k indices and values
        top_k_indices = np.argsort(-logits)[:self.k]
        top_k_logits = logits[top_k_indices]
        
        # Convert to probabilities
        probs = np.exp(top_k_logits) / np.sum(np.exp(top_k_logits))
        
        # Sample from the distribution
        token_idx = np.random.choice(len(top_k_indices), p=probs)
        return int(top_k_indices[token_idx])

class TopPDecoder(Decoder):
    """Nucleus (top-p) sampling decoder"""
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.p = config.get("p", 0.9)
        self.temperature = config.get("temperature", 1.0)
    
    def __call__(self, logits: np.ndarray, generated_tokens: List[int]) -> int:
        # Apply temperature
        if self.temperature != 1.0:
            logits = logits / self.temperature
            
        # Convert to probabilities
        probs = np.exp(logits) / np.sum(np.exp(logits))
        
        # Sort probabilities in descending order
        sorted_indices = np.argsort(-probs)
        sorted_probs = probs[sorted_indices]
        
        # Compute cumulative probabilities
        cumulative_probs = np.cumsum(sorted_probs)
        
        # Find indices where cumulative probability exceeds p
        cutoff_idx = np.argmax(cumulative_probs >= self.p) + 1
        
        # Get final set of indices to sample from
        indices_to_sample = sorted_indices[:cutoff_idx]
        probs_to_sample = sorted_probs[:cutoff_idx]
        probs_to_sample = probs_to_sample / np.sum(probs_to_sample)  # Renormalize
        
        # Sample from the filtered distribution
        token_idx = np.random.choice(len(indices_to_sample), p=probs_to_sample)
        return int(indices_to_sample[token_idx])

class BeamSearchDecoder(Decoder):
    """Beam search decoder for finding high probability sequences"""
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.beam_width = config.get("beam_width", 5)
        self.length_penalty = config.get("length_penalty", 1.0)
        # Note: This is a simplified beam search implementation
        # A complete implementation would track multiple beams and their scores
    
    def __call__(self, logits: np.ndarray, generated_tokens: List[int]) -> int:
        # In a real implementation, we would track multiple beams here
        # For simplicity, this just returns the highest probability token
        # A proper beam search requires tracking multiple sequences and their probabilities
        return int(np.argmax(logits))


if __name__ == "__main__":
    # Example usage
    # config = {
    #     "model_path": "path/to/model.pt",
    #     "tokenizer_path": "path/to/tokenizer.json",
    #     "max_length": 100,
    #     "stop_tokens": [50256],  # End token ID
    #     "device": "cpu"
    # }
    
    # Create the pipeline
    pipeline = Pipeline(config)
    
    # Set different decoders for testing
    print("Greedy decoding:")
    pipeline.set_decoder("greedy")
    outputs = pipeline("Hello, world!")
    print(outputs[0])
    
    print("\nSampling with temperature:")
    pipeline.set_decoder("sampling", {"temperature": 0.7})
    outputs = pipeline("Hello, world!")
    print(outputs[0])
    
    print("\nTop-K sampling:")
    pipeline.set_decoder("top_k", {"k": 50, "temperature": 0.8})
    outputs = pipeline("Hello, world!")
    print(outputs[0])
    
    print("\nTop-P (nucleus) sampling:")
    pipeline.set_decoder("top_p", {"p": 0.9, "temperature": 0.8})
    outputs = pipeline("Hello, world!")
    print(outputs[0])
    
    print("\nMultiple outputs:")
    outputs = pipeline("Hello, world!", num_outputs=3)
    for i, output in enumerate(outputs):
        print(f"Output {i+1}: {output}")