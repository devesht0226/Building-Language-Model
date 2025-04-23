# from typing import List

# class Pipeline:
#     """A pipeline that assembles all components for decoding"""

#     def __init__(self, configuration):
#         """Instantiate the model from the configuration

#         :param configuration: _description_
#         """
#         pass

#     def decoders():
#         """ Set the decoders. 
#         Since the decoding is independent of model weights or pre/post processing, 
#         we do not need to instantiate the models again if only the decoders change. 
#         """
#         pass

#     def __call__(self, prompt: str) -> List[str]:
#         """Run the pipeline on the prompt to generate one or multiple output stings.
#         """
#         # Decoding loop
#         pass


# if __name__ == "__main__":
#     pass

from typing import List, Dict, Any, Optional, Union, Callable
import numpy as np

class Decoder:
    """Base decoder class that all decoders should inherit from"""
    def __init__(self, config: Dict[str, Any]):
        self.config = config
    
    def __call__(self, logits: np.ndarray, generated_tokens: List[int]) -> int:
        """
        Generate next token given logits and previously generated tokens
        :param logits: Raw model logits for next token prediction (shape: [vocab_size])
        :param generated_tokens: List of tokens generated so far
        :return: Token ID for the next token
        """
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

class Pipeline:
    """A pipeline that assembles all components for decoding"""
    
    def __init__(self, configuration: Dict[str, Any]):
        """Instantiate the model from the configuration
        :param configuration: Dictionary with the following keys:
            - model_path: Path to the model weights
            - tokenizer_path: Path to the tokenizer
            - max_length: Maximum length of generated sequence
            - device: Device to run the model on (cpu, cuda, etc.)
        """
        self.config = configuration
        self.max_length = configuration.get("max_length", 100)
        self.stop_tokens = configuration.get("stop_tokens", [])
        
        # Load tokenizer (in a real implementation)
        self.tokenizer = self._load_tokenizer(configuration.get("tokenizer_path"))
        
        # Load model (in a real implementation)
        self.model = self._load_model(configuration.get("model_path"), 
                                       configuration.get("device", "cpu"))
        
        # Set default decoder
        self._decoder = GreedyDecoder({"temperature": 1.0})
    
    def _load_tokenizer(self, path: str):
        """Load the tokenizer from the given path"""
        class DummyTokenizer:
            def encode(self, text: str) -> List[int]:
                # Dummy implementation
                return [ord(c) for c in text]
            
            def decode(self, tokens: List[int]) -> str:
                # Dummy implementation
                return "".join([chr(t) for t in tokens])
        
        return DummyTokenizer()
    
    def _load_model(self, path: str, device: str):
        """Load the model from the given path to the specified device"""
        # This would be implementation-specific
        # For now, we'll just create a dummy model
        class DummyModel:
            def __call__(self, input_ids: List[int]) -> np.ndarray:
                # Dummy implementation that returns random logits
                vocab_size = 10000  # Example vocabulary size
                return np.random.randn(vocab_size)
        
        return DummyModel()
    
    def set_decoder(self, decoder_type: str, decoder_config: Dict[str, Any] = None):
        """Set the decoder to use for generation
        :param decoder_type: Type of decoder to use (greedy, sampling, top_k, top_p, beam)
        :param decoder_config: Configuration for the decoder
        """
        if decoder_config is None:
            decoder_config = {}
        
        if decoder_type == "greedy":
            self._decoder = GreedyDecoder(decoder_config)
        elif decoder_type == "sampling":
            self._decoder = SamplingDecoder(decoder_config)
        elif decoder_type == "top_k":
            self._decoder = TopKDecoder(decoder_config)
        elif decoder_type == "top_p":
            self._decoder = TopPDecoder(decoder_config)
        elif decoder_type == "beam":
            self._decoder = BeamSearchDecoder(decoder_config)
        else:
            raise ValueError(f"Unknown decoder type: {decoder_type}")
        
        return self
    
    def __call__(self, prompt: str, num_outputs: int = 1) -> List[str]:
        """Run the pipeline on the prompt to generate one or multiple output strings.
        :param prompt: Input prompt to generate from
        :param num_outputs: Number of different outputs to generate
        :return: List of generated outputs
        """
        results = []
        
        for _ in range(num_outputs):
            # Tokenize the prompt
            input_tokens = self.tokenizer.encode(prompt)
            
            # Start with the input tokens
            generated_tokens = input_tokens.copy()
            
            # Decoding loop
            for _ in range(self.max_length):
                # Get the next token logits from the model
                next_token_logits = self.model(generated_tokens)
                
                # Get the next token from the decoder
                next_token = self._decoder(next_token_logits, generated_tokens)
                
                # Add the token to the generated sequence
                generated_tokens.append(next_token)
                
                # Check if we've generated a stop token
                if next_token in self.stop_tokens:
                    break
            
            # Decode the generated tokens
            output = self.tokenizer.decode(generated_tokens[len(input_tokens):])
            results.append(output)
        
        return results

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