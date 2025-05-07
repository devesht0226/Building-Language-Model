# lm_system/src/lm_system/pipeline.py

from typing import List, Dict, Any, Optional
import torch
import os
import click
import json

from lm_system.models.model import Model
from lm_system.tokenizer import Tokenizer
from lm_system.preprocessor import Preprocessor
from lm_system.decoding.sampling import Sampling
import lm_system.settings as cfg

# Initialize preprocessor - updated to use "input" instead of "input_preprocessor"
PREPROCESSOR = Preprocessor.get("input")


class Pipeline:
    """A pipeline that assembles all components for language model inference"""

    def __init__(self, model_name: str, tokenizer_name: str = "whitespace", 
                 preprocessor_name: str = "input", 
                 sampling_config: Dict[str, Any] = None):
        """Instantiate the pipeline with all necessary components
        
        Args:
            model_name: Name of the model to use
            tokenizer_name: Name of the tokenizer to use
            preprocessor_name: Name of the preprocessor to use
            sampling_config: Configuration for the sampling method:
                {
                    "method": "greedy" | "temperature" | "top_k" | "top_p" | "beam_search",
                    "temperature": float,  # For temperature, top_k, and top_p methods
                    "k": int,              # For top_k method
                    "p": float,            # For top_p method
                    "beam_width": int      # For beam_search method
                }
        """
        # Set default sampling config if none provided
        if sampling_config is None:
            sampling_config = {"method": "greedy"}
        
        # Load the model
        self.model = Model.get(model_name)
        
        # Load the tokenizer
        self.tokenizer = Tokenizer.get(tokenizer_name)
        
        # Load the preprocessor
        self.preprocessor = Preprocessor.get(preprocessor_name)
        
        # Set up the sampler based on sampling_config
        sampling_method = sampling_config.get("method", "greedy")
        
        if sampling_method == "temperature":
            temperature = sampling_config.get("temperature", 1.0)
            self.sampler = Sampling.get("temperature", temperature=temperature)
        elif sampling_method == "top_k":
            k = sampling_config.get("k", 50)
            temperature = sampling_config.get("temperature", 1.0)
            self.sampler = Sampling.get("top_k", k=k, temperature=temperature)
        elif sampling_method == "top_p":
            p = sampling_config.get("p", 0.9)
            temperature = sampling_config.get("temperature", 1.0)
            self.sampler = Sampling.get("top_p", p=p, temperature=temperature)
        elif sampling_method == "beam_search":
            beam_width = sampling_config.get("beam_width", 3)
            max_length = sampling_config.get("max_length", 50)
            self.sampler = Sampling.get("beam_search", beam_width=beam_width, max_length=max_length)
        else:  # Default to greedy
            self.sampler = Sampling.get("greedy")
        
        # Store configuration
        self.config = {
            "model": model_name,
            "tokenizer": tokenizer_name,
            "preprocessor": preprocessor_name,
            "sampling": sampling_config
        }
        
        print(f"Pipeline initialized with: {self.config}")

    def __call__(self, prompt: str, max_length: int = 50) -> str:
        """Run the pipeline on the prompt to generate text
        
        Args:
            prompt: The input text prompt
            max_length: Maximum number of tokens to generate
            
        Returns:
            str: The generated text
        """
        # Preprocess the prompt using the instance preprocessor
        processed_text = self.preprocessor(prompt)
        
        # Tokenize the processed text
        encoding = self.tokenizer(processed_text)
        input_ids = encoding["input_ids"]
        
        # Remember the length of the original prompt
        original_length = input_ids.shape[1]
        
        # Special handling for beam search
        if self.config["sampling"]["method"] == "beam_search":
            return self._generate_with_beam_search(input_ids, max_length, original_length)
        
        # For other sampling methods, generate tokens one by one
        return self._generate_with_sampling(input_ids, max_length, original_length)
    
    def _generate_with_sampling(self, input_ids, max_length, original_length):
        """Generate text using standard sampling methods."""
        # Start with the tokenized prompt
        generated_ids = input_ids[0].tolist()
        
        # Track whether we're finished generating
        is_done = False
        
        # Generate tokens one by one
        for i in range(max_length):
            # Convert the current sequence to a tensor
            current_ids = torch.tensor([generated_ids])
            
            # Get model predictions
            with torch.no_grad():
                logits = self.model(current_ids)
            
            # Get the logits for the next token (last position)
            next_token_logits = logits[0, -1, :]
            
            # Sample the next token using the chosen sampling method
            next_token_id = self.sampler(next_token_logits)
            
            # Append the new token to the sequence
            generated_ids.append(next_token_id)
            
            # Check if we've generated an end token or special sequence
            if next_token_id == self.tokenizer.token_to_id.get("[END]", -1):
                is_done = True
                break
            
            # For safety, also stop if we've generated too many special tokens in a row
            if i >= 5:
                last_5_ids = generated_ids[-5:]
                last_5_tokens = [self.tokenizer.id_to_token.get(id, "[UNK]") for id in last_5_ids]
                special_count = sum(1 for t in last_5_tokens if t in ["[UNK]", "[PAD]", "[START]", "[END]"])
                if special_count >= 4:
                    break
        
        # Decode the generated tokens back to text
        full_encoding = {
            "input_ids": torch.tensor([generated_ids]),
            "attention_mask": torch.ones(1, len(generated_ids))
        }
        tokens = self.tokenizer.decode(full_encoding)
        
        # Special tokens to filter out
        special_tokens = ["[UNK]", "[PAD]", "[START]", "[END]"]
        
        # Split into prompt tokens and generated tokens
        prompt_tokens = tokens[:original_length]
        generated_tokens = tokens[original_length:]
        
        # Filter out special tokens from the generated part
        output_tokens = [t for t in generated_tokens if t not in special_tokens]
        
        # If no tokens were generated or all were special tokens, try to return at least something
        if not output_tokens:
            # Try to get at least the first non-special token if one exists
            all_non_special = [t for t in generated_tokens if t not in special_tokens]
            if all_non_special:
                return " ".join(all_non_special)
            
            # If we have nothing, as a last resort return a default message
            return "<no text generated>"
        
        # Build the output string from the filtered tokens
        generated_str = " ".join(output_tokens)
        
        # Return just the generated part
        return generated_str
    
    def _generate_with_beam_search(self, input_ids, max_length, original_length):
        """Generate text using beam search.
        
        This is a simplified implementation that adapts the BeamSearch class
        to work with our pipeline.
        """
        initial_ids = input_ids[0].tolist()
        
        # Initialize beam search
        if hasattr(self.sampler, 'initialize'):
            self.sampler.initialize(initial_ids, self.model, self.tokenizer)
        
        # Get the beam width from the config
        beam_width = self.config["sampling"].get("beam_width", 3)
        
        # Keep track of all beams: (sequence, score)
        beams = [(initial_ids, 0.0)]
        finished_beams = []
        
        # Generate for max_length steps
        for _ in range(max_length):
            # Keep track of all candidates for the next step
            all_candidates = []
            
            # Expand each beam
            for sequence, score in beams:
                # Convert sequence to tensor
                input_tensor = torch.tensor([sequence])
                
                # Get model predictions
                with torch.no_grad():
                    logits = self.model(input_tensor)
                
                # Get the logits for the next token (last position)
                next_token_logits = logits[0, -1, :]
                
                # Convert to log probabilities
                log_probs = torch.log_softmax(next_token_logits, dim=-1)
                
                # Get top-k token probabilities and indices
                topk_log_probs, topk_indices = torch.topk(log_probs, beam_width)
                
                # Add candidates
                for token_idx, token_log_prob in zip(topk_indices.tolist(), topk_log_probs.tolist()):
                    new_sequence = sequence + [token_idx]
                    new_score = score + token_log_prob
                    all_candidates.append((new_sequence, new_score))
            
            # Sort all candidates by score
            all_candidates.sort(key=lambda x: x[1], reverse=True)
            
            # Keep only top beam_width candidates
            new_beams = []
            for candidate_seq, candidate_score in all_candidates[:beam_width]:
                # Check if sequence is finished
                if candidate_seq[-1] == self.tokenizer.token_to_id.get("[END]", -1):
                    finished_beams.append((candidate_seq, candidate_score))
                else:
                    new_beams.append((candidate_seq, candidate_score))
            
            # Update beams
            beams = new_beams
            
            # If all beams are finished or we hit max length, we're done
            if not beams:
                break
        
        # Add any unfinished beams to finished beams
        for beam, score in beams:
            finished_beams.append((beam, score))
        
        # If we have no finished beams, return an empty string
        if not finished_beams:
            return "<no text generated>"
        
        # Sort finished beams by score (normalized by length)
        sorted_beams = sorted(finished_beams, 
                             key=lambda x: x[1] / max(len(x[0]) - original_length, 1), 
                             reverse=True)
        
        # Get the best beam
        best_sequence = sorted_beams[0][0]
        
        # Decode the generated tokens back to text
        full_encoding = {
            "input_ids": torch.tensor([best_sequence]),
            "attention_mask": torch.ones(1, len(best_sequence))
        }
        tokens = self.tokenizer.decode(full_encoding)
        
        # Special tokens to filter out
        special_tokens = ["[UNK]", "[PAD]", "[START]", "[END]"]
        
        # Split into prompt tokens and generated tokens
        prompt_tokens = tokens[:original_length]
        generated_tokens = tokens[original_length:]
        
        # Filter out special tokens from the generated part
        output_tokens = [t for t in generated_tokens if t not in special_tokens]
        
        # Build the output string from the filtered tokens
        generated_str = " ".join(output_tokens)
        
        # Reset beam search for future use
        if hasattr(self.sampler, 'reset'):
            self.sampler.reset()
        
        return generated_str


if __name__ == "__main__":
    pass