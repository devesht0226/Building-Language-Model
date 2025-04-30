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

PREPROCESSOR = Preprocessor.get("input_preprocessor")  # TODO implement


class Pipeline:
    """A pipeline that assembles all components for language model inference"""

    def __init__(self, model_name: str, tokenizer_name: str = "whitespace", 
                 preprocessor_name: str = "input", sampling_name: str = "greedy"):
        """Instantiate the pipeline with all necessary components
        
        Args:
            model_name: Name of the model to use
            tokenizer_name: Name of the tokenizer to use
            preprocessor_name: Name of the preprocessor to use
            sampling_name: Name of the sampling method to use for decoding
        """
        # Load the model, ask the model for its trained_tokenizer_name
        self.model = Model.get(model_name)
        
        # Load the tokenizer via trained_tokenizer_name
        self.tokenizer = Tokenizer.get(tokenizer_name)
        
        # Load the sampling method
        self.sampler = Sampling.get(sampling_name)
        
        # Store configuration
        self.config = {
            "model": model_name,
            "tokenizer": tokenizer_name,
            "preprocessor": preprocessor_name,
            "sampling": sampling_name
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
        # Preprocess the prompt
        processed_text = PREPROCESSOR(prompt)

        # TODO how I think this should look - short version
        # tokenized_text = self.tokenizer(processed_text)  # tokenizer.batch_encoding
        # output = self.model(tokenized_text, sampling_config) 
        # generated_text = tokenizer.decode(output)
        # return generated_text

        # TODO how I think this should look - long version
        # tokenized_text = self.tokenizer(processed_text)  # tokenizer.batch_encoding
        # 
        # until <EOS>:
        #   distribution_of_next_tokens = self.model(tokenized_text) # tokenizer.batch_encoding
        #   tokenized_text += Sampler(distribution_of_next_tokens, sampling_config)  # concatenate new token to input
        #
        # generated_text = tokenizer.decode(output)
        # return generated_text
        
        # Tokenize the processed text
        encoding = self.tokenizer(processed_text)
        input_ids = encoding["input_ids"]
        
        # Remember the length of the original prompt
        original_length = input_ids.shape[1]
        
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
                last_5_tokens = [self.tokenizer.decode_token(id) for id in last_5_ids]
                special_count = sum(1 for t in last_5_tokens if t in ["[UNK]", "[PAD]", "[START]", "[END]"])
                if special_count >= 4:
                    break
        
        # Decode the generated tokens back to text
        # Create a BatchEncoding with the generated IDs
        # User tokenizer.BatchEncoding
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
    

if __name__ == "__main__":
    pass