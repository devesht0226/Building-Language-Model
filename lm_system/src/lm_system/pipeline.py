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
        # Load the model
        self.model = Model.get(model_name)
        
        # Load the tokenizer
        self.tokenizer = Tokenizer.get(tokenizer_name)
        
        # Load the preprocessor
        self.preprocessor = Preprocessor.get(preprocessor_name)
        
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

    def set_sampler(self, sampling_name: str, **kwargs):
        """Change the sampling method
        
        Args:
            sampling_name: Name of the sampling method
            **kwargs: Additional parameters for the sampling method
        """
        sampler_class = Sampling.get_class(sampling_name)
        self.sampler = sampler_class(**kwargs)
        self.config["sampling"] = sampling_name
        print(f"Sampling method set to: {sampling_name}")

    def __call__(self, prompt: str, max_length: int = 50) -> str:
        """Run the pipeline on the prompt to generate text
        
        Args:
            prompt: The input text prompt
            max_length: Maximum number of tokens to generate
            
        Returns:
            str: The generated text
        """
        # Preprocess the prompt
        processed_text = self.preprocessor(prompt)
        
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

    def save_config(self, path: Optional[str] = None):
        """Save the pipeline configuration
        
        Args:
            path: Path to save the configuration, defaults to cfg.MODEL_PATH/pipeline.json
        """
        if path is None:
            path = os.path.join(cfg.MODEL_PATH, "pipeline.json")
        
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        with open(path, "w") as f:
            json.dump(self.config, f, indent=2)
        
        print(f"Pipeline configuration saved to: {path}")
    
    @classmethod
    def from_config(cls, path: str):
        """Load a pipeline from a configuration file
        
        Args:
            path: Path to the configuration file
            
        Returns:
            Pipeline: A new pipeline instance
        """
        with open(path, "r") as f:
            config = json.load(f)
        
        return cls(
            model_name=config["model"],
            tokenizer_name=config["tokenizer"],
            preprocessor_name=config["preprocessor"],
            sampling_name=config["sampling"]
        )


@click.group()
def cli():
    """Command-line interface for the language model pipeline"""
    pass


@cli.command()
@click.option("--model", type=str, required=True, help="Model name")
@click.option("--tokenizer", type=str, default="whitespace", help="Tokenizer name")
@click.option("--preprocessor", type=str, default="input", help="Preprocessor name")
@click.option("--sampling", type=str, default="greedy", help="Sampling method")
@click.option("--output", type=str, default=None, help="Path to save the configuration")
def create(model: str, tokenizer: str, preprocessor: str, sampling: str, output: str):
    """Create a new pipeline with the specified components"""
    pipeline = Pipeline(
        model_name=model,
        tokenizer_name=tokenizer,
        preprocessor_name=preprocessor,
        sampling_name=sampling
    )
    
    pipeline.save_config(output)
    
    print(f"Pipeline created successfully with model={model}, tokenizer={tokenizer}, "
          f"preprocessor={preprocessor}, sampling={sampling}")


@cli.command()
@click.option("--config", type=str, default=None, help="Path to the pipeline configuration file")
@click.option("--model", type=str, default=None, help="Model name")
@click.option("--tokenizer", type=str, default=None, help="Tokenizer name")
@click.option("--preprocessor", type=str, default=None, help="Preprocessor name")
@click.option("--sampling", type=str, default=None, help="Sampling method")
@click.option("--temperature", type=float, default=1.0, help="Temperature for sampling")
@click.option("--max-length", type=int, default=50, help="Maximum generation length")
@click.argument("prompt", required=True)
def generate(config: str, model: str, tokenizer: str, preprocessor: str, 
             sampling: str, temperature: float, max_length: int, prompt: str):
    """Generate text using the language model pipeline"""
    if config is not None:
        # Load pipeline from config
        pipeline = Pipeline.from_config(config)
    else:
        # Use provided components or defaults
        model = model or "bigram"
        tokenizer = tokenizer or "whitespace"
        preprocessor = preprocessor or "input"
        sampling = sampling or "greedy"
        
        pipeline = Pipeline(
            model_name=model,
            tokenizer_name=tokenizer,
            preprocessor_name=preprocessor,
            sampling_name=sampling
        )
    
    # Set temperature if using a temperature-based sampler
    if sampling in ["random", "top-k"]:
        pipeline.set_sampler(sampling, temperature=temperature)
    
    # Generate text
    generated_text = pipeline(prompt, max_length=max_length)
    
    # Display results
    print("\n" + "="*50)
    print(f"Prompt: \"{prompt}\"")
    print("-"*50)
    if generated_text:
        print(f"Generated: \"{generated_text}\"")
        print(f"Complete text: \"{prompt} {generated_text}\"")
    else:
        print("No text was generated.")
    print("="*50 + "\n")
    
    return generated_text


if __name__ == "__main__":
    cli()