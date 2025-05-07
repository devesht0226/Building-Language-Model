#!/usr/bin/env python
"""Script to test different decoding strategies with the language model.

This script demonstrates how to use different decoding strategies with
the language model pipeline. It loads a pre-trained model and generates
text using various sampling methods.

Usage:
    python test_decoding.py [OPTIONS]

Options:
    --model TEXT       Model name to use (default: ngram)
    --tokenizer TEXT   Tokenizer name to use (default: whitespace)
    --prompt TEXT      Prompt text to generate from (default: "Once upon a time")
    --max-length INT   Maximum length of generated text (default: 50)
    --method TEXT      Sampling method to use
                       (greedy, temperature, top_k, top_p, beam_search) (default: greedy)
    --temperature FLOAT  Temperature parameter for applicable methods (default: 1.0)
    --k INT           K parameter for top_k sampling (default: 50)
    --p FLOAT         P parameter for top_p sampling (default: 0.9)
    --beam-width INT  Beam width for beam search (default: 3)
    --output TEXT     Output file to save generated text (default: None)
    --compare         Run comparison of all decoding methods (default: False)
    --help            Show this message and exit.
"""

import click
import json
import os
from lm_system.pipeline import Pipeline

@click.command()
@click.option('--model', default='ngram', help='Model name to use')
@click.option('--tokenizer', default='whitespace', help='Tokenizer name to use')
@click.option('--prompt', default='Once upon a time', help='Prompt text to generate from')
@click.option('--max-length', default=50, help='Maximum length of generated text')
@click.option('--method', 
              type=click.Choice(['greedy', 'temperature', 'top_k', 'top_p', 'beam_search']),
              default='greedy', 
              help='Sampling method to use')
@click.option('--temperature', default=1.0, help='Temperature parameter for applicable methods')
@click.option('--k', default=50, help='K parameter for top_k sampling')
@click.option('--p', default=0.9, help='P parameter for top_p sampling')
@click.option('--beam-width', default=3, help='Beam width for beam search')
@click.option('--output', default=None, help='Output file to save generated text')
@click.option('--compare', is_flag=True, help='Run comparison of all decoding methods')
def main(model, tokenizer, prompt, max_length, method, temperature, k, p, beam_width, output, compare):
    """Run the text generation with specified parameters."""
    if compare:
        # Run comparison of all methods
        compare_methods(model, tokenizer, prompt, max_length)
        return
    
    # Create the sampling configuration based on the method
    sampling_config = {"method": method}
    
    if method == "temperature":
        sampling_config["temperature"] = temperature
    elif method == "top_k":
        sampling_config["k"] = k
        sampling_config["temperature"] = temperature
    elif method == "top_p":
        sampling_config["p"] = p
        sampling_config["temperature"] = temperature
    elif method == "beam_search":
        sampling_config["beam_width"] = beam_width
    
    # Print configuration
    print(f"Model: {model}")
    print(f"Tokenizer: {tokenizer}")
    print(f"Prompt: {prompt}")
    print(f"Max Length: {max_length}")
    print(f"Sampling Method: {method}")
    print(f"Sampling Parameters: {sampling_config}")
    
    # Initialize the pipeline
    pipeline = Pipeline(model_name=model, 
                        tokenizer_name=tokenizer, 
                        sampling_config=sampling_config)
    
    # Generate text
    print("\nGenerating text...")
    generated_text = pipeline(prompt, max_length=max_length)
    
    # Print result
    print("\nGenerated Text:")
    print(f"{prompt} {generated_text}")
    
    # Save result if output file specified
    if output:
        full_text = f"{prompt} {generated_text}"
        with open(output, 'w', encoding='utf-8') as f:
            f.write(full_text)
        print(f"\nSaved output to {output}")


def compare_methods(model, tokenizer, prompt, max_length=50):
    """Compare different decoding methods on the same prompt."""
    methods = [
        {"name": "Greedy", "config": {"method": "greedy"}},
        {"name": "Temperature (0.5)", "config": {"method": "temperature", "temperature": 0.5}},
        {"name": "Temperature (1.0)", "config": {"method": "temperature", "temperature": 1.0}},
        {"name": "Temperature (1.5)", "config": {"method": "temperature", "temperature": 1.5}},
        {"name": "Top-K (10)", "config": {"method": "top_k", "k": 10, "temperature": 1.0}},
        {"name": "Top-K (50)", "config": {"method": "top_k", "k": 50, "temperature": 1.0}},
        {"name": "Top-P (0.5)", "config": {"method": "top_p", "p": 0.5, "temperature": 1.0}},
        {"name": "Top-P (0.9)", "config": {"method": "top_p", "p": 0.9, "temperature": 1.0}},
        {"name": "Beam Search (3)", "config": {"method": "beam_search", "beam_width": 3}},
        {"name": "Beam Search (5)", "config": {"method": "beam_search", "beam_width": 5}}
    ]
    
    results = {}
    
    print(f"Comparing different decoding methods for prompt: {prompt}")
    print("=" * 80)
    
    for method in methods:
        print(f"\nTrying method: {method['name']}")
        
        # Initialize the pipeline with the method config
        pipeline = Pipeline(model_name=model, tokenizer_name=tokenizer, 
                            sampling_config=method["config"])
        
        # Generate text
        generated_text = pipeline(prompt, max_length=max_length)
        
        # Store and print the result
        results[method["name"]] = generated_text
        print(f"{prompt} {generated_text}")
    
    return results


if __name__ == "__main__":
    main()