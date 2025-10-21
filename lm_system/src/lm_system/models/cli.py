"""
Unified CLI for all language models in the lm_system package.

This CLI is designed to support multiple models (e.g., ngram, rnn, lstm) via nested subcommands.
Currently, only the ngram model is implemented, but additional models can be added as new groups.
"""

import click
import time
from pathlib import Path
import lm_system.settings as cfg
from lm_system.models.ngram import NgramModel
from lm_system.models.ffnn import FFNNModel
from lm_system.models.rnn import RNNModel
from lm_system.models.model import Model
from lm_system.processing.tokenizer import Tokenizer
from lm_system.generate import TextGenerationPipeline
from lm_system.processing.decoding import GenerationConfig

@click.group()
def cli():
    """Unified CLI for all language models."""
    pass

@cli.group()
def ngram():
    """Commands for the Ngram model."""
    pass

@ngram.command()
@click.option('--dataset', required=True, help='Dataset to use for training')
@click.option('--tokenizer', required=True, help='Tokenizer to use (type or trained name)')
@click.option('--n', type=int, required=True, help='N-gram size (e.g., 2 for bigram)')
@click.option('--smoothing', type=str, default=None, help='Default smoothing method (laplace, stupid_backoff or None)')
@click.option('--storage-type', type=str, default='mmap', help='Storage type: mmap or memory')
def train(dataset, tokenizer, n, smoothing, storage_type):
    """Train the Ngram model."""
    # Parse the tokenizer parameter to separate tokenizer_type and trained_tok_name
    if '-' in tokenizer:
        # Format is likely "tokenizer_type-dataset-size"
        tokenizer_type = tokenizer.split('-')[0]
        trained_tok_name = tokenizer
    else:
        # Just a tokenizer type was provided
        tokenizer_type = tokenizer
        trained_tok_name = None
    
    tokenizer_obj = Tokenizer.from_pretrained(trained_tok_name)
    trained_model = NgramModel.train(
        dataset_name=dataset, 
        tokenizer=tokenizer_obj, 
        n=n, 
        smoothing_method=smoothing,
        storage_type=storage_type
    )
    print(f"Model trained successfully: {trained_model.trained_model_name}")

@ngram.command()
@click.option('--dataset', required=True, help='Dataset to use for evaluation')
@click.option('--model-name', required=True, help='Name of trained model to evaluate (e.g., ngram-2-train-whitespace-laplace-50000)')
@click.option('--smoothing', type=str, default=None, help='Override smoothing method at runtime')
def evaluate(dataset, model_name, smoothing):
    """Evaluate a trained Ngram model."""
    # Check if the model exists by looking at available configs
    available_models = Model.available()
    available_names = [config["trained_model_name"] for config in available_models]
    if model_name not in available_names:
        raise click.ClickException(f"Trained model '{model_name}' not found. Please check the model name.")
    
    # Load the trained model
    model = Model.from_pretrained(model_name)
    
    # Evaluate using the model's own tokenizer
    metrics = model.evaluate(dataset_name=dataset, tokenizer=model.tokenizer, smoothing_method=smoothing)
    
    print(f"Evaluation results for model '{model_name}' on dataset '{dataset}':")
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")

@cli.group()
def ffnn():
    """Commands for the FFNN model."""
    pass

@ffnn.command()
@click.option('--dataset', required=True, help='Dataset to use for training')
@click.option('--tokenizer', required=True, help='Tokenizer to use (type or trained name)')
@click.option('--context-size', type=int, required=True, help='Context window size (e.g., 3 for trigram-like)')
@click.option('--activation', type=str, default='tanh', help='Activation function (tanh, relu, sigmoid)')
@click.option('--checkpoint-interval', type=int, default=1, help='Save checkpoint every N epochs (0 to disable)')
@click.option('--resume/--no-resume', is_flag=True, default=False, help='Resume training from latest checkpoint if available')
def train(dataset, tokenizer, context_size, activation, checkpoint_interval, resume):
    """Train the FFNN model."""
    # Parse the tokenizer parameter to separate tokenizer_type and trained_tok_name
    if '-' in tokenizer:
        # Format is likely "tokenizer_type-dataset-size"
        tokenizer_type = tokenizer.split('-')[0]
        trained_tok_name = tokenizer
    else:
        # Just a tokenizer type was provided
        tokenizer_type = tokenizer
        trained_tok_name = None
    
    tokenizer_obj = Tokenizer.from_pretrained(trained_tok_name)
    trained_model = FFNNModel.train(
        dataset_name=dataset, 
        tokenizer=tokenizer_obj, 
        context_size=context_size, 
        activation=activation,
        checkpoint_interval=checkpoint_interval,
        resume_from_checkpoint=resume
    )
    print(f"Model trained successfully: {trained_model.trained_model_name}")

@ffnn.command()
@click.option('--dataset', required=True, help='Dataset to use for evaluation')
@click.option('--model-name', required=True, help='Name of trained model to evaluate (e.g., ffnn-3-train-whitespace-tanh-50000)')
def evaluate(dataset, model_name):
    """Evaluate a trained FFNN model."""
    # Check if the model exists by looking at available configs
    available_models = Model.available()
    available_names = [config["trained_model_name"] for config in available_models]
    if model_name not in available_names:
        raise click.ClickException(f"Trained model '{model_name}' not found. Please check the model name.")
    
    # Load the trained model
    model = Model.from_pretrained(model_name)
    
    # Evaluate using the model's own tokenizer
    metrics = model.evaluate(dataset_name=dataset, tokenizer=model.tokenizer)
    
    print(f"Evaluation results for model '{model_name}' on dataset '{dataset}':")
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")

@cli.group()
def rnn():
    """Commands for the RNN model."""
    pass

@rnn.command()
@click.option('--dataset', required=True, help='Dataset to use for training')
@click.option('--tokenizer', required=True, help='Tokenizer to use (type or trained name)')
@click.option('--hidden-dim', type=int, default=256, help='Hidden dimension size (default: 256)')
@click.option('--rnn-type', type=str, default='gru', help='RNN type: simple, gru, or lstm (default: gru)')
@click.option('--num-layers', type=int, default=1, help='Number of RNN layers (default: 1)')
@click.option('--seq-length', type=int, default=20, help='Sequence length for training (default: 20)')
@click.option('--epochs', type=int, default=5, help='Number of training epochs (default: 5)')
@click.option('--checkpoint-interval', type=int, default=1, help='Save checkpoint every N epochs (0 to disable)')
@click.option('--resume/--no-resume', is_flag=True, default=False, help='Resume training from latest checkpoint if available')
def train(dataset, tokenizer, hidden_dim, rnn_type, num_layers, seq_length, epochs, checkpoint_interval, resume):
    """Train the RNN model."""
    # Parse the tokenizer parameter to separate tokenizer_type and trained_tok_name
    if '-' in tokenizer:
        # Format is likely "tokenizer_type-dataset-size"
        tokenizer_type = tokenizer.split('-')[0]
        trained_tok_name = tokenizer
    else:
        # Just a tokenizer type was provided
        tokenizer_type = tokenizer
        trained_tok_name = None
    
    tokenizer_obj = Tokenizer.from_pretrained(trained_tok_name)
    trained_model = RNNModel.train(
        dataset_name=dataset, 
        tokenizer=tokenizer_obj, 
        hidden_dim=hidden_dim, 
        rnn_type=rnn_type,
        num_layers=num_layers,
        seq_length=seq_length,
        epochs=epochs,
        checkpoint_interval=checkpoint_interval,
        resume_from_checkpoint=resume
    )
    print(f"Model trained successfully: {trained_model.trained_model_name}")

@rnn.command()
@click.option('--dataset', required=True, help='Dataset to use for evaluation')
@click.option('--model-name', required=True, help='Name of trained model to evaluate (e.g., rnn-256-train-whitespace-gru)')
def evaluate(dataset, model_name):
    """Evaluate a trained RNN model."""
    # Check if the model exists by looking at available configs
    available_models = Model.available()
    available_names = [config["trained_model_name"] for config in available_models]
    if model_name not in available_names:
        raise click.ClickException(f"Trained model '{model_name}' not found. Please check the model name.")
    
    # Load the trained model
    model = Model.from_pretrained(model_name)
    
    # Evaluate using the model's own tokenizer
    metrics = model.evaluate(dataset_name=dataset, tokenizer=model.tokenizer)
    
    print(f"Evaluation results for model '{model_name}' on dataset '{dataset}':")
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")

@cli.group()
def profile():
    """Commands for profiling model performance."""
    pass

@profile.command()
@click.argument('model_name', required=True)
@click.argument('prompt', required=True)
@click.option('--max-length', type=int, default=20, help='Maximum number of tokens to generate')
@click.option('--strategy', default='greedy', help='Decoding strategy (greedy, ancestral, beam_search, contrastive)')
@click.option('--save', is_flag=True, help='Save timing data to JSON files')
def generate(model_name, prompt, max_length, strategy, save):
    """Profile model generation performance.
    
    MODEL_NAME: Name of the trained model to profile
    PROMPT: Text prompt for generation
    """
    # Create the timing directory if it doesn't exist
    if save:
        timing_dir = Path(cfg.DATA_PATH) / "timing"
        timing_dir.mkdir(parents=True, exist_ok=True)
    
    click.echo(f"Profiling model: {model_name}")
    click.echo(f"Prompt: '{prompt}'")
    click.echo(f"Strategy: {strategy}")
    click.echo(f"Max length: {max_length}")
    click.echo(f"Save timing data: {'Yes' if save else 'No'}")
    click.echo("\nInitializing pipeline...")
    
    # Create pipeline with timing enabled
    pipeline = TextGenerationPipeline(
        model_name, 
        enable_timing=True,
        save_timing_to_file=save
    )
    
    # Create generation config
    generation_config = GenerationConfig(
        max_length=max_length,
        strategy=strategy
    )
    
    click.echo("Starting text generation...")
    start_time = time.time()
    
    # Generate text
    generated_text = pipeline(prompt, generation_config)
    
    end_time = time.time()
    total_time = end_time - start_time
    
    click.echo("\nGenerated text:")
    click.echo("=" * 40)
    click.echo(generated_text)
    click.echo("=" * 40)
    
    click.echo(f"\nTotal execution time: {total_time:.4f} seconds")
    
    if save:
        click.echo("\nDetailed timing data was saved to JSON files in the data/timing directory.")
        click.echo("You can use these files for further analysis or visualization.")

if __name__ == "__main__":
    cli() 