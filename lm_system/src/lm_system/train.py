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
from lm_system.processing.dataset import Dataset
from lm_system.processing.tokenizer import Tokenizer
from lm_system.generate import TextGenerationPipeline
from lm_system.processing.decoding import GenerationConfig


@click.group()
def cli():
    pass


@cli.group()
def models():
    """Commands to train the language models."""
    pass


@models.command()
@click.option('--dataset', required=True, help='Dataset to use for training')
@click.option('--tokenizer', required=True, help='Tokenizer to use. Expects the ID of an existing, pretrained tokenizer.)')
@click.option('--n', type=int, required=True, help='N-gram size (e.g., 2 for bigram)')
@click.option('--storage-type', type=str, default='mmap', help='Storage type: mmap, memory, or lmdb')
@click.option('--smoothing-method', type=str, default='laplace', help='Smoothing method: laplace, stupid_backoff, good_turing')
def ngram(dataset, tokenizer, n, storage_type, smoothing_method):
    """Train the Ngram model.
    TODO: storage type should be chosen automatically based on data size
    """
    NgramModel.train(
        dataset_name=dataset, 
        tokenizer_name=tokenizer, 
        n=n, 
        storage_type=storage_type,
        smoothing_method=smoothing_method
    )


@models.command()
@click.option('--dataset', required=True, help='Dataset to use for training')
@click.option('--tokenizer', required=True, help='Tokenizer to use (type or trained name)')
@click.option('--context-size', type=int, required=True, help='Context window size (e.g., 3 for trigram-like)')
@click.option('--activation', type=str, default='tanh', help='Activation function (tanh, relu, sigmoid)')
@click.option('--checkpoint-interval', type=int, default=1, help='Save checkpoint every N epochs (0 to disable)')
@click.option('--resume', is_flag=True, default=False, help='Resume training from latest checkpoint if available')
def ffnn(dataset, tokenizer, context_size, activation, checkpoint_interval, resume):
    """Train the FFNN model."""
    tokenizer_obj = Tokenizer.from_pretrained(tokenizer)
    trained_model = FFNNModel.train(
        dataset_name=dataset, 
        tokenizer=tokenizer_obj, 
        context_size=context_size, 
        activation=activation,
        checkpoint_interval=checkpoint_interval,
        resume_from_checkpoint=resume
    )
    print(f"Model trained successfully: {trained_model.model_name}")


@models.command()
@click.option('--dataset', required=True, help='Dataset to use for training')
@click.option('--tokenizer', required=True, help='Tokenizer to use (type or trained name)')
@click.option('--hidden-dim', type=int, default=256, help='Hidden dimension size (default: 256)')
@click.option('--rnn-type', type=str, default='gru', help='RNN type: simple, gru, or lstm (default: gru)')
@click.option('--num-layers', type=int, default=1, help='Number of RNN layers (default: 1)')
@click.option('--seq-length', type=int, default=20, help='Sequence length for training (default: 20)')
@click.option('--epochs', type=int, default=5, help='Number of training epochs (default: 5)')
@click.option('--checkpoint-interval', type=int, default=1, help='Save checkpoint every N epochs (0 to disable)')
@click.option('--resume', is_flag=True, default=False, help='Resume training from latest checkpoint if available')
def rnn(dataset, tokenizer, hidden_dim, rnn_type, num_layers, seq_length, epochs, checkpoint_interval, resume):
    """Train the RNN model."""
    tokenizer_obj = Tokenizer.from_pretrained(tokenizer)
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
    click.echo(f"Model trained successfully: {trained_model.trained_model_name}")


@models.command()
def available():
    """Print the available model types
    """
    click.echo("\nAvailable model types")
    for model_config in Model.available():
        click.echo(f"- {model_config['name']}: {model_config['description']}")
    

@cli.group()
def tokenizers():
    """Commands to train the language models."""
    pass


@tokenizers.command()
def available():
    """Print the available model types
    """
    click.echo("\nAvailable Pre-trained tokenizers")
    for tok_config in Tokenizer.configurations():
        click.echo(f"- {tok_config['name']}")
    
    click.echo("\nAvailable tokenizer types")
    for tok_config in Tokenizer.available():
        click.echo(f"- {tok_config['name']}: {tok_config['description']}")


@tokenizers.command()
@click.option('--dataset', type=str, default='loremipsum', help='The identifier of the dataset.')
@click.option('--max-size', type=int, default=50000, help='The maximum size of the vocabulary')
@click.option("--min-freq", type=int, default=1, help="Only keep tokens seen this many times")
@click.argument('name')
def train(dataset: str, max_size: int, min_freq: int, name: str):
    """ Train the tokenizer identified by `name` (see), 
    using the given dataset and the provided parameters 
    Example:

    >>> tokenizer.py train [-- OPTIONS] name
    """
    try:
        tokenizer_cls = Tokenizer.get(name)
    except ValueError as e:
        click.echo(e)
        click.echo(f"Valid tokenizers are: {Tokenizer.available()}")
        exit(0)

    try:
        Dataset.get(dataset)
    except ValueError as e:
        click.echo(e)
        click.echo(f"Valid datasets are: {Dataset.available()}")
        exit(0)
    
    tokenizer_cls.train(dataset, max_size, min_freq=min_freq)


@cli.command()
@click.option('--dataset', required=True, help='Dataset to use for evaluation')
@click.option('--model-name', required=True, help='Name of trained model to evaluate (e.g., ffnn-3-train-whitespace-tanh-50000)')
def evaluate(dataset, model_name):
    """Evaluate a trained model."""
    # Check if the model exists by looking at available configs
    available_models = Model.configurations()  # Use configurations() to get trained models, not available()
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


@cli.command()
@click.argument('model_name', required=True)
@click.argument('prompt', required=True)
@click.option('--max-length', type=int, default=20, help='Maximum number of tokens to generate')
@click.option('--strategy', default='greedy', help='Decoding strategy (greedy, ancestral, beam_search, contrastive)')
@click.option('--save', is_flag=True, help='Save timing data to JSON files')
def profile(model_name, prompt, max_length, strategy, save):
    """Profile model generation efficiency.
    # TODO: Use Profiling framework
    MODEL_NAME: Name of the trained model to profile
    PROMPT: Text prompt for generation
    """
    
    click.echo(f"Profiling model: {model_name}")
    click.echo(f"Prompt: '{prompt}'")
    click.echo(f"Strategy: {strategy}")
    click.echo(f"Max length: {max_length}")
    click.echo(f"Save timing data: {'Yes' if save else 'No'}")
    click.echo("\nInitializing pipeline...")
    
    # Create pipeline with timing enabled
    pipeline = TextGenerationPipeline(
        model_name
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
