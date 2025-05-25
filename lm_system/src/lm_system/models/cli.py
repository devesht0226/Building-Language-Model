"""
Unified CLI for all language models in the lm_system package.

This CLI is designed to support multiple models (e.g., ngram, rnn, lstm) via nested subcommands.
Currently, only the ngram model is implemented, but additional models can be added as new groups.
"""

import click
from lm_system.models.ngram import NgramModel
from lm_system.tokenizer import Tokenizer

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
@click.option('--smoothing', type=str, required=True, help='Smoothing method (laplace or stupid_backoff)')
def train(dataset, tokenizer, n, smoothing):
    """Train the Ngram model."""
    tokenizer_type = tokenizer.split('-')[0]
    tokenizer_obj = Tokenizer.get(tokenizer_type, trained_tok_name=tokenizer)
    NgramModel.train(dataset_name=dataset, tokenizer=tokenizer_obj, n=n, smoothing_method=smoothing)

@ngram.command()
@click.option('--dataset', required=True, help='Dataset to use for evaluation')
@click.option('--tokenizer', required=True, help='Tokenizer to use (type or trained name)')
@click.option('--n', type=int, required=True, help='N-gram size (e.g., 2 for bigram)')
@click.option('--smoothing', type=str, required=True, help='Smoothing method (laplace or stupid_backoff)')
def evaluate(dataset, tokenizer, n, smoothing):
    """Evaluate the Ngram model."""
    model = NgramModel(n=n, tokenizer=tokenizer, smoothing_method=smoothing)
    metrics = model.evaluate(dataset_name=dataset, tokenizer=tokenizer)
    print(f"Evaluation results on {dataset}:")
    for metric, value in metrics.items():
        if isinstance(value, float):
            print(f"  {metric}: {value:.4f}")
        else:
            print(f"  {metric}: {value}")

if __name__ == "__main__":
    cli() 