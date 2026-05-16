"""
Evaluate a trained model on the TRAIN split (perplexity experiments on small data).

Usage (from lm_system/):
  poetry run python eval_model_on_train.py <model_name> <dataset_name>

Examples:
  poetry run python eval_model_on_train.py ngram-5-loremipsum-whitespace loremipsum
  poetry run python eval_model_on_train.py ngram-5-harry-potter-unigram harry-potter

Model names: see training CLI output or ../generated/models/config/*.yaml (trained_model_name).
See EXPERIMENTS.md and reports/loremipsum_full_report.html for full grids.
"""
import sys
from lm_system.models.model import Model


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python eval_model_on_train.py <model_name> <dataset_name>")
        print("Example: python eval_model_on_train.py ngram-6-loremipsum-whitespace loremipsum")
        sys.exit(1)
    model_name = sys.argv[1]
    dataset_name = sys.argv[2]

    model = Model.from_pretrained(model_name)
    tokenizer = model.tokenizer

    metrics = model.evaluate(
        dataset_name=dataset_name,
        tokenizer=tokenizer,
        split="train",
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
    )

    print(f"Evaluation on TRAIN split for model '{model_name}' on dataset '{dataset_name}':")
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
