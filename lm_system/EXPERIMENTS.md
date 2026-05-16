# Experiments index

Ordered guides for training tokenizers, models, and evaluating perplexity. All eval steps use [**eval_model_on_train.py**](eval_model_on_train.py) (train split).

## Completed / validated

| Dataset | Tokenizers | Models | Report |
|---------|------------|--------|--------|
| **loremipsum** | whitespace, bpe, rulebased, unigram, wordpiece | ngram, ffnn, rnn (15 combos) | [reports/loremipsum_full_report.html](reports/loremipsum_full_report.html) |

Plan with exact commands: [SMALL_DATASET_ALL_TOKENIZERS_PLAN.md](SMALL_DATASET_ALL_TOKENIZERS_PLAN.md)

**Result:** N-gram (n=5, stupid_backoff) perplexity **&lt; 10** on train split for every tokenizer. FFNN/RNN are much higher on this tiny corpus (expected).

## Harry-potter subset

| Tokenizers | Models | Automation |
|------------|--------|------------|
| unigram, wordpiece | ngram (n=5), ffnn (context 5) | [run_harry_potter_unigram_wordpiece_experiment.py](run_harry_potter_unigram_wordpiece_experiment.py) |

Manual commands: [HARRYPOTTER_UNIGRAM_WORDPIECE_NGRAM_FFNN.md](HARRYPOTTER_UNIGRAM_WORDPIECE_NGRAM_FFNN.md)

**Notes**

- Unigram vocab size may be **below** `--max-size` (e.g. `unigram-harry-potter-47838` instead of `50000`). Always use names from `tokenizers available` or `generated/tokenizers/config/`.
- FFNN names include the **full** tokenizer name, e.g. `ffnn-5-harry-potter-unigram-harry-potter-47838-tanh-47838`.
- Large corpus: expect **hours** on CPU; N-gram ppl in tens–hundreds; FFNN unlikely to reach &lt; 10.

## Planned (commands only)

| Dataset | Plan file | Grid |
|---------|-----------|------|
| **shakespeare** | [SHAKESPEARE_ALL_TOKENIZERS_PLAN.md](SHAKESPEARE_ALL_TOKENIZERS_PLAN.md) | 5 tokenizers × 3 models |
| **wikipedia** | [WIKIPEDIA_ALL_TOKENIZERS_PLAN.md](WIKIPEDIA_ALL_TOKENIZERS_PLAN.md) | 5 tokenizers × 3 models |

## Discovering trained names

```bash
poetry run python -m lm_system.train tokenizers available
poetry run python -m lm_system.train models available   # if implemented
```

Or inspect gitignored configs:

- `../generated/tokenizers/config/*.yaml`
- `../generated/models/config/*.yaml` → field `trained_model_name`

## Evaluation convention

```bash
poetry run python eval_model_on_train.py <MODEL_NAME> <DATASET>
```

Uses **train** split only. State this in reports when comparing to the “perplexity &lt; 10” goal on small data.
