# lm_system

Core language modeling package: datasets, preprocessing, five tokenizer types, N-gram / FFNN / RNN models, training CLI, evaluation, generation API.

## Dependencies

Managed with [Poetry](https://python-poetry.org/):

```bash
poetry install
poetry shell
```

Add a dependency: `poetry add <package>`

## Configuration

1. Copy `src/lm_system/settings.yaml.example` → `src/lm_system/settings.yaml` if needed.  
2. If `base_path` / `data_path` are omitted or invalid, `settings.py` walks up to find **`project-lm-ss25`** and uses `datasets/` under it.  
3. Do **not** commit personal paths. Optional:

   ```bash
   git update-index --assume-unchanged src/lm_system/settings.yaml
   ```

| Setting | Purpose |
|---------|---------|
| `debug` | Extra logging/timing (`false` for normal runs) |
| `fasttext` | Embedding file for contrastive decoding |
| `origins` | CORS for the web UI |

## Training CLI

Run from this directory (`lm_system/`):

```bash
poetry run python -m lm_system.train --help
poetry run python -m lm_system.train tokenizers --help
poetry run python -m lm_system.train models --help
```

### Typical workflow

```bash
# 1. Tokenizer
poetry run python -m lm_system.train tokenizers train \
  --dataset loremipsum --max-size 500 --min-freq 1 whitespace

poetry run python -m lm_system.train tokenizers available

# 2. Model (use exact tokenizer name from above)
poetry run python -m lm_system.train models ngram \
  --dataset loremipsum --tokenizer whitespace-loremipsum-231 \
  --n 5 --smoothing-method stupid_backoff

poetry run python -m lm_system.train models ffnn \
  --dataset loremipsum --tokenizer whitespace-loremipsum-231 --context-size 5

# 3. Evaluate (train split)
poetry run python eval_model_on_train.py ngram-5-loremipsum-whitespace loremipsum
```

**Model naming**

| Type | Pattern |
|------|---------|
| N-gram | `ngram-{n}-{dataset}-{tokenizer_type}` |
| FFNN | `ffnn-{context}-{dataset}-{full_tokenizer_name}-{activation}-{vocab_size}` |
| RNN | `rnn-{hidden}-{dataset}-{tokenizer_type}-{dataset}-{vocab}-{rnn_type}-{vocab}` |

After training, configs are under `../generated/models/config/*.yaml` (gitignored). Use `trained_model_name` from the YAML or the CLI success message.

## Evaluation script

[`eval_model_on_train.py`](eval_model_on_train.py) — single entry point for train-split perplexity:

```bash
poetry run python eval_model_on_train.py <model_name> <dataset_name>
```

Evaluates with `split="train"`, `train_ratio=0.8`, `val_ratio=0.1`, `seed=42`.

## Experiment automation

| Script | Purpose |
|--------|---------|
| [`run_harry_potter_unigram_wordpiece_experiment.py`](run_harry_potter_unigram_wordpiece_experiment.py) | Train Unigram + WordPiece tokenizers, N-gram + FFNN each, eval, print 2×2 table |
| [`check_stored_preprocessed.py`](../check_stored_preprocessed.py) (repo root) | List preprocessed datasets |

Command-by-command plans: see [**EXPERIMENTS.md**](EXPERIMENTS.md).

## Results report

- [**reports/loremipsum_full_report.html**](reports/loremipsum_full_report.html) — full 5×3 loremipsum grid; N-gram perplexity &lt; 10 on train split for all tokenizers.  
- `reports/small_datasets_perplexity.html` — older draft; prefer the full report above.

## API

```bash
poetry run fastapi dev src/lm_system/main.py --port 8080
```

## Tests and coverage

From `lm_system/`:

```bash
poetry run pytest
```

With coverage (Windows / Linux):

```bash
run_coverage.bat    # Windows
./run_coverage.sh   # Linux/Mac
```

Manual: `poetry run pytest --cov=src --cov-report=html --cov-report=term-missing`  
Open `htmlcov/index.html`. Details: [COVERAGE_GUIDE.md](COVERAGE_GUIDE.md).

## Docker / Slurm

From `lm_system/`:

```bash
make build-base    # once, or when dependencies change
make build         # image with local code
make publish       # push to registry
```

Test GPU in image:

```bash
docker run registry.webis.de/code-teaching/projects/project-lm-ss25:0.0.1 \
  python3 -c "import torch; print(torch.cuda.is_available())"
```

Container working directory: `/lm_system/src/lm_system`.

## Package layout

```
src/lm_system/
  processing/     datasets, tokenizers, preprocessing, decoding
  models/         ngram, ffnn, rnn, model base
  train.py        CLI
  main.py         FastAPI
  settings.py     paths and logging
```

## Related docs

- [../CONTRIBUTING.md](../CONTRIBUTING.md) — preprocessing + pipeline (main technical guide)  
- [EXPERIMENTS.md](EXPERIMENTS.md)  
- [../STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md](../STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md)  
- [../README.md](../README.md)  
