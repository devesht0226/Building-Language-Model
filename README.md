# Building Language Model

**End-to-end language modeling system** — preprocess text once, train five tokenizer types, train N-gram / FFNN / RNN models, evaluate perplexity, and serve generation via FastAPI and a web UI.

> Course project (WS25). Clone this repo as `Building-Language-Model` (or any folder name); paths auto-detect from `lm_system/`.

[![Repository](https://img.shields.io/badge/GitHub-Building--Language--Model-blue)](https://github.com/devesht0226/Building-Language-Model)

## Repository layout

| Path | Description |
|------|-------------|
| [`lm_system/`](lm_system/) | Core Python package (Poetry), training CLI, models, tokenizers, preprocessing |
| [`web/`](web/) | Web interface for the LM system |
| [`documentation/`](documentation/) | Project report material, meeting minutes, technical notes |
| [`material/`](material/) | Papers, presentations, tutorials |
| [`check_stored_preprocessed.py`](check_stored_preprocessed.py) | Utility: which datasets are already preprocessed on disk |

## Quick start

### 1. Install

```bash
cd lm_system
poetry install
poetry shell
```

### 2. Configuration

Paths are **auto-detected** to the repository root (folder containing `lm_system/`) when `settings.yaml` has no valid `base_path` / `data_path`.

For a manual override, copy the example file:

```bash
cp src/lm_system/settings.yaml.example src/lm_system/settings.yaml
# Edit base_path and data_path for your machine
```

Do **not** commit machine-specific `settings.yaml` changes. Use:

```bash
git update-index --assume-unchanged lm_system/src/lm_system/settings.yaml
```

### 3. Check datasets

From the repo root:

```bash
python check_stored_preprocessed.py
```

Raw and preprocessed data live under `datasets/` (gitignored). See [STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md](STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md).

### 4. Train and evaluate

All commands below run from **`lm_system/`**:

```bash
# List tokenizers
poetry run python -m lm_system.train tokenizers available

# Train a tokenizer (example)
poetry run python -m lm_system.train tokenizers train --dataset loremipsum --max-size 500 --min-freq 1 whitespace

# Train N-gram model
poetry run python -m lm_system.train models ngram --dataset loremipsum --tokenizer <TOKENIZER_NAME> --n 5 --smoothing-method stupid_backoff

# Evaluate on train split (perplexity)
poetry run python eval_model_on_train.py <MODEL_NAME> <DATASET>
```

Full experiment grids and automation: [`lm_system/README.md`](lm_system/README.md) and [`lm_system/EXPERIMENTS.md`](lm_system/EXPERIMENTS.md).

### 5. API and web UI

```bash
# Backend (from lm_system/)
poetry run fastapi dev src/lm_system/main.py --port 8080

# Frontend — see web/README.md
```

## Experiments and results

| Dataset | Scope | Status | Report / plan |
|---------|--------|--------|----------------|
| **loremipsum** | 5 tokenizers × 3 model types | Trained; N-gram ppl &lt; 10 on **train** split | [lm_system/reports/loremipsum_full_report.html](lm_system/reports/loremipsum_full_report.html) |
| **harry-potter** | Unigram + WordPiece; N-gram + FFNN | Plan + automation script | [lm_system/HARRYPOTTER_UNIGRAM_WORDPIECE_NGRAM_FFNN.md](lm_system/HARRYPOTTER_UNIGRAM_WORDPIECE_NGRAM_FFNN.md) |
| **shakespeare** / **wikipedia** | Full 5×3 grid (commands only) | Not fully run | Plans in `lm_system/` |

**Evaluation note:** `eval_model_on_train.py` uses the **train** split by design (same as course perplexity experiments on small data). Report that clearly; it is not a held-out test score.

**Automated harry-potter pipeline:**

```bash
cd lm_system
poetry run python run_harry_potter_unigram_wordpiece_experiment.py
```

## Implementation highlights (recent fixes)

- **BPE:** literal merge replacement in `re.sub` (no bad escape errors).
- **BPE / WordPiece:** correct `SpecialTokens` handling; WordPiece frequency map safe after pruning.
- **Models:** `trained_model_name` in saved configs; load/evaluate via `Model.from_pretrained`.
- **Tokenizer:** removed debug `print` calls from the hot path.
- **Settings:** generic `settings.yaml` + `settings.yaml.example`; auto path detection in `settings.py`.

## What not to commit

These are in [`.gitignore`](.gitignore):

- `datasets/` — raw and preprocessed corpora  
- `generated/` — trained tokenizer and model artifacts  
- `logs/` — training and evaluation logs  
- `__pycache__/`, `.coverage`, `htmlcov/`, `.env`

Optional local helpers at repo root (`.bat`, `.ps1`, draft `.html`) are **not** required for the pipeline; prefer the Poetry commands above.

## Author & contributions

**Maintainer:** [Devesh Thotakura](https://github.com/devesht0226) — stored preprocessing pipeline (chunked large corpora), dataset integration, training/evaluation tooling, and experiment documentation.

Originally developed as a **WS25 group project** (Language Modeling, University of Weimar) with teammates; this repository highlights the full system and my preprocessing + pipeline work. See [**CONTRIBUTING.md**](CONTRIBUTING.md) for architecture and [**documentation/student-progress-summary.md**](documentation/student-progress-summary.md) for a concise activity log.

## Further reading

- [**CONTRIBUTING.md**](CONTRIBUTING.md) — **full pipeline**, preprocessing architecture, training/eval flow, PR checklist  
- [lm_system/README.md](lm_system/README.md) — package details, coverage, experiments  
- [lm_system/EXPERIMENTS.md](lm_system/EXPERIMENTS.md) — index of all experiment plans  
- [STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md](STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md) — preprocessing file-by-file detail  
- [documentation/](documentation/) — course documentation  
