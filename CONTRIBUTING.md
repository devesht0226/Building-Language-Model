# Contributing & project pipeline

This document explains **how the LM system works end-to-end**, what was implemented for **stored preprocessing** and the **training/evaluation pipeline**, and how to extend or verify the project before merging.

For quick commands, see [README.md](README.md). For experiment grids, see [lm_system/EXPERIMENTS.md](lm_system/EXPERIMENTS.md).

---

## End-to-end pipeline

```mermaid
flowchart LR
  subgraph data [Data layer]
    RAW["datasets/.../raw/"]
    PRE["datasets/.../preprocessed/"]
    RAW -->|first load| PP[Preprocessor]
    PP -->|save once| PRE
    PRE -->|later loads| DS[Dataset classes]
  end

  subgraph train [Training]
    DS --> TOK[Tokenizer train]
    TOK --> TCFG["generated/tokenizers/config"]
    TCFG --> MOD[Model train N-gram / FFNN / RNN]
    MOD --> MCFG["generated/models/config"]
  end

  subgraph eval [Evaluation]
    MCFG --> EVAL[eval_model_on_train.py]
    EVAL --> LOGS["logs/ perplexity"]
  end

  subgraph serve [Optional]
    MCFG --> API[FastAPI main.py]
    API --> WEB[web UI]
  end
```

**In one sentence:** raw text is preprocessed **once** and stored on disk; datasets load that file; tokenizers and models train from streaming `(prefix, target)` pairs; evaluation reads saved `trained_model_name` configs; the API serves generation from the same artifacts.

---

## Major contributions (summary)

### 1. Stored preprocessed datasets (preprocessing architecture)

**Problem:** Large corpora were re-preprocessed on every run, were slow to load, and risked double-wrapping `<BOS>` / `<EOS>` during training.

**Solution:** Preprocess each dataset **once**, persist under a fixed path, and reuse. Small datasets use in-memory paragraph preprocessing; large and multi-file datasets use **chunked** preprocessing with checkpoint, overlap, progress tracking, and validation.

| Component | File | Responsibility |
|-----------|------|----------------|
| Storage API | `lm_system/src/lm_system/processing/preprocessed_datasets.py` | Paths, `is_preprocessed`, load/save, info helpers |
| Dataset integration | `lm_system/src/lm_system/processing/dataset.py` | Every active dataset: check → load preprocessed **or** preprocess & save |
| Paragraph pipeline | `lm_system/src/lm_system/processing/preprocessor.py` | 20-step `ParagraphPreprocessor`, dataset-specific **Step 18** rules |
| Large / multi-file | `lm_system/src/lm_system/processing/chunked_preprocessor.py` | Chunked single- and multi-file runs, memory limits, overlap |
| Progress & checkpoint | `lm_system/src/lm_system/processing/preprocessing_tracking.py` | `ProgressTracker`, checkpoint with `overlap_paragraphs` |
| Validation | `lm_system/src/lm_system/processing/preprocessing_validation.py` | `validate_output`, BOS/EOS checks |
| Verification tool | `check_stored_preprocessed.py` (repo root) | List which datasets are preprocessed vs missing |

**Storage layout (on disk, gitignored under `datasets/`):**

```
datasets/<name>/
  raw/                          # source text
    <name>.txt                  # or multiple .txt (finewiki, gutenberg-books)
  preprocessed/
    <name>.txt                  # one paragraph per line: <BOS> ... <EOS>
    .<name>_checkpoint.json     # resume during chunked runs
    .<name>_progress.json       # ProgressTracker output
    .<name>_statistics.json     # run statistics after chunked preprocess
```

**Load flow (every active dataset class):**

1. If `is_preprocessed(name)` → read `preprocessed/<name>.txt` (load or stream for very large files).
2. Else → read `raw/`, run paragraph or chunked preprocessor, `save_preprocessed_dataset`, then load.
3. `StreamingDataset` uses preprocessed lines **as-is** (no second BOS/EOS pass).

**Dataset-specific behavior:**

| Dataset type | Examples | Preprocessing mode |
|--------------|----------|-------------------|
| Small | `loremipsum`, `shakespeare`, `harry-potter` | In-memory paragraph preprocessor → save |
| Large single file | `wikipedia`, `gutenberg` | Chunked if raw &gt; 500 MB; else in-memory |
| Multi-file | `finewiki`, `gutenberg-books` | `preprocess_multiple_files_chunked` with sorted parts, checkpoint, validation |

**Paragraph pipeline highlights (`preprocessor.py`):**

- Constants for min/max paragraph length, BOS/EOS tokens, split/merge thresholds.
- **Step 18:** dataset-specific cleanup (Shakespeare rules vs FineWiki-style metadata/URL/table stripping for other corpora).
- Public API: `preprocess(text, dataset_name=..., skip_metadata_removal=...)` used by chunked code.
- `get_preprocessor(dataset_name)` — single entry for chunked and dataset classes.

**Chunked preprocessing highlights (`chunked_preprocessor.py`):**

- `preprocess_large_file_chunked` — one huge raw file.
- `preprocess_multiple_files_chunked` — Finewiki parts or Gutenberg books (numeric ID sort).
- Batch processing with overlap between chunks; checkpoint resume; `ProgressTracker` per file.
- `skip_metadata_removal` for special corpus names (e.g. gutenberg “big” variants).

**Verify preprocessing locally:**

```bash
# From project-lm-ss25/
python check_stored_preprocessed.py
python check_stored_preprocessed.py --init   # slower: try loading each dataset
```

Deep technical write-up: [STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md](STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md).

---

### 2. Training and evaluation pipeline (code & tooling)

**CLI training** (`lm_system/src/lm_system/train.py`):

```bash
cd lm_system
poetry run python -m lm_system.train tokenizers train --dataset <name> --max-size <N> --min-freq 1 <type>
poetry run python -m lm_system.train models ngram  --dataset <name> --tokenizer <tok_name> --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn  --dataset <name> --tokenizer <tok_name> --context-size 5
poetry run python -m lm_system.train models rnn    --dataset <name> --tokenizer <tok_name> ...
```

Artifacts (gitignored):

- Tokenizers → `generated/tokenizers/config/<name>.yaml`
- Models → `generated/models/config/<trained_model_name>.yaml` + weights under `generated/models/<type>/`

**Fixes required for a reliable train → evaluate loop:**

| Area | Change |
|------|--------|
| Tokenizer BPE | Literal merge replacement in `re.sub` (avoid bad escape / wrong substitution) |
| Tokenizer BPE | `SpecialTokens` checked via enum **values** |
| Tokenizer WordPiece | `word_freqs.get(word, 0) + 1` after pruning (avoid `KeyError`) |
| Tokenizer hot path | Removed debug `print` from `__call__` and rule-based `_tokenize` |
| Model load | `trained_model_name` in saved YAML; `skip_keys` in `model.py` so FFNN/RNN init works |
| N-gram config | Writes `trained_model_name` on train for `Model.from_pretrained` |
| Settings | Generic `settings.yaml` + `settings.yaml.example`; auto-detect `project-lm-ss25` in `settings.py` |

**Evaluation (train split, comparable small-data experiments):**

```bash
cd lm_system
poetry run python eval_model_on_train.py <trained_model_name> <dataset>
```

- Uses `split="train"`, `train_ratio=0.8`, `val_ratio=0.1`, `seed=42`.
- Document in reports that this is **train-split** perplexity (not held-out test).

**Automation & experiments:**

| Script / doc | Purpose |
|--------------|---------|
| `eval_model_on_train.py` | Single eval entry point |
| `run_harry_potter_unigram_wordpiece_experiment.py` | Tokenizers + 4 models + 2×2 table for harry-potter |
| `lm_system/EXPERIMENTS.md` | Index of all experiment plans |
| `lm_system/reports/loremipsum_full_report.html` | Full 5×3 loremipsum results (N-gram ppl &lt; 10 on train) |

**Validated experiment (loremipsum):** 5 tokenizers × 3 model types; N-gram (n=5, stupid_backoff) perplexity **&lt; 10** on train split for all tokenizers. FFNN/RNN remain high on tiny data (expected).

---

### 3. Streaming and training data shape

- Datasets expose documents as lines with BOS/EOS already applied in preprocessed storage.
- `StreamingDataset` yields `(prefix, target)` token sequences for N-gram / FFNN / RNN training with truncation and padding parameters passed through the CLI.
- Transition toward `torch.utils.data.Dataset` / streaming-first loading is integrated in `dataset.py` for active corpora.

---

## Model and tokenizer naming

Use exact names from training output or config YAML.

| Kind | Pattern (examples) |
|------|---------------------|
| Tokenizer | `whitespace-loremipsum-231`, `unigram-harry-potter-47838` |
| N-gram | `ngram-5-loremipsum-whitespace`, `ngram-5-harry-potter-unigram` |
| FFNN | `ffnn-5-loremipsum-whitespace-loremipsum-231-tanh-231` (includes **full** tokenizer name) |
| RNN | `rnn-256-loremipsum-whitespace-loremipsum-231-gru-231` |

Discover after training:

```bash
ls ../generated/tokenizers/config/
ls ../generated/models/config/
# or
poetry run python -m lm_system.train tokenizers available
```

---

## How to contribute

### Before you start

1. `cd lm_system && poetry install`
2. Copy `src/lm_system/settings.yaml.example` → `settings.yaml` only if auto-detect fails.
3. Run `python check_stored_preprocessed.py` from repo root.

### Adding a new dataset

1. Add raw data under `datasets/<name>/raw/`.
2. Implement or extend a class in `dataset.py` using the **check preprocessed → load or preprocess & save** pattern.
3. If raw is large or multi-file, call `chunked_preprocessor` with checkpoint and validation enabled.
4. Register the name in `check_stored_preprocessed.py` active list.
5. Document commands in `lm_system/EXPERIMENTS.md` or a new plan `.md`.

### Adding training / eval steps

1. Prefer extending `lm_system.train` CLI over one-off scripts.
2. Use `eval_model_on_train.py` for perplexity on train split.
3. Do not commit `generated/`, `datasets/`, or `logs/`.

### Code style

- Match existing patterns in `processing/` and `models/`.
- Use `logger` from `lm_system.settings` (`MODULE_LOG`), not `print`, in library code.
- CLI scripts may `print` user-facing tables and status.
- Run tests: `cd lm_system && poetry run pytest`.

### Pull request checklist

- [ ] No secrets or personal paths in `settings.yaml`
- [ ] `git status` shows no `datasets/`, `generated/`, `logs/` staged
- [ ] Preprocessing: if you changed `dataset.py` / preprocessor, run `check_stored_preprocessed.py`
- [ ] Training: smoke-test one tokenizer + one model on `loremipsum`
- [ ] Eval: `eval_model_on_train.py` finds `trained_model_name`
- [ ] Update [EXPERIMENTS.md](lm_system/EXPERIMENTS.md) or plan doc if commands change

---

## What not to commit

| Path | Reason |
|------|--------|
| `datasets/` | Raw and preprocessed corpora (large) |
| `generated/` | Trained tokenizer/model weights and configs |
| `logs/` | Perplexity and training logs |
| Personal `settings.yaml` | Machine-specific paths (use `.example` + auto-detect) |
| `.coverage`, `htmlcov/`, `__pycache__/` | Local tooling output |

Optional local-only helpers (root `.bat`, draft `.html`) are not part of the canonical pipeline; use Poetry commands in [README.md](README.md).

---

## Related documentation

| Document | Content |
|----------|---------|
| [README.md](README.md) | Quick start, push checklist |
| [STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md](STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md) | File-by-file preprocessing changes |
| [lm_system/README.md](lm_system/README.md) | Package usage, API, coverage |
| [lm_system/EXPERIMENTS.md](lm_system/EXPERIMENTS.md) | Experiment index |
| [documentation/datasets-preprocessing.md](documentation/datasets-preprocessing.md) | Course notes / research |
| [documentation/student-progress-summary.md](documentation/student-progress-summary.md) | Timeline of contributions |

---

## Contact / course context

This is the WS25 language modeling project (`project-lm-ss25`). For team membership see [README.md](README.md). For merge conflicts or course infrastructure (Ceph, Slurm, registry), follow lab documentation and `lm_system/README.md` Docker section.
