# Harry-Potter – Unigram & WordPiece with N-gram + FFNN (Train-Split Perplexity)

Train **Unigram** and **WordPiece** on `harry-potter`, then **N-gram** and **FFNN** for each, and evaluate on the **train split** with [`eval_model_on_train.py`](eval_model_on_train.py).

> Uses the preprocessed harry-potter corpus under `datasets/harry-potter/` (large; long CPU runs).

---

## Option A — Automated (recommended)

From `lm_system/`:

```bash
poetry run python run_harry_potter_unigram_wordpiece_experiment.py
```

This script:

1. Trains both tokenizers  
2. Trains N-gram + FFNN for each (discovers real tokenizer names from `generated/tokenizers/config/`)  
3. Evaluates all four models (reads `trained_model_name` from `generated/models/config/`)  
4. Prints a 2×2 perplexity table and completion status  

---

## Option B — Manual commands

### 1. Setup

```powershell
cd path\to\project-lm-ss25\lm_system
$DATASET = "harry-potter"
$MAX_SIZE = 50000
```

### 2. Train tokenizers

```powershell
poetry run python -m lm_system.train tokenizers train --dataset $DATASET --max-size $MAX_SIZE --min-freq 1 unigram
poetry run python -m lm_system.train tokenizers train --dataset $DATASET --max-size $MAX_SIZE --min-freq 1 wordpiece
poetry run python -m lm_system.train tokenizers available
```

Record exact names, e.g.:

- `unigram-harry-potter-47838` (vocab may be **less than** max-size)  
- `wordpiece-harry-potter-50000`

Set variables (replace with your names):

```powershell
$UNIGRAM_TOK = "unigram-harry-potter-47838"
$WORDPIECE_TOK = "wordpiece-harry-potter-50000"
```

### 3. Train models

**Unigram:**

```powershell
poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $UNIGRAM_TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $UNIGRAM_TOK --context-size 5
```

Expected names:

- N-gram: `ngram-5-harry-potter-unigram`  
- FFNN: `ffnn-5-harry-potter-<FULL_TOKENIZER_NAME>-tanh-<VOCAB>`  
  Example: `ffnn-5-harry-potter-unigram-harry-potter-47838-tanh-47838`

**WordPiece:**

```powershell
poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $WORDPIECE_TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $WORDPIECE_TOK --context-size 5
```

Expected names:

- `ngram-5-harry-potter-wordpiece`  
- `ffnn-5-harry-potter-wordpiece-harry-potter-50000-tanh-50000` (adjust vocab suffix to match your tokenizer)

Confirm from training output or `../generated/models/config/*.yaml` → `trained_model_name`.

### 4. Evaluate (train split)

```powershell
poetry run python eval_model_on_train.py <MODEL_NAME> $DATASET
```

Examples (replace with your exact names):

```powershell
poetry run python eval_model_on_train.py ngram-5-harry-potter-unigram $DATASET
poetry run python eval_model_on_train.py ffnn-5-harry-potter-unigram-harry-potter-47838-tanh-47838 $DATASET
poetry run python eval_model_on_train.py ngram-5-harry-potter-wordpiece $DATASET
poetry run python eval_model_on_train.py ffnn-5-harry-potter-wordpiece-harry-potter-50000-tanh-50000 $DATASET
```

---

## 5. Report table

| Model \\ Tokenizer | Unigram | WordPiece |
|--------------------|---------|-----------|
| **N-gram (n=5, stupid_backoff)** | ppl from eval | ppl from eval |
| **FFNN (context 5)** | ppl from eval | ppl from eval |

Comparable to [loremipsum_full_report.html](reports/loremipsum_full_report.html); harry-potter N-gram ppl will typically be **much higher** than on loremipsum.

See also [EXPERIMENTS.md](EXPERIMENTS.md).
