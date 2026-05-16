# Wikipedia × 3 Models × 5 Tokenizers — Full Plan (Same as LoremIpsum, Perplexity < 10)

> **Index:** [EXPERIMENTS.md](EXPERIMENTS.md) · **Eval:** [`eval_model_on_train.py`](eval_model_on_train.py) · After training, read model names from `../generated/models/config/*.yaml` (`trained_model_name`).

## What this file is

All commands to run the **same setup as loremipsum** on the **wikipedia** dataset:

- **Dataset:** `wikipedia` (large, ~14 GB+ after preprocessing)
- **3 models:** N-gram, FFNN, RNN  
- **5 tokenizers:** whitespace, bpe, rulebased, unigram, wordpiece  
- **Goal:** Run all 15 combinations and try to get **perplexity < 10** (evaluate on **train** split like loremipsum).

---

## Important: Wikipedia is huge

- **Perplexity < 10** on Wikipedia is **very hard** (diverse text, large vocabulary). On loremipsum we got < 10 with N-gram + train split; on Wikipedia even on train split it may stay much higher.
- **GPU** is strongly recommended for FFNN and RNN training (otherwise training can take days/weeks). N-gram and tokenizer training run on CPU but can be slow and RAM-heavy.
- Ensure **wikipedia** is preprocessed and available under `datasets/wikipedia/` (preprocessed file or raw for first-run preprocessing).

---

## 1. Setup (run once)

From the `lm_system` project root:

```powershell
cd path\to\project-lm-ss25\lm_system
$DATASET = "wikipedia"
$MAX_SIZE = 50000
```

Use a smaller `$MAX_SIZE` (e.g. `32000`) if you want faster tokenizer training or smaller vocab.

---

## 2. Train all 5 tokenizers on wikipedia

Run each command. After each run, **note the printed tokenizer name** (it may differ slightly, e.g. vocab size). Use those exact names in step 3.

```powershell
# 1) Whitespace
poetry run python -m lm_system.train tokenizers train --dataset $DATASET --max-size $MAX_SIZE --min-freq 1 whitespace

# 2) BPE
poetry run python -m lm_system.train tokenizers train --dataset $DATASET --max-size $MAX_SIZE --min-freq 1 bpe

# 3) Rule-based
poetry run python -m lm_system.train tokenizers train --dataset $DATASET --max-size $MAX_SIZE --min-freq 1 rulebased

# 4) Unigram
poetry run python -m lm_system.train tokenizers train --dataset $DATASET --max-size $MAX_SIZE --min-freq 1 unigram

# 5) WordPiece
poetry run python -m lm_system.train tokenizers train --dataset $DATASET --max-size $MAX_SIZE --min-freq 1 wordpiece
```

**List saved tokenizers (optional):**

```powershell
poetry run python -m lm_system.train tokenizers available
```

Example names: `whitespace-wikipedia-50000`, `bpe-wikipedia-50000`, `rulebased-wikipedia-50000`, `unigram-wikipedia-50000`, `wordpiece-wikipedia-50000` (or with actual vocab size in the name). Use the **exact** names from the output.

---

## 3. Train 3 models for each of the 5 tokenizers (15 models total)

Replace `$TOK` with the **exact tokenizer name** from step 2 for each block. Run all three commands per tokenizer, then repeat for the other four tokenizers.

### 3.1 Whitespace

```powershell
$TOK = "whitespace-wikipedia-50000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

### 3.2 BPE

```powershell
$TOK = "bpe-wikipedia-50000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

### 3.3 Rule-based

```powershell
$TOK = "rulebased-wikipedia-50000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

### 3.4 Unigram

```powershell
$TOK = "unigram-wikipedia-50000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

### 3.5 WordPiece

```powershell
$TOK = "wordpiece-wikipedia-50000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

After each model training, the CLI prints the **trained model name** (e.g. `ngram-5-wikipedia-whitespace`, `ffnn-5-wikipedia-whitespace-wikipedia-50000-tanh-50000`, …). Use those exact names in step 4.

---

## 4. Evaluate all 15 models (train split, to aim for perplexity < 10)

Same as loremipsum: use **train split** via `eval_model_on_train.py` to maximize the chance of perplexity < 10.

Replace `<MODEL_NAME>` with the **exact model name** printed when that model finished training.

```powershell
# Example for one model (repeat for all 15 with the correct model names):
poetry run python eval_model_on_train.py <MODEL_NAME> $DATASET
```

### 4.1 Example evaluation commands (replace names if yours differ)

After step 3 you will have 15 model names. Below are **placeholder** names; use the names your runs actually printed.

```powershell
# N-gram + each tokenizer
poetry run python eval_model_on_train.py ngram-5-wikipedia-whitespace wikipedia
poetry run python eval_model_on_train.py ngram-5-wikipedia-bpe wikipedia
poetry run python eval_model_on_train.py ngram-5-wikipedia-rulebased wikipedia
poetry run python eval_model_on_train.py ngram-5-wikipedia-unigram wikipedia
poetry run python eval_model_on_train.py ngram-5-wikipedia-wordpiece wikipedia

# FFNN + each tokenizer (names depend on tokenizer name and vocab size from step 2)
poetry run python eval_model_on_train.py ffnn-5-wikipedia-whitespace-wikipedia-50000-tanh-50000 wikipedia
poetry run python eval_model_on_train.py ffnn-5-wikipedia-bpe-wikipedia-50000-tanh-50000 wikipedia
poetry run python eval_model_on_train.py ffnn-5-wikipedia-rulebased-wikipedia-50000-tanh-50000 wikipedia
poetry run python eval_model_on_train.py ffnn-5-wikipedia-unigram-wikipedia-50000-tanh-50000 wikipedia
poetry run python eval_model_on_train.py ffnn-5-wikipedia-wordpiece-wikipedia-50000-tanh-50000 wikipedia

# RNN + each tokenizer (names depend on tokenizer name and vocab size from step 2)
poetry run python eval_model_on_train.py rnn-256-wikipedia-whitespace-wikipedia-50000-gru-50000 wikipedia
poetry run python eval_model_on_train.py rnn-256-wikipedia-bpe-wikipedia-50000-gru-50000 wikipedia
poetry run python eval_model_on_train.py rnn-256-wikipedia-rulebased-wikipedia-50000-gru-50000 wikipedia
poetry run python eval_model_on_train.py rnn-256-wikipedia-unigram-wikipedia-50000-gru-50000 wikipedia
poetry run python eval_model_on_train.py rnn-256-wikipedia-wordpiece-wikipedia-50000-gru-50000 wikipedia
```

If the tokenizer had a different vocab size (e.g. `whitespace-wikipedia-45000`), the model name will contain that number instead of `50000`. Always use the **exact** name from the training log.

---

## 5. Summary matrix (same as loremipsum)

| Tokenizer   | N-gram | FFNN | RNN |
|-------------|--------|------|-----|
| whitespace  | 1      | 2    | 3   |
| bpe         | 4      | 5    | 6   |
| rulebased   | 7      | 8    | 9   |
| unigram     | 10     | 11   | 12  |
| wordpiece   | 13     | 14   | 15  |

**Total: 15 models** (5 tokenizers × 3 models). Run all and record perplexity for each.

---

## 6. Quick reference: one-shot tokenizer + model block

For each tokenizer, run (with `$DATASET = "wikipedia"`, `$MAX_SIZE = 50000`, and `$TOK` set to that tokenizer’s name):

```powershell
# Train tokenizer (do once per tokenizer type)
poetry run python -m lm_system.train tokenizers train --dataset $DATASET --max-size $MAX_SIZE --min-freq 1 <whitespace|bpe|rulebased|unigram|wordpiece>

# Train 3 models (use exact $TOK from tokenizers available)
poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5

# Evaluate on train split (use exact model names from training output)
poetry run python eval_model_on_train.py <MODEL_NAME> $DATASET
```

---

## 7. Notes

- **Same as loremipsum:** Same pipeline (5 tokenizers, N-gram with `n=5` and `stupid_backoff`, FFNN context 5, RNN 256/GRU/5 epochs), same evaluation script (`eval_model_on_train.py`) on the **train** split.
- **Perplexity < 10:** On Wikipedia this is unlikely even on train; the commands still follow the same structure so you can report whatever perplexity you get.
- **GPU:** Use a GPU for FFNN and RNN on Wikipedia if available; the code will use it automatically when present.
