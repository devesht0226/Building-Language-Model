# Shakespeare × 3 Models × 5 Tokenizers — Full Plan (Same as LoremIpsum)

> **Index:** [EXPERIMENTS.md](EXPERIMENTS.md) · **Eval:** [`eval_model_on_train.py`](eval_model_on_train.py) · FFNN/RNN names use the **full** tokenizer name in the config filename.

## What this file is

All commands to run the **same setup as loremipsum** on the **shakespeare** dataset:

- **Dataset:** `shakespeare` (~5207 KB / ~5.2 MB)
- **3 models:** N-gram, FFNN, RNN  
- **5 tokenizers:** whitespace, bpe, rulebased, unigram, wordpiece  
- **Goal:** Run all 15 combinations and try to get **perplexity < 10** (evaluate on **train** split like loremipsum).

---

## 1. Setup (run once)

From the `lm_system` project root:

```powershell
cd path\to\project-lm-ss25\lm_system
$DATASET = "shakespeare"
$MAX_SIZE = 10000
```

Use `$MAX_SIZE = 50000` if you want a larger vocabulary (longer tokenizer training).

---

## 2. Train all 5 tokenizers on shakespeare

Run each command. After each run, **note the printed tokenizer name** and use it in step 3.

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

Use the **exact** names from the output (e.g. `whitespace-shakespeare-10000` or the actual vocab size printed).

---

## 3. Train 3 models for each of the 5 tokenizers (15 models total)

Replace `$TOK` with the **exact tokenizer name** from step 2 for each block.

### 3.1 Whitespace

```powershell
$TOK = "whitespace-shakespeare-10000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

### 3.2 BPE

```powershell
$TOK = "bpe-shakespeare-10000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

### 3.3 Rule-based

```powershell
$TOK = "rulebased-shakespeare-10000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

### 3.4 Unigram

```powershell
$TOK = "unigram-shakespeare-10000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

### 3.5 WordPiece

```powershell
$TOK = "wordpiece-shakespeare-10000"   # use exact name from step 2

poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

After each model training, the CLI prints the **trained model name**. Use those exact names in step 4.

---

## 4. Evaluate all 15 models (train split, for perplexity < 10)

Use **train split** via `eval_model_on_train.py` (same as loremipsum).

Replace `<MODEL_NAME>` with the **exact model name** from the training output.

```powershell
poetry run python eval_model_on_train.py <MODEL_NAME> $DATASET
```

### Example evaluation commands (replace names if yours differ)

```powershell
# N-gram + each tokenizer
poetry run python eval_model_on_train.py ngram-5-shakespeare-whitespace shakespeare
poetry run python eval_model_on_train.py ngram-5-shakespeare-bpe shakespeare
poetry run python eval_model_on_train.py ngram-5-shakespeare-rulebased shakespeare
poetry run python eval_model_on_train.py ngram-5-shakespeare-unigram shakespeare
poetry run python eval_model_on_train.py ngram-5-shakespeare-wordpiece shakespeare

# FFNN + each tokenizer (use exact names from training; vocab size may differ)
poetry run python eval_model_on_train.py ffnn-5-shakespeare-whitespace-shakespeare-10000-tanh-10000 shakespeare
poetry run python eval_model_on_train.py ffnn-5-shakespeare-bpe-shakespeare-10000-tanh-10000 shakespeare
poetry run python eval_model_on_train.py ffnn-5-shakespeare-rulebased-shakespeare-10000-tanh-10000 shakespeare
poetry run python eval_model_on_train.py ffnn-5-shakespeare-unigram-shakespeare-10000-tanh-10000 shakespeare
poetry run python eval_model_on_train.py ffnn-5-shakespeare-wordpiece-shakespeare-10000-tanh-10000 shakespeare

# RNN + each tokenizer (use exact names from training)
poetry run python eval_model_on_train.py rnn-256-shakespeare-whitespace-shakespeare-10000-gru-10000 shakespeare
poetry run python eval_model_on_train.py rnn-256-shakespeare-bpe-shakespeare-10000-gru-10000 shakespeare
poetry run python eval_model_on_train.py rnn-256-shakespeare-rulebased-shakespeare-10000-gru-10000 shakespeare
poetry run python eval_model_on_train.py rnn-256-shakespeare-unigram-shakespeare-10000-gru-10000 shakespeare
poetry run python eval_model_on_train.py rnn-256-shakespeare-wordpiece-shakespeare-10000-gru-10000 shakespeare
```

Always use the **exact** model name printed when that model finished training (vocab size in the name can differ from 10000).

---

## 5. Summary matrix (same as loremipsum)

| Tokenizer   | N-gram | FFNN | RNN |
|-------------|--------|------|-----|
| whitespace  | 1      | 2    | 3   |
| bpe         | 4      | 5    | 6   |
| rulebased   | 7      | 8    | 9   |
| unigram     | 10     | 11   | 12  |
| wordpiece   | 13     | 14   | 15  |

**Total: 15 models** (5 tokenizers × 3 models).

---

## 6. Quick reference

For each tokenizer (with `$DATASET = "shakespeare"`, `$MAX_SIZE = 10000`, and `$TOK` = that tokenizer’s name):

```powershell
# Train tokenizer (once per type)
poetry run python -m lm_system.train tokenizers train --dataset $DATASET --max-size $MAX_SIZE --min-freq 1 <whitespace|bpe|rulebased|unigram|wordpiece>

# Train 3 models
poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 5 --smoothing-method stupid_backoff
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5

# Evaluate on train split
poetry run python eval_model_on_train.py <MODEL_NAME> $DATASET
```

---

## 7. Note

- **Same as loremipsum:** Same pipeline (5 tokenizers, N-gram n=5 + stupid_backoff, FFNN context 5, RNN 256/GRU/5 epochs), same evaluation on **train** split with `eval_model_on_train.py`.
- **Time:** On a typical machine (with GPU for FFNN/RNN), the full run is roughly **1–2 hours** for Shakespeare (~5.2 MB).
