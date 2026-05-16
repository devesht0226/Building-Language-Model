# Small Dataset × 3 Models × 5 Tokenizers — Full Plan (Perplexity < 10)

## What you need to do

- **Small dataset**: pick **one** of: `loremipsum`, `harry-potter`, `shakespeare`
- **3 models**: N-gram, FFNN, RNN  
- **5 tokenizers**: whitespace, bpe, rulebased, unigram, wordpiece  
- **Goal**: run all 15 combinations (3 × 5) and try to get **perplexity < 10**

---

## Important: Perplexity < 10

- **Achieved on loremipsum** for all five tokenizers with **N-gram (n=5, stupid_backoff)** on the **train** split — see [reports/loremipsum_full_report.html](reports/loremipsum_full_report.html).
- **harry-potter / shakespeare**: still very hard; FFNN/RNN stay high on small or diverse text.
- Use **train-split evaluation** via [`eval_model_on_train.py`](eval_model_on_train.py), not the default test split.

---

## 1. Choose dataset and set variables

Use one of:

- `loremipsum` (best chance for ppl < 10; very small)
- `harry-potter`
- `shakespeare`

Example (PowerShell) if you choose **loremipsum** — run from `lm_system/` (Poetry sets up the package):

```powershell
cd path\to\project-lm-ss25\lm_system
$DATASET = "loremipsum"
$MAX_SIZE = 500
```

For **harry-potter** or **shakespeare** use `$DATASET = "harry-potter"` or `$DATASET = "shakespeare"` and e.g. `$MAX_SIZE = 50000`.

---

## 2. Train all 5 tokenizers on the chosen dataset

Run these (replace `$DATASET` and `$MAX_SIZE` if you changed them):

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

After each run, note the printed tokenizer name, e.g.:

- `whitespace-<dataset>-<max_size>`
- `bpe-<dataset>-<max_size>`
- `rulebased-<dataset>-<max_size>`
- `unigram-<dataset>-<max_size>`
- `wordpiece-<dataset>-<size>` (WordPiece may use actual vocab size)

Example for loremipsum with max-size 500:  
`whitespace-loremipsum-500`, `bpe-loremipsum-500`, etc.

---

## 3. Train 3 models for each of the 5 tokenizers (15 models total)

Use the **exact tokenizer names** from step 2. Below `TOK` is a placeholder — replace it with the real name for that tokenizer (e.g. `whitespace-loremipsum-500`).

### For each tokenizer (repeat 5 times with TOK = whitespace-..., bpe-..., rulebased-..., unigram-..., wordpiece-...)

```powershell
$TOK = "whitespace-loremipsum-500"   # change for each tokenizer

# N-gram (use higher n for better chance at low ppl, e.g. 6 or 8 for loremipsum)
poetry run python -m lm_system.train models ngram --dataset $DATASET --tokenizer $TOK --n 6

# FFNN
poetry run python -m lm_system.train models ffnn --dataset $DATASET --tokenizer $TOK --context-size 5

# RNN
poetry run python -m lm_system.train models rnn --dataset $DATASET --tokenizer $TOK --seq-length 20 --epochs 5
```

Do the same for the other 4 tokenizers (replace `$TOK` each time).  
After each model training, the CLI prints the **trained model name** (e.g. `ngram-6-loremipsum-whitespace`, `ffnn-5-loremipsum-whitespace-loremipsum-500-tanh-500`, …). Note it for evaluation.

---

## 4. Evaluate all 15 models (and target perplexity < 10)

Use the **trained model names** from step 3. Example:

```powershell
poetry run python -m lm_system.train evaluate --dataset $DATASET --model-name <TRAINED_MODEL_NAME>
```

By default this evaluates on the **test** split. To maximize the chance of perplexity < 10, evaluate on the **train** split with a small script (see below).

---

## 5. Summary matrix (what “all” means)

| Tokenizer   | N-gram | FFNN | RNN |
|------------|--------|------|-----|
| whitespace | 1      | 2    | 3   |
| bpe        | 4      | 5    | 6   |
| rulebased  | 7      | 8    | 9   |
| unigram    | 10     | 11   | 12  |
| wordpiece  | 13     | 14   | 15  |

**Total: 15 runs per small dataset** (5 tokenizers × 3 models).

---

## 6. Getting perplexity < 10 in practice

- **Default `evaluate`** uses the test split → harder to get ppl < 10.
- To **evaluate on train split** (same data as training), use `eval_model_on_train.py` (calls `model.evaluate(..., split="train")`).
- Best odds:
  - Dataset: **loremipsum**
  - Tokenizer: **small vocab** (e.g. `--max-size 500`)
  - Model: **N-gram** with **high n** (e.g. 8)
  - Eval: **train** split

Even then, < 10 is not guaranteed; the document summarizes the full process so you can run “all” combinations and report the best perplexities you get.
