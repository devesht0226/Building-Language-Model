import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import yaml


# Configuration
PROJECT_ROOT = Path(__file__).resolve().parent
DATASET = "harry-potter"
MAX_SIZE = 50000  # vocab size cap for unigram / wordpiece

# Possible tokenizer config dirs (lm_system uses BASE_PATH/generated/tokenizers/config)
def _tokenizer_config_dirs():
    yield PROJECT_ROOT.parent / "generated" / "tokenizers" / "config"  # project-lm-ss25/generated/...
    yield PROJECT_ROOT / "generated" / "tokenizers" / "config"  # lm_system/generated/...


def _model_config_dirs():
    yield PROJECT_ROOT.parent / "generated" / "models" / "config"
    yield PROJECT_ROOT / "generated" / "models" / "config"


def _read_config_name(path: Path) -> str:
    with open(path, encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    return config.get("trained_model_name") or config.get("model_name") or path.stem


def find_ngram_model_name(tokenizer_type: str) -> str:
    """Resolve ngram config name (e.g. ngram-5-harry-potter-unigram)."""
    stem = f"ngram-5-{DATASET}-{tokenizer_type}"
    for config_dir in _model_config_dirs():
        path = config_dir / f"{stem}.yaml"
        if path.exists():
            return _read_config_name(path)
    return stem


def find_ffnn_model_name(tokenizer_name: str) -> str:
    """Resolve FFNN config by trained tokenizer_name field."""
    prefix = f"ffnn-5-{DATASET}-"
    newest: Optional[Tuple[float, str]] = None
    for config_dir in _model_config_dirs():
        if not config_dir.exists():
            continue
        for path in config_dir.glob(f"{prefix}*.yaml"):
            with open(path, encoding="utf-8") as f:
                config = yaml.safe_load(f) or {}
            if config.get("tokenizer_name") != tokenizer_name:
                continue
            name = config.get("trained_model_name") or config.get("model_name") or path.stem
            mtime = path.stat().st_mtime
            if newest is None or mtime > newest[0]:
                newest = (mtime, name)
    if newest:
        return newest[1]
    vocab = tokenizer_name.split("-")[-1]
    return f"ffnn-5-{DATASET}-{tokenizer_name}-tanh-{vocab}"


def find_tokenizer_name(prefix: str) -> str:
    """Find actual tokenizer name (e.g. unigram-harry-potter-47838 not 50000). Tries config dirs then 'tokenizers available'."""
    pattern = f"{prefix}-{DATASET}-*.yaml"
    best = None
    for config_dir in _tokenizer_config_dirs():
        if not config_dir.exists():
            continue
        matches = list(config_dir.glob(pattern))
        for path in matches:
            stem = path.stem
            try:
                vocab_num = int(stem.split("-")[-1])
            except ValueError:
                vocab_num = 0
            if best is None or vocab_num > int(best.split("-")[-1]):
                best = stem
    if best:
        return best
    # Fallback: ask CLI for available tokenizers (prints "- <name>" per line)
    result = subprocess.run(
        ("poetry", "run", "python", "-m", "lm_system.train", "tokenizers", "available"),
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if result.returncode == 0 and result.stdout:
        target_prefix = f"{prefix}-{DATASET}-"
        for line in result.stdout.splitlines():
            line = line.strip()
            if line.startswith("- "):
                name = line[2:].strip()
                if name.startswith(target_prefix):
                    return name
    return f"{prefix}-{DATASET}-{MAX_SIZE}"


def run(cmd: Tuple[str, ...]) -> str:
    """Run a command in PROJECT_ROOT and return stdout as text."""
    print(f"\n>> {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f"Command failed with code {result.returncode}", file=sys.stderr)
        sys.exit(result.returncode)
    return result.stdout


def main() -> None:
    print("=== Harry-Potter Unigram + WordPiece: N-gram + FFNN full pipeline ===")

    # 1) Train tokenizers (unigram, wordpiece)
    print("\n=== 1. Training tokenizers (Unigram, WordPiece) ===")
    run((
        "poetry", "run", "python", "-m", "lm_system.train", "tokenizers", "train",
        "--dataset", DATASET,
        "--max-size", str(MAX_SIZE),
        "--min-freq", "1",
        "unigram",
    ))
    run((
        "poetry", "run", "python", "-m", "lm_system.train", "tokenizers", "train",
        "--dataset", DATASET,
        "--max-size", str(MAX_SIZE),
        "--min-freq", "1",
        "wordpiece",
    ))

    # 2) Train models
    print("\n=== 2. Training models (N-gram + FFNN) for each tokenizer ===")

    # Use actual saved tokenizer names (e.g. unigram-harry-potter-47838, not 50000)
    unigram_tok = find_tokenizer_name("unigram")
    wordpiece_tok = find_tokenizer_name("wordpiece")
    print(f"Using tokenizers: {unigram_tok}, {wordpiece_tok}")
    if unigram_tok == f"unigram-{DATASET}-{MAX_SIZE}" or wordpiece_tok == f"wordpiece-{DATASET}-{MAX_SIZE}":
        print("WARNING: Could not find tokenizer config files; using default names. If Unigram was saved with a different vocab size (e.g. 47838), create a symlink or copy the config to the expected name, or check that generated/tokenizers/config exists.")

    # 2.1 Unigram: N-gram + FFNN
    print(f"\n--- Unigram tokenizer: {unigram_tok} ---")
    run((
        "poetry", "run", "python", "-m", "lm_system.train", "models", "ngram",
        "--dataset", DATASET,
        "--tokenizer", unigram_tok,
        "--n", "5",
        "--smoothing-method", "stupid_backoff",
    ))
    run((
        "poetry", "run", "python", "-m", "lm_system.train", "models", "ffnn",
        "--dataset", DATASET,
        "--tokenizer", unigram_tok,
        "--context-size", "5",
    ))

    # 2.2 WordPiece: N-gram + FFNN
    print(f"\n--- WordPiece tokenizer: {wordpiece_tok} ---")
    run((
        "poetry", "run", "python", "-m", "lm_system.train", "models", "ngram",
        "--dataset", DATASET,
        "--tokenizer", wordpiece_tok,
        "--n", "5",
        "--smoothing-method", "stupid_backoff",
    ))
    run((
        "poetry", "run", "python", "-m", "lm_system.train", "models", "ffnn",
        "--dataset", DATASET,
        "--tokenizer", wordpiece_tok,
        "--context-size", "5",
    ))

    # 3) Evaluate on TRAIN split using eval_model_on_train.py
    print("\n=== 3. Evaluating on TRAIN split (eval_model_on_train.py) ===")

    ngram_unigram = find_ngram_model_name("unigram")
    ngram_wordpiece = find_ngram_model_name("wordpiece")
    ffnn_unigram = find_ffnn_model_name(unigram_tok)
    ffnn_wordpiece = find_ffnn_model_name(wordpiece_tok)
    print(
        "Model names for eval: "
        f"ngram_u={ngram_unigram}, ffnn_u={ffnn_unigram}, "
        f"ngram_wp={ngram_wordpiece}, ffnn_wp={ffnn_wordpiece}"
    )

    model_names = {
        ("N-gram", "Unigram"): ngram_unigram,
        ("FFNN", "Unigram"): ffnn_unigram,
        ("N-gram", "WordPiece"): ngram_wordpiece,
        ("FFNN", "WordPiece"): ffnn_wordpiece,
    }

    perplexities: Dict[Tuple[str, str], float] = {}

    for (model_type, tok_type), model_name in model_names.items():
        print(f"\n--- Evaluating {model_type} + {tok_type} ({model_name}) ---")
        out = run((
            "poetry", "run", "python",
            "eval_model_on_train.py",
            model_name,
            DATASET,
        ))

        # Parse perplexity from output (line like '  perplexity: 123.4567')
        ppl = None
        for line in out.splitlines():
            line = line.strip()
            lower = line.lower()
            if lower.startswith("perplexity:") or lower.startswith("perplexity ="):
                parts = line.replace("=", ":").split(":")
                if len(parts) >= 2:
                    try:
                        ppl_str = parts[1].split()[0].rstrip(",")
                        ppl = float(ppl_str)
                    except ValueError:
                        pass
        if ppl is None:
            print(f"WARNING: Could not parse perplexity for {model_name}")
        else:
            perplexities[(model_type, tok_type)] = ppl

    # 4) Final table
    print("\n=== 4. Final train-split perplexity table (harry-potter) ===")
    header = "{:<22} | {:>10} | {:>10}".format("Model \\ Tokenizer", "Unigram", "WordPiece")
    print(header)
    print("-" * len(header))

    for model_type in ("N-gram", "FFNN"):
        row = [f"{model_type:<22}"]
        for tok_type in ("Unigram", "WordPiece"):
            ppl = perplexities.get((model_type, tok_type))
            cell = "N/A" if ppl is None else f"{ppl:.2f}"
            row.append(f"{cell:>10}")
        print(" | ".join(row))

    # 5) Completion status
    num_ppl = len(perplexities)
    print("\n" + "=" * 60)
    if num_ppl == 4 and "N/A" not in str(perplexities):
        print("COMPLETED SUCCESSFULLY")
        print("  - 2 tokenizers (Unigram, WordPiece) trained")
        print("  - 4 models trained (N-gram + FFNN for each tokenizer)")
        print("  - 4 evaluations on train split done")
        print("  - All 4 perplexity values in the table above")
    elif num_ppl >= 1:
        print("COMPLETED WITH WARNINGS")
        print(f"  - Got {num_ppl}/4 perplexity values. Check for N/A in the table.")
    else:
        print("COMPLETED BUT NO PERPLEXITIES PARSED")
        print("  - Training and evaluation ran, but perplexity parsing failed for all 4.")
    print("=" * 60)


if __name__ == "__main__":
    main()

