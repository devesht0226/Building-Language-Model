#!/usr/bin/env python3
"""
Easy check: stored preprocessed datasets — what is preprocessed, what is not.
Run from project-lm-ss25 with:  python check_stored_preprocessed.py
Optional:  python check_stored_preprocessed.py --init   to also test loading each dataset (slower).
"""
import sys
from pathlib import Path

# Ensure lm_system is importable (src is the package root)
src = Path(__file__).resolve().parent / "lm_system" / "src"
if src.exists() and str(src) not in sys.path:
    sys.path.insert(0, str(src))

def main():
    do_init = "--init" in sys.argv
    import lm_system.settings as cfg
    from lm_system.processing.preprocessed_datasets import (
        is_preprocessed,
        get_preprocessed_path,
        get_raw_path,
    )
    from lm_system.processing.dataset import Dataset

    # Active datasets that use stored preprocessed flow (exclude deprecated)
    ACTIVE = [
        "shakespeare",
        "loremipsum",
        "wikipedia",
        "wiki_cleaned",
        "gutenberg",
        "harry-potter",
        "finewiki",
        "gutenberg-books",
    ]

    print("=" * 70)
    print("STORED PREPROCESSED DATASETS — CHECK")
    print("=" * 70)
    print(f"Data path: {cfg.DATA_PATH}")
    if do_init:
        print("(Testing dataset load with --init)")
    print()

    rows = []
    for name in ACTIVE:
        preprocessed = is_preprocessed(name)
        prep_path = get_preprocessed_path(name)
        raw_path = get_raw_path(name)
        prep_exists = prep_path.exists() and prep_path.is_file()
        raw_exists = raw_path.exists() and raw_path.is_file()
        # For multi-file datasets, raw is a folder
        raw_dir = cfg.DATA_PATH / name / "raw"
        raw_dir_has_files = raw_dir.exists() and any(raw_dir.glob("*.txt"))

        raw_available = raw_exists or raw_dir_has_files
        init_ok = "-"
        init_msg = ""
        if do_init:
            try:
                ds = Dataset.get(name)
                n = 0
                for _ in ds:
                    n += 1
                    if n >= 2:
                        break
                init_ok = "OK"
            except Exception as e:
                init_ok = "FAIL"
                init_msg = str(e)[:50]

        rows.append({
            "name": name,
            "preprocessed": preprocessed,
            "prep_exists": prep_exists,
            "raw_available": raw_available,
            "init": init_ok,
            "msg": init_msg,
        })

    # Table
    print(f"{'Dataset':<20} {'Preprocessed?':<14} {'Preprocessed file':<18} {'Raw available':<16} {'Load/Init':<10}  Note")
    print("-" * 70)
    for r in rows:
        prep_yes = "YES" if r["preprocessed"] else "no"
        prep_file = "exists" if r["prep_exists"] else "missing"
        raw_avail = "yes" if r["raw_available"] else "no"
        note = r["msg"] if r["msg"] else ""
        print(f"{r['name']:<20} {prep_yes:<14} {prep_file:<18} {raw_avail:<16} {r['init']:<10}  {note}")

    print()
    print("Summary:")
    preprocessed_count = sum(1 for r in rows if r["preprocessed"])
    init_ok_count = sum(1 for r in rows if r["init"] == "OK")
    print(f"  - Preprocessed (file exists): {preprocessed_count}/{len(rows)}")
    if do_init:
        print(f"  - Dataset init OK:            {init_ok_count}/{len(rows)}")
    else:
        print(f"  - Dataset init:              not run (use --init to test load)")
    print()
    print("If 'Preprocessed? = no' and 'Raw available = yes', next run will preprocess and save.")
    print("If 'Preprocessed? = YES', data is loaded from preprocessed file (no re-preprocess).")
    print("Use:  python check_stored_preprocessed.py --init   to test loading each dataset.")
    print("=" * 70)


if __name__ == "__main__":
    main()
