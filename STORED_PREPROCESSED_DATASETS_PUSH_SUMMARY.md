# Stored Preprocessed Datasets — Complete Push Summary

This document describes **all changes** made for the **stored preprocessed datasets** feature, from start to current state. Use it when pushing to the main branch to know exactly which files were modified and what was done.

**Related:** [README.md](README.md) (project overview) · [check_stored_preprocessed.py](check_stored_preprocessed.py) (verify what is on disk) · [lm_system/EXPERIMENTS.md](lm_system/EXPERIMENTS.md) (training/eval plans).

---

## 1. Overview

**Goal:** Preprocess each dataset once, save the result under a fixed path, and reuse it on later runs. No double preprocessing; support small, large single-file, and large multi-file datasets (including Finewiki and Gutenberg Books, with optional single large file).

**Storage layout:**
- **Raw:** `datasets/<dataset_name>/raw/` (single file `<name>.txt` or, for finewiki/gutenberg-books, multiple `.txt` files).
- **Preprocessed:** `datasets/<dataset_name>/preprocessed/<dataset_name>.txt` (one paragraph per line, each line `[BOS] ... [EOS]`).

**Flow:** On load, each dataset checks `is_preprocessed(dataset_name)`. If True → load from preprocessed path. If False → read raw, preprocess (in memory or via chunked preprocessor), then save to preprocessed path.

---

## 2. List of All Files Touched

| File | Role |
|------|------|
| `lm_system/src/lm_system/processing/preprocessed_datasets.py` | Paths, is_preprocessed, load, save (core storage API). |
| `lm_system/src/lm_system/processing/dataset.py` | All dataset classes: check preprocessed → load or preprocess & save; Finewiki/Gutenberg Books single-file fallback and chunked call. |
| `lm_system/src/lm_system/processing/preprocessor.py` | Constants, ParagraphPreprocessor (20 steps), Step 18 regex + logic, preprocess(), get_preprocessor(). |
| `lm_system/src/lm_system/processing/chunked_preprocessor.py` | Chunked single/multi-file preprocessing, get_preprocessor, preprocess(..., skip_metadata_removal), overlap, checkpoint, ProgressTracker. |
| `lm_system/src/lm_system/processing/preprocessing_tracking.py` | Checkpoint save/load (with overlap_paragraphs), ProgressTracker class, update_progress, save_statistics. |
| `lm_system/src/lm_system/processing/preprocessing_validation.py` | validate_output(), verify_preprocessed_file, validate_bos_eos_markers. |
| `lm_system/src/lm_system/settings.py` | (Optional) Comment/doc about dataset paths; DATA_PATH used by preprocessed_datasets. |
| `check_stored_preprocessed.py` (project root) | **New.** Script to list which datasets are preprocessed vs not. |

**Reference docs (no code):**  
`GUTENBERG_BOOKS_AND_FINEWIKI_CODE_AND_MODIFICATIONS.md`, `INTEGRATION_WHAT_IS_MISSING_AND_WHERE_TO_ADD.md`, `STEP18_AND_PROGRESSTRACKER_INTEGRATION.md` — you can commit them for documentation or leave out.

---

## 3. File-by-File Detail

### 3.1 `lm_system/processing/preprocessed_datasets.py`

**Purpose:** Single place for “where is raw?”, “where is preprocessed?”, “is it preprocessed?”, “load/save preprocessed text”.

**Functions (no structural change for push; ensure these exist):**
- `get_raw_path(dataset_name)` → `DATA_PATH / dataset_name / "raw" / f"{dataset_name}.txt"`
- `get_preprocessed_path(dataset_name)` → `DATA_PATH / dataset_name / "preprocessed" / f"{dataset_name}.txt"`
- `is_preprocessed(dataset_name)` → True iff preprocessed file exists and is file
- `load_preprocessed_dataset(dataset_name)` → read preprocessed file, return str
- `save_preprocessed_dataset(dataset_name, text, chunk_size_mb=10)` → write to preprocessed path (chunked write for large text)
- `get_preprocessed_info(dataset_name=None)` → info dict(s) for preprocessed file(s)

**Re-exports:** From `preprocessing_tracking`: `check_preprocessing_status`, `get_checkpoint_path`, `get_progress_path`, `get_statistics_path`. From `preprocessing_validation`: `verify_preprocessed_file`, `validate_bos_eos_markers`.

---

### 3.2 `lm_system/processing/dataset.py`

**Purpose:** Every dataset uses stored preprocessed: check first, then load or preprocess and save. Finewiki and Gutenberg Books add single-file fallback and call chunked preprocessor with correct params.

**Changes by class:**

- **StreamingDataset / data_preparation:**  
  Use `is_preprocessed(dataset_name)`. When True, use document text as-is (no UnifiedPreprocessor) to avoid double BOS/EOS.

- **ShakespeareDataset, LoremIpsumDataset, WikiCleanedDataset, HarryPotterDataset (small):**  
  - `is_preprocessed(self.dataset_name)` → `load_preprocessed_dataset(self.dataset_name)` and set `self.documents` from lines starting with `[BOS]`.  
  - Else: `get_raw_path()`, read raw, `Preprocessor.get("paragraph")(raw_text, dataset_name=...)`, `save_preprocessed_dataset(...)`, then set `self.documents`.

- **WikiDataset, GutenbergDataset (large single-file):**  
  - If preprocessed exists: load or stream from `get_preprocessed_path()`.  
  - Else: `get_raw_path()` (with fallbacks). If raw file > 500 MB → `preprocess_large_file_chunked(raw_path, get_preprocessed_path(...), dataset_name)`; else read full raw, paragraph preprocess, `save_preprocessed_dataset`.  
  - If preprocessed size > 2GB or streaming requested, use streaming from preprocessed file.

- **FinewikiDataset:**  
  - If preprocessed exists: load or stream from `get_preprocessed_path()`.  
  - Else: collect files: `finewiki_en_part_*.txt` (sorted by part number) **or** single-file fallback (`finewiki.txt`, `finewiki_en.txt`, `finewiki_combined.txt`, or any single `.txt` in raw).  
  - Call `preprocess_multiple_files_chunked(raw_file_paths=file_paths, output_file_path=get_preprocessed_path(...), dataset_name="finewiki", batch_size_paragraphs=1000, max_chunk_mb=500, overlap_size=10, preprocessor_type="auto", enable_checkpoint=True, enable_statistics=True, enable_validation=True)`.  
  - Then load or stream from preprocessed path.

- **GutenbergBooksDataset:**  
  - If preprocessed exists: load or stream from `get_preprocessed_path()`.  
  - Else: collect all `*.txt` in `gutenberg-books/raw`. If exactly one file and size > 500 MB → treat as single large file (one-element list). Else sort by **numeric book ID**: `int(filepath.stem.split("_")[0])` (e.g. `1_Declaration...` → 1).  
  - Call `preprocess_multiple_files_chunked(..., dataset_name="gutenberg-books", same params as Finewiki)`.  
  - If preprocessed size > 2GB, force streaming; else load or stream.

**Deprecated (unchanged for stored preprocessed):** WikiSampleDataset, WikiSampleCleanedDataset, GutenbergSampleDataset do not use the new stored preprocessed flow.

---

### 3.3 `lm_system/processing/preprocessor.py`

**Purpose:** One paragraph pipeline (ParagraphPreprocessor) for all; Step 18 full regex + logic; API for chunked preprocessor (`preprocess()`, `get_preprocessor()`).

**Changes:**

- **Top of file (constants):**
  - `BOS_TOKEN`, `EOS_TOKEN`, `MIN_PARAGRAPH_LENGTH`, `MAX_PARAGRAPH_LENGTH`, `TARGET_AVERAGE_LENGTH`, `SPLIT_THRESHOLD`, `MERGE_THRESHOLD`.

- **ParagraphPreprocessor:**
  - **`__init__`:** Added full Step 18 regex list (reference patterns, article/long separators, box/table, markdown with content, brackets, separator lines, symbols, date/year/author metadata, url_patterns, table_patterns, metadata_patterns) as instance attributes.
  - **`preprocess(self, text, dataset_name=None, skip_metadata_removal=False)`:** Public API used by chunked preprocessor; calls `__call__(document=text, dataset_name=..., skip_metadata_removal=...)`.
  - **`__call__(self, document, dataset_name=None, skip_metadata_removal=False)`:** Step 18 runs only when `dataset_name` and not `skip_metadata_removal`. Pipeline unchanged otherwise (steps 1–17, 19–20).
  - **Step 18:** New method `_step_18_apply_dataset_specific_rules(paragraphs, dataset_name)`:
    - For `dataset_name == "shakespeare"`: delegate to existing `_apply_dataset_specific_rules` per paragraph.
    - Else: full FineWiki-style logic per paragraph (strip/restore BOS/EOS, extract from markdown/brackets, remove refs/tables/URLs/standalone metadata, light line cleanup).
  - Pipeline step 18 now calls: `processed_paragraphs = self._step_18_apply_dataset_specific_rules(processed_paragraphs, dataset_name)`.

- **New function:**  
  `get_preprocessor(dataset_name, preprocessor_type="auto")` → returns `ParagraphPreprocessor()`; if `preprocessor_type == "gutenberg"` or `"gutenberg" in dataset_name.lower()` returns same; else returns same (one class for both).

---

### 3.4 `lm_system/processing/chunked_preprocessor.py`

**Purpose:** Chunked preprocessing for one or many files; use get_preprocessor; call preprocess with skip_metadata_removal; overlap; checkpoint with overlap_paragraphs; ProgressTracker; memory limits.

**Changes:**

- **Imports:** Add `get_preprocessor`, `ProgressTracker`, `get_progress_path` from `preprocessing_tracking` (and preprocessor).
- **`preprocess_large_file_chunked`:**  
  - New parameter: `preprocessor_type: str = "auto"`.  
  - Replace `Preprocessor.get("paragraph")` with `preprocessor = get_preprocessor(dataset_name, preprocessor_type)`.
- **`preprocess_multiple_files_chunked`:**  
  - New parameter: `preprocessor_type: str = "auto"`.  
  - Same: `preprocessor = get_preprocessor(dataset_name, preprocessor_type)`.
- **`_process_batch`:**  
  - Compute `skip_metadata = ("gutenberg_big" in dataset_name.lower() or "big" in dataset_name.lower())`.  
  - Call `preprocessed = preprocessor.preprocess(batch_text, dataset_name=dataset_name, skip_metadata_removal=skip_metadata)` instead of `preprocessor(batch_text, dataset_name=dataset_name)`.
- **ProgressTracker (multi-file only):**  
  - Create `progress_tracker = ProgressTracker(total_files=len(raw_file_paths))`; when resuming, set `progress_tracker.files_processed` and `paragraphs_processed` from checkpoint.  
  - After each batch: `progress_tracker.update(paragraphs=batch_size)`, `progress_tracker.save_to_file(get_progress_path(dataset_name))`, log `format_progress_message()`.  
  - After each file: `progress_tracker.update(files=1)`, `progress_tracker.save_to_file(get_progress_path(dataset_name))`.
- **Memory limits:** Already present: `MAX_RAW_PARAGRAPH_CHARS`, `MAX_RAW_PARAGRAPH_LINES` when reading raw; overlap and checkpoint (with `overlap_paragraphs`) already implemented.

---

### 3.5 `lm_system/processing/preprocessing_tracking.py`

**Purpose:** Checkpoint (with overlap_paragraphs), progress, statistics; ProgressTracker class.

**Changes:**

- **ProgressTracker class added:**  
  - `__init__(total_files, total_paragraphs=0)`  
  - `update(files=0, paragraphs=0, batches=0, error=None)`  
  - `get_eta()`, `get_speed()`, `get_percentage()`, `get_elapsed_time()`  
  - `format_progress_message()`  
  - `save_to_file(progress_file_path)` (JSON; use logger on failure).
- **Checkpoint:** Already includes `overlap_paragraphs` in save/load; no change.

---

### 3.6 `lm_system/processing/preprocessing_validation.py`

**Purpose:** Validate preprocessed output (file exists, non-empty, BOS/EOS, optional paragraph count).

**Changes:**

- **New function:** `validate_output(output_file_path, expected_paragraphs=None, check_bos_eos=True, check_file_size=True, tolerance_fraction=0.05)` → returns dict with `valid`, `file_exists`, `paragraph_count`, `bos_eos_valid`, `errors`.
- Existing: `verify_preprocessed_file`, `validate_bos_eos_markers` unchanged.

---

### 3.7 `lm_system/settings.py`

**Purpose:** DATA_PATH and docs. No functional change required; comments may reference `datasets/{name}/raw/` and `datasets/{name}/preprocessed/` (see settings.yaml for data_path).

---

### 3.8 `check_stored_preprocessed.py` (new, project root)

**Purpose:** Quick check of “what is preprocessed / what is not” for push or local verification.

**Behavior:**
- Adds `lm_system/src` to `sys.path`, imports `preprocessed_datasets` and `Dataset`.
- For active datasets (shakespeare, loremipsum, wikipedia, wiki_cleaned, gutenberg, harry-potter, finewiki, gutenberg-books): prints Preprocessed? (YES/no), Preprocessed file (exists/missing), Raw available (yes/no), and optionally Load/Init (if run with `--init`).
- **Run:** From `project-lm-ss25`: `python check_stored_preprocessed.py` (path-only, fast). Optional: `python check_stored_preprocessed.py --init` to test loading each dataset.

---

## 4. Storage Layout (Reminder)

- **Preprocessed file:** `datasets/<dataset_name>/preprocessed/<dataset_name>.txt`  
  - One paragraph per line; each line: `[BOS] ... [EOS]`; single newline between lines.
- **Checkpoint (during chunked run):** `datasets/<dataset_name>/preprocessed/.<dataset_name>_checkpoint.json` (includes `overlap_paragraphs`).
- **Progress:** `datasets/<dataset_name>/preprocessed/.<dataset_name>_progress.json`.
- **Statistics (after chunked run):** `datasets/<dataset_name>/preprocessed/.<dataset_name>_statistics.json`.

---

## 5. Push Checklist

- [ ] All modified files under `lm_system/src/lm_system/processing/` and (if desired) `lm_system/src/lm_system/settings.py` are committed.
- [ ] `check_stored_preprocessed.py` in project root is included if you want the script in the repo.
- [ ] Optional: add `STORED_PREPROCESSED_DATASETS_PUSH_SUMMARY.md` (this file) and any of the reference .md docs.
- [ ] Run `python check_stored_preprocessed.py` (and optionally `--init` for one dataset) to confirm no regressions before pushing to main.

---

## 6. Short Summary

- **Stored preprocessed** is implemented for all active datasets (small, large single-file, large multi-file including Finewiki and Gutenberg Books with single-file fallback).
- **Modified modules:** `preprocessed_datasets.py`, `dataset.py`, `preprocessor.py`, `chunked_preprocessor.py`, `preprocessing_tracking.py`, `preprocessing_validation.py`; optional `settings.py`; new `check_stored_preprocessed.py`.
- **Key behaviors:** Check preprocessed → load or preprocess & save; chunked preprocessing with overlap and checkpoint; Step 18 full regex + logic; ProgressTracker; validation; no double BOS/EOS at training time.

This completes the stored preprocessed datasets implementation and is ready to push to main when the checklist above is satisfied.
