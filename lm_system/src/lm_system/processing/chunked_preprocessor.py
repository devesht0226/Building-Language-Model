"""Chunked preprocessing for large files that can't fit in memory."""
from pathlib import Path
from typing import List, Optional
import io
import time
from datetime import timedelta
import lm_system.settings as cfg
from lm_system.processing.preprocessor import Preprocessor, get_preprocessor

logger = cfg.MODULE_LOG

# Import tracking modules (optional features)
try:
    from lm_system.processing.preprocessing_tracking import (
        save_checkpoint, load_checkpoint, delete_checkpoint,
        update_progress, save_statistics, check_preprocessing_status,
        get_progress_path, ProgressTracker
    )
    from lm_system.processing.preprocessing_validation import (
        verify_preprocessed_file, validate_bos_eos_markers
    )
    TRACKING_AVAILABLE = True
except ImportError:
    TRACKING_AVAILABLE = False
    logger.warning("Preprocessing tracking modules not available. Checkpoint/resume features disabled.")


def preprocess_large_file_chunked(
    raw_file_path: Path,
    output_file_path: Path,
    dataset_name: str,
    batch_size_paragraphs: int = 1000,
    max_chunk_mb: int = 500,
    overlap_size: int = 10,
    preprocessor_type: str = "auto",
    enable_checkpoint: bool = True,
    enable_statistics: bool = True,
    enable_validation: bool = True
) -> None:
    """Preprocess a large file in batches with overlap support and save directly to output.
    
    This function processes the file in batches of paragraphs to avoid
    loading the entire file into memory, while still allowing the preprocessor
    to do merging and continuity checks within each batch and across batch boundaries
    using overlapping batches.
    
    Args:
        raw_file_path: Path to the raw input file
        output_file_path: Path to save the preprocessed output
        dataset_name: Name of the dataset (for dataset-specific rules)
        batch_size_paragraphs: Number of paragraphs to process in each batch
        max_chunk_mb: Maximum chunk size in MB before processing a batch
        overlap_size: Number of paragraphs to overlap between batches (default: 10)
        preprocessor_type: "auto" (choose by dataset_name), "gutenberg", or "finewiki" (default: "auto")
        enable_checkpoint: Enable checkpoint/resume functionality (default: True)
        enable_statistics: Enable statistics collection (default: True)
        enable_validation: Enable output validation (default: True)
    """
    preprocessor = get_preprocessor(dataset_name, preprocessor_type)
    max_chunk_bytes = max_chunk_mb * 1024 * 1024
    
    # Validate and adjust overlap_size
    if overlap_size < 1:
        overlap_size = 10
        logger.warning(f"Invalid overlap_size, using default: {overlap_size}")
    
    MAX_OVERLAP_SIZE = 50
    if overlap_size > MAX_OVERLAP_SIZE:
        logger.warning(f"Overlap size {overlap_size} too large, capping at {MAX_OVERLAP_SIZE}")
        overlap_size = MAX_OVERLAP_SIZE
    
    if overlap_size >= batch_size_paragraphs:
        logger.warning(f"Overlap size ({overlap_size}) >= batch size ({batch_size_paragraphs}), reducing overlap to {batch_size_paragraphs // 10}")
        overlap_size = max(1, batch_size_paragraphs // 10)
    
    # Ensure output directory exists
    output_file_path.parent.mkdir(exist_ok=True, parents=True)
    
    # Initialize tracking variables
    start_time = time.time()
    total_files = 1  # Single file
    files_processed = 0
    error_count = 0
    total_paragraph_lengths = []  # For average calculation
    
    # Check for checkpoint if enabled
    checkpoint = None
    resume_from_checkpoint = False
    if enable_checkpoint and TRACKING_AVAILABLE:
        checkpoint = load_checkpoint(dataset_name)
        if checkpoint:
            resume_from_checkpoint = True
            paragraphs_processed = checkpoint.get("paragraphs_processed", 0)
            overlap_paragraphs = checkpoint.get("overlap_paragraphs", [])
            current_batch = checkpoint.get("current_batch", [])
            bytes_in_batch_approx = checkpoint.get("bytes_in_batch", 0)
            output_file_position = checkpoint.get("output_file_position", 0)
            logger.info(f"[RESUME] Resuming from checkpoint")
            logger.info(f"  Paragraphs already processed: {paragraphs_processed}")
            logger.info(f"  Overlap paragraphs: {len(overlap_paragraphs)}")
        else:
            paragraphs_processed = 0
            overlap_paragraphs = []
            current_batch = []
            bytes_in_batch_approx = 0
            output_file_position = 0
    else:
        paragraphs_processed = 0
        overlap_paragraphs = []
        current_batch = []
        bytes_in_batch_approx = 0
        output_file_position = 0
    
    logger.info(f"Starting chunked preprocessing with overlap support:")
    logger.info(f"  Input: {raw_file_path}")
    logger.info(f"  Output: {output_file_path}")
    logger.info(f"  Batch size: {batch_size_paragraphs} paragraphs, Max chunk: {max_chunk_mb} MB")
    logger.info(f"  Overlap size: {overlap_size} paragraphs (ensures continuity across batches)")
    if enable_checkpoint and TRACKING_AVAILABLE:
        logger.info(f"  Checkpoint: {'Enabled (resuming)' if resume_from_checkpoint else 'Enabled'}")
    if enable_statistics and TRACKING_AVAILABLE:
        logger.info(f"  Statistics: Enabled")
    if enable_validation and TRACKING_AVAILABLE:
        logger.info(f"  Validation: Enabled")
    
    paragraphs_accumulated = paragraphs_processed  # Track paragraphs accumulated (before processing)
    paragraphs_accumulated = 0  # Track paragraphs accumulated (before processing)
    # Track approximate batch size without forcing expensive UTF-8 encoding per line.
    # Encoding huge lines can trigger MemoryError on very large/dirty inputs.
    first_batch = not resume_from_checkpoint
    
    # Safety limits: Gutenberg/Wikipedia sometimes contain extremely long "paragraphs"
    # with no blank lines. Joining millions of characters into one paragraph can
    # cause MemoryError. We defensively cut such paragraphs into smaller pieces.
    #
    # These limits do NOT affect the final paragraph-length constraints (100-1024 words),
    # because ParagraphPreprocessor will still split/merge as needed. This is only
    # to keep raw-input buffering bounded.
    MAX_RAW_PARAGRAPH_CHARS = 2_000_000   # ~2MB of characters buffered for one paragraph
    MAX_RAW_PARAGRAPH_LINES = 50_000      # absolute cap on lines within one raw paragraph

    try:
        # Open output file in append mode if resuming, write mode otherwise
        file_mode = 'a' if resume_from_checkpoint else 'w'
        with open(raw_file_path, 'r', encoding='utf-8', errors='replace') as infile, \
             open(output_file_path, file_mode, encoding='utf-8') as outfile:
            
            # If resuming, seek to saved position (for append mode, this is handled automatically)
            if resume_from_checkpoint:
                logger.info(f"  Resuming from output position: {output_file_position}")
            
            # Read file paragraph by paragraph
            current_paragraph_buf = io.StringIO()
            current_paragraph_chars = 0
            current_paragraph_lines = 0

            def _maybe_process_current_batch() -> None:
                """Process and write current_batch if it reaches size thresholds."""
                nonlocal current_batch, first_batch, paragraphs_processed, bytes_in_batch_approx, overlap_paragraphs
                if not current_batch:
                    return

                should_process = (
                    len(current_batch) >= batch_size_paragraphs or
                    bytes_in_batch_approx >= max_chunk_bytes
                )
                if not should_process:
                    return

                batch_size = len(current_batch)
                batch_mb = bytes_in_batch_approx / (1024 * 1024)
                logger.info(f"Processing batch: {batch_size} paragraphs (~{batch_mb:.2f} MB raw) -> preprocessing...")
                
                # Process batch with overlap support
                overlap_for_next = _process_batch(
                    current_batch, preprocessor, dataset_name,
                    outfile, first_batch, paragraphs_processed,
                    overlap_paragraphs=overlap_paragraphs,
                    overlap_size=overlap_size
                )
                
                # Store overlap for next batch
                overlap_paragraphs = overlap_for_next
                
                paragraphs_processed += batch_size
                first_batch = False
                current_batch = []
                bytes_in_batch_approx = 0
                
                # Flush output to ensure data is written to disk
                outfile.flush()
                output_file_position = outfile.tell()

                # Save checkpoint if enabled
                if enable_checkpoint and TRACKING_AVAILABLE:
                    save_checkpoint(
                        dataset_name=dataset_name,
                        files_processed=files_processed,
                        total_files=total_files,
                        paragraphs_processed=paragraphs_processed,
                        current_file_index=0,  # Single file, always 0
                        overlap_paragraphs=overlap_paragraphs,
                        current_batch=current_batch,
                        output_file_position=output_file_position,
                        bytes_in_batch=bytes_in_batch_approx
                    )
                
                # Update progress if enabled
                if enable_statistics and TRACKING_AVAILABLE:
                    elapsed_time = time.time() - start_time
                    files_per_hour = (files_processed / elapsed_time * 3600) if elapsed_time > 0 else 0
                    update_progress(
                        dataset_name=dataset_name,
                        files_processed=files_processed,
                        total_files=total_files,
                        paragraphs_processed=paragraphs_processed,
                        start_time=start_time,
                        files_per_hour=files_per_hour
                    )

                # Log progress more frequently
                logger.info(f"Progress: {paragraphs_processed} paragraphs processed and saved")

            def _flush_current_paragraph_to_batch(process_after: bool = True) -> None:
                """Flush current paragraph buffer into current_batch and reset buffer.

                Keeps memory bounded by MAX_RAW_PARAGRAPH_CHARS.
                """
                nonlocal current_paragraph_buf, current_paragraph_chars, current_paragraph_lines, paragraphs_accumulated
                paragraph_text = current_paragraph_buf.getvalue().strip("\n\r")
                if paragraph_text:
                    current_batch.append(paragraph_text)
                    paragraphs_accumulated += 1
                    # Log progress every 500 paragraphs accumulated (or every 10% of batch size, whichever is smaller)
                    log_interval = min(500, max(100, batch_size_paragraphs // 10))
                    if paragraphs_accumulated % log_interval == 0:
                        batch_mb = bytes_in_batch_approx / (1024 * 1024)
                        logger.info(f"Accumulated: {paragraphs_accumulated} paragraphs in current batch (~{batch_mb:.2f} MB raw, {len(current_batch)} paragraphs)")
                current_paragraph_buf = io.StringIO()
                current_paragraph_chars = 0
                current_paragraph_lines = 0
                if process_after:
                    _maybe_process_current_batch()
            
            for line in infile:
                # Approximate bytes with character length.
                # (utf-8 bytes can be larger, but this is only used as a soft limit)
                bytes_in_batch_approx += len(line)
                
                if line.strip() == "":
                    # Empty line - end of paragraph
                    if current_paragraph_chars > 0:
                        _flush_current_paragraph_to_batch(process_after=True)
                else:
                    # Accumulate current paragraph in a bounded buffer
                    stripped = line.rstrip('\n\r')
                    if not stripped:
                        continue

                    # If a single raw line is enormous, split it into smaller pieces
                    # so we never buffer more than MAX_RAW_PARAGRAPH_CHARS at once.
                    if len(stripped) > MAX_RAW_PARAGRAPH_CHARS:
                        for i in range(0, len(stripped), MAX_RAW_PARAGRAPH_CHARS):
                            piece = stripped[i:i + MAX_RAW_PARAGRAPH_CHARS]
                            if piece:
                                current_paragraph_buf.write(piece)
                                current_paragraph_buf.write("\n")
                                current_paragraph_chars += len(piece) + 1
                                current_paragraph_lines += 1

                            if (current_paragraph_chars >= MAX_RAW_PARAGRAPH_CHARS or
                                    current_paragraph_lines >= MAX_RAW_PARAGRAPH_LINES):
                                _flush_current_paragraph_to_batch(process_after=True)
                        continue

                    current_paragraph_buf.write(stripped)
                    current_paragraph_buf.write("\n")
                    current_paragraph_chars += len(stripped) + 1
                    current_paragraph_lines += 1

                    # If the raw input paragraph grows too large (no blank lines in source),
                    # force a paragraph boundary to avoid MemoryError.
                    if (current_paragraph_chars >= MAX_RAW_PARAGRAPH_CHARS or
                            current_paragraph_lines >= MAX_RAW_PARAGRAPH_LINES):
                        _flush_current_paragraph_to_batch(process_after=True)
            
            # Process last paragraph if file doesn't end with empty line
            if current_paragraph_chars > 0:
                _flush_current_paragraph_to_batch(process_after=False)
            _maybe_process_current_batch()
            
            # Process remaining batch
            if current_batch:
                _process_batch(
                    current_batch, preprocessor, dataset_name,
                    outfile, first_batch, paragraphs_processed,
                    overlap_paragraphs=overlap_paragraphs,
                    overlap_size=overlap_size
                )
                paragraphs_processed += len(current_batch)
        
        # Calculate statistics
        total_processing_time = timedelta(seconds=int(time.time() - start_time))
        output_file_size_mb = output_file_path.stat().st_size / (1024 * 1024) if output_file_path.exists() else 0
        
        # Calculate average paragraph length (approximate)
        average_paragraph_length = 0
        if total_paragraph_lengths:
            average_paragraph_length = sum(total_paragraph_lengths) / len(total_paragraph_lengths)
        
        logger.info(f"[OK] Chunked preprocessing complete: {paragraphs_processed} paragraphs processed")
        logger.info(f"  Output saved to: {output_file_path}")
        logger.info(f"  Processing time: {total_processing_time}")
        logger.info(f"  Output size: {output_file_size_mb:.2f} MB")
        
        # Save statistics if enabled
        if enable_statistics and TRACKING_AVAILABLE:
            save_statistics(
                dataset_name=dataset_name,
                total_files=total_files,
                files_processed=files_processed,
                total_paragraphs=paragraphs_processed,
                average_paragraph_length=average_paragraph_length,
                total_processing_time=total_processing_time,
                output_file_size_mb=output_file_size_mb,
                errors=error_count,
                output_file_path=output_file_path
            )
        
        # Validate output if enabled
        if enable_validation and TRACKING_AVAILABLE:
            logger.info("Validating preprocessed output...")
            validation_result = verify_preprocessed_file(output_file_path, sample_size=1000)
            if validation_result.get("quality") == "good":
                logger.info(f"  Validation: {validation_result['quality']} ({validation_result['total_checked']} paragraphs checked)")
            else:
                logger.warning(f"  Validation: {validation_result['quality']} - {validation_result.get('issue_count', 0)} issues found")
        
        # Delete checkpoint on successful completion
        if enable_checkpoint and TRACKING_AVAILABLE:
            delete_checkpoint(dataset_name)
        
    except Exception as e:
        error_msg = str(e) if e else "Unknown error"
        logger.error(f"Failed during chunked preprocessing: {error_msg}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        traceback.print_exc()
        raise


def _process_batch(
    batch: List[str],
    preprocessor: Preprocessor,
    dataset_name: str,
    outfile,
    first_batch: bool,
    paragraphs_processed: int,
    overlap_paragraphs: List[str] = None,
    overlap_size: int = 10
) -> List[str]:
    """Process a batch of paragraphs and write to output file.
    
    This function supports overlapping batches to maintain continuity across batch boundaries.
    When overlap_paragraphs are provided (as RAW paragraphs), they are included at the start 
    of the batch, allowing preprocessing steps that require adjacent paragraph context to work correctly.
    
    Args:
        batch: List of new RAW paragraphs to process
        preprocessor: Preprocessor instance (20-step pipeline)
        dataset_name: Name of dataset (for dataset-specific rules)
        outfile: Output file handle
        first_batch: Whether this is the first batch
        paragraphs_processed: Total paragraphs processed so far
        overlap_paragraphs: RAW paragraphs from previous batch for overlap (optional)
        overlap_size: Number of RAW paragraphs to return for next batch overlap
    
    Returns:
        List of last N RAW paragraphs from input batch (for overlap with next batch)
    """
    try:
        # Validate overlap_size
        if overlap_size < 1:
            overlap_size = 10  # Default
            logger.warning(f"Invalid overlap_size, using default: {overlap_size}")
        
        MAX_OVERLAP_SIZE = 50  # Safety limit
        if overlap_size > MAX_OVERLAP_SIZE:
            logger.warning(f"Overlap size {overlap_size} too large, capping at {MAX_OVERLAP_SIZE}")
            overlap_size = MAX_OVERLAP_SIZE
        
        # Include overlap paragraphs if provided (these are RAW paragraphs from previous batch)
        if overlap_paragraphs:
            extended_batch = overlap_paragraphs + batch
            logger.info(f"  Including {len(overlap_paragraphs)} overlap paragraphs from previous batch")
            logger.info(f"  Extended batch: {len(overlap_paragraphs)} overlap + {len(batch)} new = {len(extended_batch)} total")
        else:
            extended_batch = batch
        
        batch_size = len(batch)  # Original batch size (without overlap)
        extended_size = len(extended_batch)  # With overlap
        batch_text_size_mb = sum(len(p.encode('utf-8')) for p in extended_batch) / (1024 * 1024)
        logger.info(f"  Preparing batch: {batch_size} new paragraphs (~{batch_text_size_mb:.2f} MB raw text)")
        
        # Join extended batch with double newlines (will be converted to single newline in preprocessor)
        logger.info(f"  Joining {extended_size} paragraphs into single text...")
        batch_text = "\n\n".join(extended_batch)
        joined_size_mb = len(batch_text.encode('utf-8')) / (1024 * 1024)
        logger.info(f"  Joined text size: ~{joined_size_mb:.2f} MB")
        
        # Preprocess the extended batch (all 20 steps; skip_metadata_removal for already-cleaned gutenberg_big)
        skip_metadata = ("gutenberg_big" in dataset_name.lower() or "big" in dataset_name.lower())
        logger.info(f"  Starting preprocessing (20-step pipeline with overlap support) - this may take several minutes for large batches...")
        preprocessed = preprocessor.preprocess(batch_text, dataset_name=dataset_name, skip_metadata_removal=skip_metadata)
        preprocessed_size_mb = len(preprocessed.encode('utf-8')) / (1024 * 1024)
        logger.info(f"  Preprocessing complete. Output size: ~{preprocessed_size_mb:.2f} MB")
        
        # Split into preprocessed paragraphs (now using single newline)
        logger.info(f"  Splitting into preprocessed paragraphs...")
        preprocessed_paragraphs = [
            p.strip() for p in preprocessed.split("\n") 
            if p.strip() and (p.strip().startswith("[BOS]") or "[BOS]" in p.strip())
        ]
        logger.info(f"  Found {len(preprocessed_paragraphs)} preprocessed paragraphs")
        
        # If overlap was used, we need to skip the overlap paragraphs in output
        # (they were already written in the previous batch)
        if overlap_paragraphs:
            # Estimate how many preprocessed paragraphs correspond to the overlap
            # Since preprocessing may merge/split paragraphs, we use a conservative heuristic:
            # - Preprocessing typically doesn't drastically change paragraph count
            # - We skip approximately the same number as overlap, but cap at 1/3 to be safe
            # - This ensures we don't skip too much (which would lose data)
            # - It's better to have slight duplication than to lose paragraphs
            overlap_raw_count = len(overlap_paragraphs)
            # Conservative estimate: skip up to overlap_count, but never more than 1/3
            skip_count = min(overlap_raw_count, max(1, len(preprocessed_paragraphs) // 3))
            
            if skip_count > 0 and skip_count < len(preprocessed_paragraphs):
                output_paragraphs = preprocessed_paragraphs[skip_count:]
                logger.info(f"  Skipping {skip_count} overlap paragraphs (from {overlap_raw_count} raw overlap), writing {len(output_paragraphs)} new paragraphs")
            else:
                # If skip_count would be too large, don't skip (safety first)
                output_paragraphs = preprocessed_paragraphs
                logger.warning(f"  Overlap skip count ({skip_count}) too large, writing all {len(output_paragraphs)} paragraphs (may have slight duplication)")
        else:
            output_paragraphs = preprocessed_paragraphs
            logger.info(f"  No overlap used, writing all {len(output_paragraphs)} paragraphs")
        
        # Write new paragraphs to output (single newline, no empty lines)
        logger.info(f"  Writing {len(output_paragraphs)} paragraphs to output file...")
        for i, prep_para in enumerate(output_paragraphs):
            if not first_batch or i > 0 or overlap_paragraphs:
                outfile.write("\n")
            outfile.write(prep_para)
            # Log progress every 1000 paragraphs written
            if (i + 1) % 1000 == 0:
                logger.info(f"  Written {i + 1}/{len(output_paragraphs)} paragraphs...")
        
        logger.info(f"  Batch processing complete: {len(output_paragraphs)} paragraphs written")
        
        # Return last N RAW paragraphs from the input batch (not preprocessed!)
        # These will be used as overlap for the next batch
        if len(batch) >= overlap_size:
            overlap_for_next = batch[-overlap_size:]
        else:
            # If we have fewer paragraphs than overlap_size, return all
            overlap_for_next = batch
        
        logger.info(f"  Keeping {len(overlap_for_next)} RAW paragraphs for next batch overlap")
        return overlap_for_next
            
    except Exception as e:
        logger.error(f"Error preprocessing batch starting at paragraph {paragraphs_processed + 1}: {e}")
        import traceback
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        # Return empty list on error (next batch won't have overlap, but will continue processing)
        return []


def preprocess_multiple_files_chunked(
    raw_file_paths: List[Path],
    output_file_path: Path,
    dataset_name: str,
    batch_size_paragraphs: int = 1000,
    max_chunk_mb: int = 500,
    overlap_size: int = 10,
    preprocessor_type: str = "auto",
    enable_checkpoint: bool = True,
    enable_statistics: bool = True,
    enable_validation: bool = True
) -> None:
    """Preprocess multiple files sequentially using chunked preprocessing with overlap support.
    
    This function processes multiple files one-by-one, accumulating paragraphs
    in batches across files. When a batch reaches the threshold, it applies
    the 20-step preprocessing pipeline with overlap support and writes to the output file.
    
    This is memory-efficient and can handle any number of files (e.g., 662 files
    for Finewiki or 14,109 files for Gutenberg Books).
    
    Args:
        raw_file_paths: List of paths to raw input files (must be sorted in desired order)
        output_file_path: Path to save the preprocessed output (single file)
        dataset_name: Name of the dataset (for dataset-specific preprocessing rules)
        batch_size_paragraphs: Number of paragraphs to accumulate before processing a batch
        max_chunk_mb: Maximum chunk size in MB before processing a batch
        overlap_size: Number of paragraphs to overlap between batches (default: 10)
        preprocessor_type: "auto" (choose by dataset_name), "gutenberg", or "finewiki" (default: "auto")
        enable_checkpoint: Enable checkpoint/resume functionality (default: True)
        enable_statistics: Enable statistics collection (default: True)
        enable_validation: Enable output validation (default: True)
    
    Raises:
        FileNotFoundError: If any input file doesn't exist
        IOError: If there are issues reading/writing files
    """
    if not raw_file_paths:
        raise ValueError("No input files provided")
    
    # Verify all files exist
    for file_path in raw_file_paths:
        if not file_path.exists():
            raise FileNotFoundError(f"Input file not found: {file_path}")
    
    preprocessor = get_preprocessor(dataset_name, preprocessor_type)
    max_chunk_bytes = max_chunk_mb * 1024 * 1024
    
    # Validate and adjust overlap_size
    if overlap_size < 1:
        overlap_size = 10
        logger.warning(f"Invalid overlap_size, using default: {overlap_size}")
    
    MAX_OVERLAP_SIZE = 50
    if overlap_size > MAX_OVERLAP_SIZE:
        logger.warning(f"Overlap size {overlap_size} too large, capping at {MAX_OVERLAP_SIZE}")
        overlap_size = MAX_OVERLAP_SIZE
    
    if overlap_size >= batch_size_paragraphs:
        logger.warning(f"Overlap size ({overlap_size}) >= batch size ({batch_size_paragraphs}), reducing overlap to {batch_size_paragraphs // 10}")
        overlap_size = max(1, batch_size_paragraphs // 10)
    
    # Ensure output directory exists
    output_file_path.parent.mkdir(exist_ok=True, parents=True)
    
    # Initialize tracking variables
    start_time = time.time()
    total_files = len(raw_file_paths)
    error_count = 0
    total_paragraph_lengths = []  # For average calculation
    
    # Check for checkpoint if enabled
    checkpoint = None
    resume_from_checkpoint = False
    if enable_checkpoint and TRACKING_AVAILABLE:
        checkpoint = load_checkpoint(dataset_name)
        if checkpoint:
            resume_from_checkpoint = True
            files_processed = checkpoint.get("files_processed", 0)
            current_file_index = checkpoint.get("current_file_index", 0)
            paragraphs_processed = checkpoint.get("paragraphs_processed", 0)
            overlap_paragraphs = checkpoint.get("overlap_paragraphs", [])
            current_batch = checkpoint.get("current_batch", [])
            bytes_in_batch_approx = checkpoint.get("bytes_in_batch", 0)
            output_file_position = checkpoint.get("output_file_position", 0)
            logger.info(f"[RESUME] Resuming from checkpoint")
            logger.info(f"  Files already processed: {files_processed}/{total_files}")
            logger.info(f"  Paragraphs already processed: {paragraphs_processed}")
            logger.info(f"  Resuming from file index: {current_file_index}")
        else:
            files_processed = 0
            current_file_index = 0
            paragraphs_processed = 0
            overlap_paragraphs = []
            current_batch = []
            bytes_in_batch_approx = 0
            output_file_position = 0
    else:
        files_processed = 0
        current_file_index = 0
        paragraphs_processed = 0
        overlap_paragraphs = []
        current_batch = []
        bytes_in_batch_approx = 0
        output_file_position = 0
    
    logger.info(f"Starting multi-file chunked preprocessing with overlap support:")
    logger.info(f"  Input: {len(raw_file_paths)} files")
    logger.info(f"  Output: {output_file_path}")
    logger.info(f"  Batch size: {batch_size_paragraphs} paragraphs, Max chunk: {max_chunk_mb} MB")
    logger.info(f"  Overlap size: {overlap_size} paragraphs (ensures continuity across batches)")
    if enable_checkpoint and TRACKING_AVAILABLE:
        logger.info(f"  Checkpoint: {'Enabled (resuming)' if resume_from_checkpoint else 'Enabled'}")
    if enable_statistics and TRACKING_AVAILABLE:
        logger.info(f"  Statistics: Enabled")
    if enable_validation and TRACKING_AVAILABLE:
        logger.info(f"  Validation: Enabled")
    
    paragraphs_accumulated = paragraphs_processed
    first_batch = not resume_from_checkpoint
    
    # ProgressTracker (STEP18_AND_PROGRESSTRACKER_INTEGRATION.md)
    progress_tracker = None
    if TRACKING_AVAILABLE:
        progress_tracker = ProgressTracker(total_files=len(raw_file_paths))
        progress_tracker.files_processed = files_processed
        progress_tracker.paragraphs_processed = paragraphs_processed
    
    # Safety limits (same as single-file preprocessing)
    MAX_RAW_PARAGRAPH_CHARS = 2_000_000   # ~2MB of characters buffered for one paragraph
    MAX_RAW_PARAGRAPH_LINES = 50_000      # absolute cap on lines within one raw paragraph
    
    try:
        # Open output file in append mode if resuming, write mode otherwise
        file_mode = 'a' if resume_from_checkpoint else 'w'
        with open(output_file_path, file_mode, encoding='utf-8') as outfile:
            
            # If resuming, seek to saved position
            if resume_from_checkpoint:
                logger.info(f"  Resuming from output position: {output_file_position}")
            
            # Read file paragraph by paragraph
            current_paragraph_buf = io.StringIO()
            current_paragraph_chars = 0
            current_paragraph_lines = 0
            
            def _maybe_process_current_batch() -> None:
                """Process and write current_batch if it reaches size thresholds."""
                nonlocal current_batch, first_batch, paragraphs_processed, bytes_in_batch_approx, overlap_paragraphs
                if not current_batch:
                    return
                
                should_process = (
                    len(current_batch) >= batch_size_paragraphs or
                    bytes_in_batch_approx >= max_chunk_bytes
                )
                if not should_process:
                    return
                
                batch_size = len(current_batch)
                batch_mb = bytes_in_batch_approx / (1024 * 1024)
                logger.info(f"Processing batch: {batch_size} paragraphs (~{batch_mb:.2f} MB raw) -> preprocessing...")
                
                # Process batch with overlap support
                overlap_for_next = _process_batch(
                    current_batch, preprocessor, dataset_name,
                    outfile, first_batch, paragraphs_processed,
                    overlap_paragraphs=overlap_paragraphs,
                    overlap_size=overlap_size
                )
                
                # Store overlap for next batch
                overlap_paragraphs = overlap_for_next
                
                paragraphs_processed += batch_size
                first_batch = False
                current_batch = []
                bytes_in_batch_approx = 0
                
                # Flush output to ensure data is written to disk
                outfile.flush()
                output_file_position = outfile.tell()
                
                # Save checkpoint if enabled
                if enable_checkpoint and TRACKING_AVAILABLE:
                    save_checkpoint(
                        dataset_name=dataset_name,
                        files_processed=files_processed,
                        total_files=total_files,
                        paragraphs_processed=paragraphs_processed,
                        current_file_index=current_file_index,
                        overlap_paragraphs=overlap_paragraphs,
                        current_batch=current_batch,
                        output_file_position=output_file_position,
                        bytes_in_batch=bytes_in_batch_approx
                    )
                
                # Update progress if enabled
                if enable_statistics and TRACKING_AVAILABLE:
                    elapsed_time = time.time() - start_time
                    files_per_hour = (files_processed / elapsed_time * 3600) if elapsed_time > 0 else 0
                    update_progress(
                        dataset_name=dataset_name,
                        files_processed=files_processed,
                        total_files=total_files,
                        paragraphs_processed=paragraphs_processed,
                        start_time=start_time,
                        files_per_hour=files_per_hour
                    )
                
                # ProgressTracker: update and save (STEP18_AND_PROGRESSTRACKER_INTEGRATION.md)
                if progress_tracker is not None:
                    progress_tracker.update(paragraphs=batch_size)
                    progress_tracker.save_to_file(get_progress_path(dataset_name))
                    logger.info(progress_tracker.format_progress_message())
                
                # Log progress
                logger.info(f"Progress: {paragraphs_processed} paragraphs processed, {files_processed}/{len(raw_file_paths)} files completed")
            
            def _flush_current_paragraph_to_batch(process_after: bool = True) -> None:
                """Flush current paragraph buffer into current_batch and reset buffer."""
                nonlocal current_paragraph_buf, current_paragraph_chars, current_paragraph_lines, paragraphs_accumulated
                paragraph_text = current_paragraph_buf.getvalue().strip("\n\r")
                if paragraph_text:
                    current_batch.append(paragraph_text)
                    paragraphs_accumulated += 1
                    # Log progress every 500 paragraphs accumulated
                    log_interval = min(500, max(100, batch_size_paragraphs // 10))
                    if paragraphs_accumulated % log_interval == 0:
                        batch_mb = bytes_in_batch_approx / (1024 * 1024)
                        logger.info(f"Accumulated: {paragraphs_accumulated} paragraphs in current batch (~{batch_mb:.2f} MB raw, {len(current_batch)} paragraphs)")
                current_paragraph_buf = io.StringIO()
                current_paragraph_chars = 0
                current_paragraph_lines = 0
                if process_after:
                    _maybe_process_current_batch()
            
            # Process each file sequentially (skip already processed files if resuming)
            files_to_process = raw_file_paths[current_file_index:] if resume_from_checkpoint else raw_file_paths
            for file_idx_offset, file_path in enumerate(files_to_process):
                file_idx = current_file_index + file_idx_offset
                try:
                    current_file_index = file_idx
                    logger.info(f"Processing file {file_idx + 1}/{len(raw_file_paths)}: {file_path.name}")
                    
                    with open(file_path, 'r', encoding='utf-8', errors='replace') as infile:
                        for line in infile:
                            # Approximate bytes with character length
                            bytes_in_batch_approx += len(line)
                            
                            if line.strip() == "":
                                # Empty line - end of paragraph
                                if current_paragraph_chars > 0:
                                    _flush_current_paragraph_to_batch(process_after=True)
                            else:
                                # Accumulate current paragraph in a bounded buffer
                                stripped = line.rstrip('\n\r')
                                if not stripped:
                                    continue
                                
                                # If a single raw line is enormous, split it into smaller pieces
                                if len(stripped) > MAX_RAW_PARAGRAPH_CHARS:
                                    for i in range(0, len(stripped), MAX_RAW_PARAGRAPH_CHARS):
                                        piece = stripped[i:i + MAX_RAW_PARAGRAPH_CHARS]
                                        if piece:
                                            current_paragraph_buf.write(piece)
                                            current_paragraph_buf.write("\n")
                                            current_paragraph_chars += len(piece) + 1
                                            current_paragraph_lines += 1
                                        
                                        if (current_paragraph_chars >= MAX_RAW_PARAGRAPH_CHARS or
                                                current_paragraph_lines >= MAX_RAW_PARAGRAPH_LINES):
                                            _flush_current_paragraph_to_batch(process_after=True)
                                    continue
                                
                                current_paragraph_buf.write(stripped)
                                current_paragraph_buf.write("\n")
                                current_paragraph_chars += len(stripped) + 1
                                current_paragraph_lines += 1
                                
                                # If the raw input paragraph grows too large, force a paragraph boundary
                                if (current_paragraph_chars >= MAX_RAW_PARAGRAPH_CHARS or
                                        current_paragraph_lines >= MAX_RAW_PARAGRAPH_LINES):
                                    _flush_current_paragraph_to_batch(process_after=True)
                        
                        # Process last paragraph if file doesn't end with empty line
                        if current_paragraph_chars > 0:
                            _flush_current_paragraph_to_batch(process_after=False)
                    
                    files_processed += 1
                    
                    # ProgressTracker: update files count (STEP18_AND_PROGRESSTRACKER_INTEGRATION.md)
                    if progress_tracker is not None:
                        progress_tracker.update(files=1)
                        progress_tracker.save_to_file(get_progress_path(dataset_name))
                    
                    # Log progress every 50 files (for large datasets like Gutenberg Books)
                    if files_processed % 50 == 0:
                        logger.info(f"Progress: {files_processed}/{len(raw_file_paths)} files processed, {paragraphs_processed} paragraphs processed so far")
                
                except Exception as e:
                    error_count += 1
                    logger.error(f"Error processing file {file_path.name}: {e}")
                    logger.warning(f"Skipping file {file_path.name} and continuing with next file...")
                    # Continue with next file even if this one fails
                    # Save checkpoint even on error
                    if enable_checkpoint and TRACKING_AVAILABLE:
                        save_checkpoint(
                            dataset_name=dataset_name,
                            files_processed=files_processed,
                            total_files=total_files,
                            paragraphs_processed=paragraphs_processed,
                            current_file_index=current_file_index,
                            overlap_paragraphs=overlap_paragraphs,
                            current_batch=current_batch,
                            output_file_position=outfile.tell(),
                            bytes_in_batch=bytes_in_batch_approx
                        )
                    continue
            
            # Process remaining batch after all files are read
            _maybe_process_current_batch()
            
            # Process final batch if any remains
            if current_batch:
                _process_batch(
                    current_batch, preprocessor, dataset_name,
                    outfile, first_batch, paragraphs_processed,
                    overlap_paragraphs=overlap_paragraphs,
                    overlap_size=overlap_size
                )
                paragraphs_processed += len(current_batch)
        
        # Calculate statistics
        total_processing_time = timedelta(seconds=int(time.time() - start_time))
        output_file_size_mb = output_file_path.stat().st_size / (1024 * 1024) if output_file_path.exists() else 0
        
        # Calculate average paragraph length (approximate)
        average_paragraph_length = 0
        if total_paragraph_lengths:
            average_paragraph_length = sum(total_paragraph_lengths) / len(total_paragraph_lengths)
        
        logger.info(f"[OK] Multi-file chunked preprocessing complete:")
        logger.info(f"  Files processed: {files_processed}/{len(raw_file_paths)}")
        logger.info(f"  Paragraphs processed: {paragraphs_processed}")
        logger.info(f"  Processing time: {total_processing_time}")
        logger.info(f"  Output size: {output_file_size_mb:.2f} MB")
        logger.info(f"  Errors: {error_count}")
        logger.info(f"  Output saved to: {output_file_path}")
        
        # Save statistics if enabled
        if enable_statistics and TRACKING_AVAILABLE:
            save_statistics(
                dataset_name=dataset_name,
                total_files=total_files,
                files_processed=files_processed,
                total_paragraphs=paragraphs_processed,
                average_paragraph_length=average_paragraph_length,
                total_processing_time=total_processing_time,
                output_file_size_mb=output_file_size_mb,
                errors=error_count,
                output_file_path=output_file_path
            )
        
        # Validate output if enabled
        if enable_validation and TRACKING_AVAILABLE:
            logger.info("Validating preprocessed output...")
            validation_result = verify_preprocessed_file(output_file_path, sample_size=1000)
            if validation_result.get("quality") == "good":
                logger.info(f"  Validation: {validation_result['quality']} ({validation_result['total_checked']} paragraphs checked)")
            else:
                logger.warning(f"  Validation: {validation_result['quality']} - {validation_result.get('issue_count', 0)} issues found")
        
        # Delete checkpoint on successful completion
        if enable_checkpoint and TRACKING_AVAILABLE:
            delete_checkpoint(dataset_name)
        
    except Exception as e:
        error_msg = str(e) if e else "Unknown error"
        logger.error(f"Failed during multi-file chunked preprocessing: {error_msg}")
        logger.error(f"Error type: {type(e).__name__}")
        import traceback
        logger.error(f"Traceback:\n{traceback.format_exc()}")
        traceback.print_exc()
        raise

