"""Preprocessing tracking and management for large datasets.

This module provides checkpoint/resume, progress tracking, statistics, and validation
for chunked preprocessing operations. All features are optional and backward compatible.
"""
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime, timedelta
import lm_system.settings as cfg

logger = cfg.MODULE_LOG


class ProgressTracker:
    """Track processing progress with ETA, speed, and statistics.
    
    Exact API from STEP18_AND_PROGRESSTRACKER_INTEGRATION.md:
    update, get_percentage, get_eta, get_speed, format_progress_message, save_to_file.
    """

    def __init__(self, total_files: int, total_paragraphs: int = 0):
        self.total_files = total_files
        self.total_paragraphs = total_paragraphs
        self.start_time = time.time()
        self.files_processed = 0
        self.paragraphs_processed = 0
        self.batches_processed = 0
        self.errors: List[Dict[str, Any]] = []
        self.last_update_time = self.start_time

    def update(self, files: int = 0, paragraphs: int = 0, batches: int = 0, error: Optional[Dict[str, Any]] = None) -> None:
        """Update progress counters."""
        self.files_processed += files
        self.paragraphs_processed += paragraphs
        self.batches_processed += batches
        if error is not None:
            self.errors.append(error)
        self.last_update_time = time.time()

    def get_eta(self) -> Optional[timedelta]:
        """Estimated time to completion (based on files processed so far)."""
        if self.files_processed == 0:
            return None
        elapsed = self.last_update_time - self.start_time
        if elapsed == 0:
            return None
        rate = self.files_processed / elapsed
        remaining_files = self.total_files - self.files_processed
        if rate == 0:
            return None
        return timedelta(seconds=int(remaining_files / rate))

    def get_speed(self) -> Dict[str, float]:
        """Processing speed: files_per_sec, files_per_hour, paragraphs_per_sec."""
        elapsed = self.last_update_time - self.start_time
        if elapsed == 0:
            return {"files_per_sec": 0.0, "files_per_hour": 0.0, "paragraphs_per_sec": 0.0}
        return {
            "files_per_sec": self.files_processed / elapsed,
            "files_per_hour": (self.files_processed / elapsed) * 3600,
            "paragraphs_per_sec": self.paragraphs_processed / elapsed if self.paragraphs_processed > 0 else 0.0,
        }

    def get_percentage(self) -> float:
        """Completion percentage (by files)."""
        if self.total_files == 0:
            return 0.0
        return (self.files_processed / self.total_files) * 100.0

    def get_elapsed_time(self) -> timedelta:
        """Elapsed time since start."""
        return timedelta(seconds=int(self.last_update_time - self.start_time))

    def format_progress_message(self) -> str:
        """Single-line progress string: files, paragraphs, elapsed, ETA, speed, errors."""
        percentage = self.get_percentage()
        elapsed = self.get_elapsed_time()
        eta = self.get_eta()
        speed = self.get_speed()
        msg = f"Progress: {self.files_processed}/{self.total_files} files ({percentage:.1f}%)"
        msg += f" | {self.paragraphs_processed:,} paragraphs"
        msg += f" | Elapsed: {str(elapsed).split('.')[0]}"
        if eta is not None:
            msg += f" | ETA: {str(eta).split('.')[0]}"
        msg += f" | Speed: {speed['files_per_hour']:.1f} files/hour"
        if self.errors:
            msg += f" | Errors: {len(self.errors)}"
        return msg

    def save_to_file(self, progress_file_path: Path) -> None:
        """Save progress to a JSON file (timestamp, counts, percentage, ETA, speed, error_count)."""
        eta = self.get_eta()
        progress_data = {
            "timestamp": datetime.now().isoformat(),
            "files_processed": self.files_processed,
            "total_files": self.total_files,
            "paragraphs_processed": self.paragraphs_processed,
            "batches_processed": self.batches_processed,
            "percentage": self.get_percentage(),
            "elapsed_time_seconds": self.last_update_time - self.start_time,
            "eta_seconds": eta.total_seconds() if eta is not None else None,
            "speed": self.get_speed(),
            "error_count": len(self.errors),
        }
        try:
            progress_file_path.parent.mkdir(parents=True, exist_ok=True)
            with open(progress_file_path, "w", encoding="utf-8") as f:
                json.dump(progress_data, f, indent=2)
        except Exception as e:
            logger.warning("Could not save progress file: %s", e)


def get_checkpoint_path(dataset_name: str) -> Path:
    """Get the checkpoint file path for a dataset.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Path to checkpoint file
    """
    preprocessed_path = cfg.DATA_PATH / dataset_name / "preprocessed" / f"{dataset_name}.txt"
    return preprocessed_path.parent / f".{dataset_name}_checkpoint.json"


def get_progress_path(dataset_name: str) -> Path:
    """Get the progress file path for a dataset.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Path to progress file
    """
    preprocessed_path = cfg.DATA_PATH / dataset_name / "preprocessed" / f"{dataset_name}.txt"
    return preprocessed_path.parent / f".{dataset_name}_progress.json"


def get_statistics_path(dataset_name: str) -> Path:
    """Get the statistics file path for a dataset.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Path to statistics file
    """
    preprocessed_path = cfg.DATA_PATH / dataset_name / "preprocessed" / f"{dataset_name}.txt"
    return preprocessed_path.parent / f".{dataset_name}_statistics.json"


def save_checkpoint(
    dataset_name: str,
    files_processed: int,
    total_files: int,
    paragraphs_processed: int,
    current_file_index: int,
    overlap_paragraphs: List[str],
    current_batch: List[str],
    output_file_position: int,
    bytes_in_batch: int
) -> None:
    """Save checkpoint state for resuming preprocessing.
    
    Args:
        dataset_name: Name of the dataset
        files_processed: Number of files processed
        total_files: Total number of files
        paragraphs_processed: Number of paragraphs processed
        current_file_index: Current file index
        overlap_paragraphs: Overlap paragraphs for next batch
        current_batch: Current incomplete batch
        output_file_position: Position in output file
        bytes_in_batch: Bytes accumulated in current batch
    """
    checkpoint_path = get_checkpoint_path(dataset_name)
    checkpoint_path.parent.mkdir(exist_ok=True, parents=True)
    
    checkpoint = {
        "dataset_name": dataset_name,
        "files_processed": files_processed,
        "total_files": total_files,
        "paragraphs_processed": paragraphs_processed,
        "current_file_index": current_file_index,
        "overlap_paragraphs": overlap_paragraphs,
        "current_batch": current_batch,
        "output_file_position": output_file_position,
        "bytes_in_batch": bytes_in_batch,
        "timestamp": datetime.now().isoformat()
    }
    
    try:
        with open(checkpoint_path, 'w', encoding='utf-8') as f:
            json.dump(checkpoint, f, indent=2, ensure_ascii=False)
        logger.debug(f"Checkpoint saved: {checkpoint_path}")
    except Exception as e:
        logger.warning(f"Failed to save checkpoint: {e}")


def load_checkpoint(dataset_name: str) -> Optional[Dict[str, Any]]:
    """Load checkpoint state if it exists.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Checkpoint dictionary if exists, None otherwise
    """
    checkpoint_path = get_checkpoint_path(dataset_name)
    
    if not checkpoint_path.exists():
        return None
    
    try:
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            checkpoint = json.load(f)
        logger.info(f"Checkpoint found: {checkpoint_path}")
        logger.info(f"  Files processed: {checkpoint.get('files_processed', 0)}/{checkpoint.get('total_files', 0)}")
        logger.info(f"  Paragraphs processed: {checkpoint.get('paragraphs_processed', 0)}")
        return checkpoint
    except Exception as e:
        logger.warning(f"Failed to load checkpoint: {e}")
        return None


def delete_checkpoint(dataset_name: str) -> None:
    """Delete checkpoint file after successful completion.
    
    Args:
        dataset_name: Name of the dataset
    """
    checkpoint_path = get_checkpoint_path(dataset_name)
    if checkpoint_path.exists():
        try:
            checkpoint_path.unlink()
            logger.debug(f"Checkpoint deleted: {checkpoint_path}")
        except Exception as e:
            logger.warning(f"Failed to delete checkpoint: {e}")


def update_progress(
    dataset_name: str,
    files_processed: int,
    total_files: int,
    paragraphs_processed: int,
    start_time: float,
    files_per_hour: Optional[float] = None
) -> None:
    """Update progress file with current status.
    
    Args:
        dataset_name: Name of the dataset
        files_processed: Number of files processed
        total_files: Total number of files
        paragraphs_processed: Number of paragraphs processed
        start_time: Start time (timestamp)
        files_per_hour: Processing speed (optional)
    """
    progress_path = get_progress_path(dataset_name)
    progress_path.parent.mkdir(exist_ok=True, parents=True)
    
    elapsed_time = time.time() - start_time
    elapsed_timedelta = timedelta(seconds=int(elapsed_time))
    
    # Calculate ETA
    eta = None
    if files_per_hour and files_per_hour > 0 and total_files > 0:
        remaining_files = total_files - files_processed
        remaining_hours = remaining_files / files_per_hour
        eta = timedelta(seconds=int(remaining_hours * 3600))
    
    # Calculate speed if not provided
    if files_per_hour is None and elapsed_time > 0:
        files_per_hour = (files_processed / elapsed_time) * 3600 if files_processed > 0 else 0
    
    progress = {
        "dataset_name": dataset_name,
        "files_processed": files_processed,
        "total_files": total_files,
        "paragraphs_processed": paragraphs_processed,
        "elapsed_time": str(elapsed_timedelta),
        "eta": str(eta) if eta else "calculating...",
        "speed_files_per_hour": round(files_per_hour, 2) if files_per_hour else 0,
        "percentage_complete": round((files_processed / total_files * 100), 2) if total_files > 0 else 0,
        "last_updated": datetime.now().isoformat()
    }
    
    try:
        with open(progress_path, 'w', encoding='utf-8') as f:
            json.dump(progress, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.warning(f"Failed to update progress: {e}")


def save_statistics(
    dataset_name: str,
    total_files: int,
    files_processed: int,
    total_paragraphs: int,
    average_paragraph_length: float,
    total_processing_time: timedelta,
    output_file_size_mb: float,
    errors: int,
    output_file_path: Path
) -> None:
    """Save statistics report after preprocessing completion.
    
    Args:
        dataset_name: Name of the dataset
        total_files: Total number of files
        files_processed: Number of files processed
        total_paragraphs: Total number of paragraphs
        average_paragraph_length: Average words per paragraph
        total_processing_time: Total processing time
        output_file_size_mb: Output file size in MB
        errors: Number of errors encountered
        output_file_path: Path to output file
    """
    statistics_path = get_statistics_path(dataset_name)
    statistics_path.parent.mkdir(exist_ok=True, parents=True)
    
    statistics = {
        "dataset_name": dataset_name,
        "total_files": total_files,
        "files_processed": files_processed,
        "total_paragraphs": total_paragraphs,
        "average_paragraph_length": round(average_paragraph_length, 2),
        "total_processing_time": str(total_processing_time),
        "output_file_size_mb": round(output_file_size_mb, 2),
        "output_file_path": str(output_file_path),
        "errors": errors,
        "completion_date": datetime.now().isoformat()
    }
    
    try:
        with open(statistics_path, 'w', encoding='utf-8') as f:
            json.dump(statistics, f, indent=2, ensure_ascii=False)
        logger.info(f"Statistics saved: {statistics_path}")
    except Exception as e:
        logger.warning(f"Failed to save statistics: {e}")


def check_preprocessing_status(dataset_name: str) -> Dict[str, Any]:
    """Check the current status of preprocessing.
    
    Args:
        dataset_name: Name of the dataset
        
    Returns:
        Dictionary with status information
    """
    from lm_system.processing.preprocessed_datasets import get_preprocessed_path
    
    output_path = get_preprocessed_path(dataset_name)
    checkpoint_path = get_checkpoint_path(dataset_name)
    progress_path = get_progress_path(dataset_name)
    statistics_path = get_statistics_path(dataset_name)
    
    # Check if output file exists
    if not output_path.exists():
        return {"status": "not_started"}
    
    # Check if checkpoint exists (processing in progress)
    if checkpoint_path.exists():
        try:
            with open(checkpoint_path, 'r', encoding='utf-8') as f:
                checkpoint = json.load(f)
            
            progress_info = {}
            if progress_path.exists():
                try:
                    with open(progress_path, 'r', encoding='utf-8') as f:
                        progress_info = json.load(f)
                except:
                    pass
            
            return {
                "status": "in_progress",
                "files_processed": checkpoint.get("files_processed", 0),
                "total_files": checkpoint.get("total_files", 0),
                "paragraphs_processed": checkpoint.get("paragraphs_processed", 0),
                "percentage": round((checkpoint.get("files_processed", 0) / checkpoint.get("total_files", 1)) * 100, 2),
                "eta": progress_info.get("eta", "calculating..."),
                "elapsed_time": progress_info.get("elapsed_time", "unknown")
            }
        except Exception as e:
            logger.warning(f"Error reading checkpoint: {e}")
            return {"status": "error", "error": str(e)}
    
    # Check if statistics exist (processing complete)
    if statistics_path.exists():
        try:
            with open(statistics_path, 'r', encoding='utf-8') as f:
                stats = json.load(f)
            return {
                "status": "complete",
                "total_paragraphs": stats.get("total_paragraphs", 0),
                "file_size_mb": stats.get("output_file_size_mb", 0),
                "total_files": stats.get("total_files", 0),
                "files_processed": stats.get("files_processed", 0),
                "average_paragraph_length": stats.get("average_paragraph_length", 0),
                "total_processing_time": stats.get("total_processing_time", "unknown"),
                "errors": stats.get("errors", 0)
            }
        except Exception as e:
            logger.warning(f"Error reading statistics: {e}")
            return {"status": "complete", "error": "Could not read statistics"}
    
    # Output exists but no checkpoint or statistics (legacy or incomplete)
    return {
        "status": "unknown",
        "output_file_exists": True,
        "output_file_size_mb": round(output_path.stat().st_size / (1024 * 1024), 2)
    }
