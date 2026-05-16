"""Performance Profiling Utilities (Issue #14)

This module provides performance profiling tools for training loops,
data loading, and model operations.
"""
import cProfile
import pstats
import io
import time
import psutil
import os
from pathlib import Path
from contextlib import contextmanager
from typing import Optional, Dict, Any
import lm_system.settings as cfg

logger = cfg.MODULE_LOG


class TrainingProfiler:
    """Profiler for tracking training performance metrics."""
    
    def __init__(self, profile_dir: Optional[Path] = None):
        """Initialize the profiler.
        
        Args:
            profile_dir: Directory to save profile data (default: logs/profile)
        """
        self.profile_dir = profile_dir or cfg.PROFILE_DIR
        self.profile_dir.mkdir(parents=True, exist_ok=True)
        self.start_time = None
        self.metrics = {}
        self.process = psutil.Process(os.getpid())
    
    def start(self):
        """Start profiling."""
        self.start_time = time.time()
        self.initial_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        logger.info(f"Profiling started. Initial memory: {self.initial_memory:.2f} MB")
    
    def record_checkpoint(self, name: str, **kwargs):
        """Record a performance checkpoint.
        
        Args:
            name: Checkpoint name
            **kwargs: Additional metrics to record
        """
        elapsed = time.time() - self.start_time if self.start_time else 0
        current_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        memory_delta = current_memory - self.initial_memory
        
        checkpoint = {
            'name': name,
            'elapsed_time': elapsed,
            'memory_mb': current_memory,
            'memory_delta_mb': memory_delta,
            **kwargs
        }
        
        self.metrics[name] = checkpoint
        logger.info(f"Checkpoint [{name}]: {elapsed:.2f}s, Memory: {current_memory:.2f} MB (+{memory_delta:.2f} MB)")
        
        return checkpoint
    
    def get_summary(self) -> Dict[str, Any]:
        """Get profiling summary."""
        total_time = time.time() - self.start_time if self.start_time else 0
        final_memory = self.process.memory_info().rss / 1024 / 1024  # MB
        memory_delta = final_memory - self.initial_memory
        
        return {
            'total_time_seconds': total_time,
            'initial_memory_mb': self.initial_memory,
            'final_memory_mb': final_memory,
            'memory_delta_mb': memory_delta,
            'checkpoints': self.metrics
        }
    
    def save_report(self, filename: str):
        """Save profiling report to file.
        
        Args:
            filename: Name of the report file
        """
        report_path = self.profile_dir / filename
        summary = self.get_summary()
        
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("Training Performance Profile\n")
            f.write("=" * 80 + "\n\n")
            f.write(f"Total Time: {summary['total_time_seconds']:.2f} seconds\n")
            f.write(f"Initial Memory: {summary['initial_memory_mb']:.2f} MB\n")
            f.write(f"Final Memory: {summary['final_memory_mb']:.2f} MB\n")
            f.write(f"Memory Delta: {summary['memory_delta_mb']:.2f} MB\n\n")
            f.write("Checkpoints:\n")
            f.write("-" * 80 + "\n")
            
            for name, checkpoint in summary['checkpoints'].items():
                f.write(f"\n{name}:\n")
                for key, value in checkpoint.items():
                    if key != 'name':
                        if isinstance(value, float):
                            f.write(f"  {key}: {value:.4f}\n")
                        else:
                            f.write(f"  {key}: {value}\n")
        
        logger.info(f"Saved profiling report to {report_path}")


@contextmanager
def profile_function(func_name: str, save_to_file: bool = True):
    """Context manager for profiling a function with cProfile.
    
    Args:
        func_name: Name of the function being profiled
        save_to_file: Whether to save profile to file
    """
    profiler = cProfile.Profile()
    profiler.enable()
    
    try:
        yield profiler
    finally:
        profiler.disable()
        
        if save_to_file:
            stats_path = cfg.PROFILE_DIR / f"{func_name}_profile.stats"
            
            # Save raw stats
            profiler.dump_stats(str(stats_path))
            
            # Generate readable report
            s = io.StringIO()
            stats = pstats.Stats(profiler, stream=s)
            stats.strip_dirs().sort_stats(pstats.SortKey.CUMULATIVE)
            stats.print_stats(20)  # Top 20 functions
            
            # Save readable report
            report_path = cfg.PROFILE_DIR / f"{func_name}_profile.txt"
            with open(report_path, 'w') as f:
                f.write(s.getvalue())
            
            logger.info(f"Saved profile to {stats_path} and {report_path}")
            
            # Print summary to console
            print(f"\n{'='*60}")
            print(f"Profile Summary: {func_name}")
            print(f"{'='*60}")
            print(s.getvalue()[:1000])  # Print first 1000 chars
            print(f"{'='*60}\n")


def profile_training_step(epoch: int, batch_idx: int, loss: float, 
                          batch_time: float, memory_mb: float) -> Dict[str, Any]:
    """Profile a single training step.
    
    Args:
        epoch: Current epoch number
        batch_idx: Current batch index
        loss: Loss value for this batch
        batch_time: Time taken for this batch
        memory_mb: Current memory usage in MB
        
    Returns:
        Dictionary with profiling metrics
    """
    return {
        'epoch': epoch,
        'batch': batch_idx,
        'loss': loss,
        'batch_time': batch_time,
        'memory_mb': memory_mb,
        'timestamp': time.time()
    }


def get_memory_usage() -> Dict[str, float]:
    """Get current memory usage statistics.
    
    Returns:
        Dictionary with memory statistics in MB
    """
    process = psutil.Process(os.getpid())
    mem_info = process.memory_info()
    
    return {
        'rss_mb': mem_info.rss / 1024 / 1024,  # Resident Set Size
        'vms_mb': mem_info.vms / 1024 / 1024,  # Virtual Memory Size
        'percent': process.memory_percent()
    }

