"""Performance timing utilities for the lm_system package.

This module provides tools for measuring and logging the execution time of
different components in the language model system.
"""

import time
import json
from datetime import datetime
from typing import Dict, List, Any
from pathlib import Path
import lm_system.settings as cfg
from lm_system.settings import get_logger

logger = get_logger("timing")


class ModelTimer:
    """Timer utility for measuring and logging component performance.
    
    This class provides methods to track execution time of different components
    in the language model system, generate reports, and optionally save timing
    data to JSON files for further analysis.
    
    Attributes:
        timings: Dictionary mapping component names to lists of execution times
        start_times: Dictionary mapping component names to start timestamps
        save_to_file: Whether to save timing data to JSON files
        filename_prefix: Prefix for JSON output filenames
    """
    
    def __init__(self, save_to_file=False, filename_prefix="timing_report"):
        """Initialize the timer.
        
        Args:
            save_to_file: Whether to save timing data to JSON files
            filename_prefix: Prefix for JSON output filenames
        """
        self.timings = {}
        self.start_times = {}
        self.save_to_file = save_to_file
        self.filename_prefix = filename_prefix
    
    def start(self, component):
        """Start timing a component.
        
        Args:
            component: Name of the component to time
        """
        self.start_times[component] = time.time()
    
    def stop(self, component):
        """Stop timing a component and record the duration.
        
        Args:
            component: Name of the component to stop timing
            
        Returns:
            float: The elapsed time in seconds
            
        Raises:
            Warning: If component was never started (doesn't raise exception)
        """
        if component not in self.start_times:
            logger.warning(f"Timing for {component} was never started")
            return 0
        
        elapsed = time.time() - self.start_times[component]
        
        if component not in self.timings:
            self.timings[component] = []
        
        self.timings[component].append(elapsed)
        del self.start_times[component]
        return elapsed
    
    def log_report(self, model_name=None, tokens_generated=None):
        """Log a summary of timings to the console.
        
        Args:
            model_name: Name of the model being timed (optional)
            tokens_generated: Number of tokens generated (optional)
        """
        if not self.timings:
            return
        
        # Calculate summary statistics
        summary = self._calculate_summary()
        
        # Log important metrics
        logger.info("=== Generation Performance ===")
        if model_name:
            logger.info(f"Model: {model_name}")
        if tokens_generated and "total_generation" in summary:
            tokens_per_sec = tokens_generated / summary["total_generation"]["total_seconds"]
            logger.info(f"Speed: {tokens_per_sec:.2f} tokens/second")
        
        # Sort components by total time (most time-consuming first)
        sorted_components = sorted(
            summary.items(), 
            key=lambda x: x[1]["total_seconds"], 
            reverse=True
        )
        
        for component, stats in sorted_components:
            logger.info(f"{component}: {stats['total_seconds']:.4f}s total, {stats['avg_seconds']:.4f}s avg ({stats['calls']} calls)")
    
    def _calculate_summary(self):
        """Helper method to calculate summary statistics.
        
        Returns:
            dict: Summary statistics for all timed components
        """
        summary = {}
        for component, times in self.timings.items():
            total = sum(times)
            avg = total / len(times) if times else 0
            summary[component] = {
                "total_seconds": round(total, 4),
                "calls": len(times),
                "avg_seconds": round(avg, 4)
            }
        return summary
        
    def save_combined_report(self, model_timer, model_name=None):
        """Save combined timing data from both the pipeline and model timers.
        
        Args:
            model_timer: ModelTimer instance containing model timing data
            model_name: Name of the model being timed
        """
        if not self.save_to_file:
            return
            
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            # Use the full model name and timestamp for the filename
            if model_name:
                filename = f"{model_name}_{timestamp}.json"
            else:
                filename = f"unknown_model_{timestamp}.json"
            
            # Use pathlib for path handling
            timing_dir = Path(cfg.TIMING_PATH)
            timing_dir.mkdir(exist_ok=True, parents=True)
            
            filepath = timing_dir / filename
            
            # Calculate summary stats for both timers
            pipeline_summary = self._calculate_summary()
            model_summary = model_timer._calculate_summary() if hasattr(model_timer, "timings") else {}
            
            # Combine into a structured report
            combined_data = {
                "model": model_name,
                "timestamp": timestamp,
                "timings": {
                    "pipeline": pipeline_summary,
                    "model": model_summary
                }
            }
            
            with open(filepath, 'w') as f:
                json.dump(combined_data, f, indent=2)
            
            logger.info(f"Combined timing data saved to {filepath}")
        except Exception as e:
            logger.error(f"Failed to save combined timing data: {e}")
    
    def reset(self):
        """Reset all timing data."""
        self.timings = {}
        self.start_times = {}
