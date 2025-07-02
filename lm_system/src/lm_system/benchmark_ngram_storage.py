
"""
N-gram Storage Benchmarking Script

This script systematically trains N-gram models with different storage backends
to determine which storage strategy performs best across all dataset sizes.

Usage:
    python benchmark_ngram_storage.py
"""

import time
import psutil
import os
import json
import csv
from pathlib import Path
from typing import Dict, Any, List, Tuple
import traceback
from datetime import datetime


import sys
sys.path.append('src')  

from lm_system.models.ngram import NgramModel
from lm_system.tokenizer import Tokenizer
from lm_system.dataset import Dataset
from lm_system.settings import get_logger

logger = get_logger(__name__)

class MemoryMonitor:
    """Monitor memory usage during training."""
    
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        self.peak_memory_mb = 0
        self.initial_memory_mb = 0
    
    def start(self):
        """Start monitoring memory."""
        self.initial_memory_mb = self.process.memory_info().rss / 1024 / 1024
        self.peak_memory_mb = self.initial_memory_mb
    
    def update(self):
        """Update peak memory if current usage is higher."""
        current_memory_mb = self.process.memory_info().rss / 1024 / 1024
        if current_memory_mb > self.peak_memory_mb:
            self.peak_memory_mb = current_memory_mb
    
    def get_peak_usage(self) -> float:
        """Get peak memory usage in MB."""
        return self.peak_memory_mb - self.initial_memory_mb


class NgramBenchmark:
    """Benchmark N-gram models with different storage backends."""
    
    def __init__(self, output_dir: str = "benchmark_results"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Benchmark configuration
        self.test_configs = self._create_test_configurations()
        self.results = []
        
        logger.info(f"Initialized benchmarking with {len(self.test_configs)} configurations")
        logger.info(f"Results will be saved to: {self.output_dir}")
    
    def _create_test_configurations(self) -> List[Dict[str, Any]]:
        """Create test configurations for different dataset sizes."""
        
        configs = []
        
        # Small datasets
        small_configs = [
            {"dataset": "dev", "vocab_size": 1000, "n": 2, "category": "small"},
            {"dataset": "dev", "vocab_size": 2000, "n": 2, "category": "small"},
            {"dataset": "dev", "vocab_size": 5000, "n": 2, "category": "small"},
            {"dataset": "dev", "vocab_size": 1000, "n": 3, "category": "small"},
            {"dataset": "dev", "vocab_size": 2000, "n": 3, "category": "small"},
        ]
        
        # Medium datasets  
        medium_configs = [
            {"dataset": "shakespeare", "vocab_size": 5000, "n": 2, "category": "medium"},
            {"dataset": "shakespeare", "vocab_size": 10000, "n": 2, "category": "medium"},
            {"dataset": "shakespeare", "vocab_size": 15000, "n": 2, "category": "medium"},
            {"dataset": "shakespeare", "vocab_size": 5000, "n": 3, "category": "medium"},
            {"dataset": "shakespeare", "vocab_size": 10000, "n": 3, "category": "medium"},
        ]
        
        # Large datasets (if available)
        large_configs = []
        available_datasets = [d["name"] for d in Dataset.available()]
        
        if "harry-potter" in available_datasets:
            large_configs.extend([
                {"dataset": "harry-potter", "vocab_size": 15000, "n": 2, "category": "large"},
                {"dataset": "harry-potter", "vocab_size": 20000, "n": 2, "category": "large"},
                {"dataset": "harry-potter", "vocab_size": 30000, "n": 2, "category": "large"},
                {"dataset": "harry-potter", "vocab_size": 15000, "n": 3, "category": "large"},
            ])
        
        if "gutenberg" in available_datasets:
            large_configs.extend([
                {"dataset": "gutenberg", "vocab_size": 20000, "n": 2, "category": "very_large"},
                {"dataset": "gutenberg", "vocab_size": 30000, "n": 2, "category": "very_large"},
                {"dataset": "gutenberg", "vocab_size": 50000, "n": 2, "category": "very_large"},
            ])
        
        # Combine all configurations with storage types
        all_base_configs = small_configs + medium_configs + large_configs
        storage_types = ["memory", "sqlite", "mmap"]
        
        for base_config in all_base_configs:
            for storage_type in storage_types:
                config = base_config.copy()
                config["storage_type"] = storage_type
                configs.append(config)
        
        return configs
    
    def _prepare_tokenizer(self, dataset_name: str, vocab_size: int) -> Tokenizer:
        """Prepare or train tokenizer for the dataset."""
        tokenizer_name = f"whitespace-{dataset_name}-{vocab_size}"
        
        try:
            # Try to load existing tokenizer
            tokenizer = Tokenizer.from_pretrained(tokenizer_name)
            logger.info(f"Using existing tokenizer: {tokenizer_name}")
            return tokenizer
        
        except (FileNotFoundError, ValueError):
            # Train new tokenizer
            logger.info(f"Training new tokenizer: {tokenizer_name}")
            from lm_system.tokenizer import WhitespaceTokenizer
            WhitespaceTokenizer.train(dataset_name, vocab_size)
            tokenizer = Tokenizer.from_pretrained(tokenizer_name)
            return tokenizer
    
    def _train_and_measure(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Train a single model and measure performance."""
        
        dataset_name = config["dataset"]
        vocab_size = config["vocab_size"]
        n = config["n"]
        storage_type = config["storage_type"]
        category = config["category"]
        
        logger.info(f"Training: {dataset_name}, vocab={vocab_size}, n={n}, storage={storage_type}")
        
        result = {
            "dataset": dataset_name,
            "vocab_size": vocab_size,
            "n": n,
            "storage_type": storage_type,
            "category": category,
            "timestamp": datetime.now().isoformat()
        }
        
        try:
            # Prepare tokenizer
            tokenizer = self._prepare_tokenizer(dataset_name, vocab_size)
            
            # Initialize memory monitor
            memory_monitor = MemoryMonitor()
            memory_monitor.start()
            
            # Start timing
            start_time = time.time()
            
            # Train model with specified storage type
            model = NgramModel.train(
                dataset_name=dataset_name,
                tokenizer=tokenizer,
                n=n,
                smoothing_method="laplace",
                max_vocab_size=vocab_size,
                storage_type=storage_type,  # Force specific storage type
                cache_size=10000,
                max_ngram_entries=10_000_000
            )
            
            # End timing
            end_time = time.time()
            training_time = end_time - start_time
            
            # Update memory monitor one final time
            memory_monitor.update()
            peak_memory = memory_monitor.get_peak_usage()
            
            # Get storage statistics if available
            storage_stats = {}
            if hasattr(model, 'get_storage_info'):
                storage_stats = model.get_storage_info()
            
            # Update result with success metrics
            result.update({
                "status": "success",
                "training_time_seconds": round(training_time, 2),
                "peak_memory_mb": round(peak_memory, 2),
                "model_name": model.trained_model_name,
                "actual_vocab_size": len(model.vocab),
                "storage_stats": storage_stats
            })
            
            logger.info(f"✓ Success: {training_time:.1f}s, {peak_memory:.1f}MB - {model.trained_model_name}")
            
        except Exception as e:
            # Record failure
            error_msg = str(e)
            result.update({
                "status": "failed",
                "error": error_msg,
                "training_time_seconds": None,
                "peak_memory_mb": None
            })
            
            logger.error(f"✗ Failed: {error_msg}")
            # Log full traceback for debugging
            logger.debug(traceback.format_exc())
        
        return result
    
    def run_benchmark(self, max_configs: int = None) -> None:
        """Run the complete benchmark suite."""
        
        logger.info("="*60)
        logger.info("STARTING N-GRAM STORAGE BENCHMARK")
        logger.info("="*60)
        
        configs_to_run = self.test_configs[:max_configs] if max_configs else self.test_configs
        
        logger.info(f"Running {len(configs_to_run)} benchmark configurations...")
        
        for i, config in enumerate(configs_to_run, 1):
            logger.info(f"\n[{i}/{len(configs_to_run)}] Running configuration:")
            logger.info(f"  Dataset: {config['dataset']}")
            logger.info(f"  Vocab Size: {config['vocab_size']}")
            logger.info(f"  N-gram: {config['n']}")
            logger.info(f"  Storage: {config['storage_type']}")
            logger.info(f"  Category: {config['category']}")
            
            result = self._train_and_measure(config)
            self.results.append(result)
            
            # Save intermediate results
            self._save_results()
            
            logger.info(f"Progress: {i}/{len(configs_to_run)} configurations completed")
        
        logger.info("\n" + "="*60)
        logger.info("BENCHMARK COMPLETED")
        logger.info("="*60)
        
        # Generate summary
        self._generate_summary()
    
    def _save_results(self) -> None:
        """Save results to JSON and CSV files."""
        
        # Save detailed JSON results
        json_file = self.output_dir / f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(json_file, 'w') as f:
            json.dump(self.results, f, indent=2)
        
        # Save CSV for easy analysis
        csv_file = self.output_dir / f"benchmark_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        
        if self.results:
            fieldnames = [
                'dataset', 'vocab_size', 'n', 'storage_type', 'category',
                'status', 'training_time_seconds', 'peak_memory_mb',
                'actual_vocab_size', 'model_name', 'timestamp'
            ]
            
            with open(csv_file, 'w', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                
                for result in self.results:
                    # Flatten result for CSV (exclude complex storage_stats)
                    row = {k: v for k, v in result.items() if k != 'storage_stats'}
                    writer.writerow(row)
        
        logger.info(f"Results saved to: {json_file} and {csv_file}")
    
    def _generate_summary(self) -> None:
        """Generate a summary of benchmark results."""
        
        if not self.results:
            logger.warning("No results to summarize")
            return
        
        logger.info("\n" + "="*50)
        logger.info("BENCHMARK SUMMARY")
        logger.info("="*50)
        
        # Success/failure counts
        successful = [r for r in self.results if r['status'] == 'success']
        failed = [r for r in self.results if r['status'] == 'failed']
        
        logger.info(f"Total configurations: {len(self.results)}")
        logger.info(f"Successful: {len(successful)}")
        logger.info(f"Failed: {len(failed)}")
        
        if not successful:
            logger.warning("No successful runs to analyze")
            return
        
        # Storage type performance summary
        logger.info("\n--- Performance by Storage Type ---")
        
        storage_types = set(r['storage_type'] for r in successful)
        
        for storage in storage_types:
            storage_results = [r for r in successful if r['storage_type'] == storage]
            
            if storage_results:
                avg_time = sum(r['training_time_seconds'] for r in storage_results) / len(storage_results)
                avg_memory = sum(r['peak_memory_mb'] for r in storage_results) / len(storage_results)
                success_rate = len(storage_results) / len([r for r in self.results if r['storage_type'] == storage])
                
                logger.info(f"{storage.upper()} Storage:")
                logger.info(f"  Success Rate: {success_rate:.1%}")
                logger.info(f"  Avg Training Time: {avg_time:.1f}s")
                logger.info(f"  Avg Peak Memory: {avg_memory:.1f}MB")
                logger.info(f"  Successful Runs: {len(storage_results)}")
        
        # Category performance
        logger.info("\n--- Performance by Dataset Category ---")
        
        categories = set(r['category'] for r in successful)
        
        for category in categories:
            category_results = [r for r in successful if r['category'] == category]
            
            if category_results:
                avg_time = sum(r['training_time_seconds'] for r in category_results) / len(category_results)
                avg_memory = sum(r['peak_memory_mb'] for r in category_results) / len(category_results)
                
                logger.info(f"{category.upper()} datasets:")
                logger.info(f"  Avg Training Time: {avg_time:.1f}s")
                logger.info(f"  Avg Peak Memory: {avg_memory:.1f}MB")
                logger.info(f"  Successful Runs: {len(category_results)}")
        
        # Best performing storage by category
        logger.info("\n--- Recommended Storage by Category ---")
        
        for category in categories:
            category_results = [r for r in successful if r['category'] == category]
            
            if category_results:
                # Group by storage type
                storage_performance = {}
                for storage in storage_types:
                    storage_category_results = [r for r in category_results if r['storage_type'] == storage]
                    if storage_category_results:
                        avg_time = sum(r['training_time_seconds'] for r in storage_category_results) / len(storage_category_results)
                        avg_memory = sum(r['peak_memory_mb'] for r in storage_category_results) / len(storage_category_results)
                        success_rate = len(storage_category_results) / len([r for r in self.results 
                                                                         if r['storage_type'] == storage and r['category'] == category])
                        
                        # Combined score (lower is better) - weight time and memory equally
                        combined_score = avg_time + (avg_memory / 100)  # Scale memory to similar range as time
                        storage_performance[storage] = {
                            'score': combined_score,
                            'success_rate': success_rate,
                            'avg_time': avg_time,
                            'avg_memory': avg_memory
                        }
                
                if storage_performance:
                    # Find best storage (highest success rate, then lowest combined score)
                    best_storage = max(storage_performance.items(), 
                                     key=lambda x: (x[1]['success_rate'], -x[1]['score']))
                    
                    logger.info(f"{category.upper()} datasets: {best_storage[0].upper()} storage recommended")
                    logger.info(f"  Success Rate: {best_storage[1]['success_rate']:.1%}")
                    logger.info(f"  Avg Time: {best_storage[1]['avg_time']:.1f}s")
                    logger.info(f"  Avg Memory: {best_storage[1]['avg_memory']:.1f}MB")


def main():
    """Main function to run the benchmark."""
    
    benchmark = NgramBenchmark(output_dir="benchmark_results")
    
    # Run benchmark
    # benchmark.run_benchmark(max_configs=5)  # For testing with just 5 configurations
    benchmark.run_benchmark()  # Run all configurations


if __name__ == "__main__":
    main()