#!/usr/bin/env python3
"""
Comprehensive benchmarking script for N-gram models.
Tests both memory-mapped and in-memory storage performance.

"""

import sys
from pathlib import Path

# Add src directory to Python path for imports
project_root = Path(__file__).parent
src_path = project_root / "src"
sys.path.insert(0, str(src_path))

import time
import psutil
import os
import pandas as pd
import gc
import tracemalloc
from typing import Dict, List, Any
import yaml
import json

# Import your model classes
from lm_system.models.ngram import NgramModel
from lm_system.models.model import Model
from lm_system.tokenizer import Tokenizer
import lm_system.settings as cfg
from lm_system.settings import get_logger

logger = get_logger(__name__)

class ModelBenchmark:
    """Comprehensive benchmarking for N-gram models."""
    
    def __init__(self, results_file: str = "ngram_benchmark_results.csv"):
        self.results_file = Path(cfg.BASE_PATH) / results_file
        self.results = []
        self.test_texts = [
            "The quick brown fox jumps over the lazy dog.",
            "Natural language processing is a subfield of artificial intelligence.",
            "Machine learning models require careful evaluation and testing.",
            "This is a test sentence for benchmarking performance.",
            "Large language models have revolutionized natural language understanding."
        ]
        
    def discover_models(self) -> List[Dict[str, Any]]:
        """Find all available trained models."""
        logger.info("Discovering available models...")
        
        models = []
        model_configs = Model.available()
        
        for config in model_configs:
            if config.get('model_type') == 'ngram':
                model_info = {
                    'name': config['trained_model_name'],
                    'dataset': config.get('dataset_name', 'unknown'),
                    'n_gram': config.get('n', 'unknown'),
                    'vocab_size': config.get('vocab_size', 'unknown'),
                    'storage_type': config.get('storage_type', 'unknown'),
                    'config': config
                }
                models.append(model_info)
        
        logger.info(f"Found {len(models)} n-gram models")
        return models
    
    def get_model_file_size(self, model_name: str) -> Dict[str, float]:
        """Get file sizes for a model."""
        model_dir = Path(cfg.MODEL_PATH) / "ngram" / model_name
        sizes = {}
        
        if not model_dir.exists():
            return sizes
            
        # Check for different file types
        file_types = {
            'ngram_counts_pkl': 'ngram_counts.pkl',
            'metadata_pkl': 'metadata.pkl', 
            'ngrams_mmap': 'ngrams.mmap',
            'config_yaml': f'../config/{model_name}.yaml'
        }
        
        for file_type, filename in file_types.items():
            file_path = model_dir / filename
            if file_path.exists():
                sizes[file_type] = file_path.stat().st_size / (1024 * 1024)  # MB
        
        return sizes
    
    def benchmark_model_loading(self, model_info: Dict[str, Any]) -> Dict[str, Any]:
        """Benchmark model loading performance."""
        logger.info(f"Benchmarking loading for {model_info['name']}")
        
        # Force garbage collection before test
        gc.collect()
        
        # Start memory tracking
        tracemalloc.start()
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024  # MB
        
        # Time the model loading
        start_time = time.time()
        try:
            # Try different loading methods based on storage type
            if model_info['storage_type'] in ['mmap', 'memory']:
                # New models with storage type
                model = NgramModel(
                    n=model_info['n_gram'],
                    trained_model_name=model_info['name'],
                    storage_type=model_info['storage_type']
                )
            else:
                # Legacy models - try Model.from_pretrained first
                try:
                    model = Model.from_pretrained(model_info['name'])
                except:
                    # If that fails, try direct NgramModel loading
                    model = NgramModel(
                        n=model_info['n_gram'],
                        trained_model_name=model_info['name'],
                        storage_type='memory'  # Default for legacy
                    )
            
            loading_time = time.time() - start_time
            loading_success = True
            error_msg = None
            
        except Exception as e:
            loading_time = time.time() - start_time
            loading_success = False
            error_msg = str(e)
            model = None
            logger.warning(f"Failed to load model {model_info['name']}: {e}")
        
        # Measure memory after loading
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        memory_increase = final_memory - initial_memory
        
        # Get peak memory during loading
        current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_memory_mb = peak / 1024 / 1024
        
        result = {
            'loading_time_seconds': loading_time,
            'loading_success': loading_success,
            'error_message': error_msg,
            'memory_increase_mb': memory_increase,
            'peak_memory_mb': peak_memory_mb,
            'model_object': model  # Keep for inference tests
        }
        
        return result
    
    def benchmark_inference(self, model, model_info: Dict[str, Any]) -> Dict[str, Any]:
        """Benchmark inference performance."""
        logger.info(f"Benchmarking inference for {model_info['name']}")
        
        if model is None:
            return {
                'single_inference_time': None,
                'batch_inference_time': None,
                'inference_memory_mb': None,
                'tokens_per_second': None
            }
        
        # Single text inference
        process = psutil.Process(os.getpid())
        initial_memory = process.memory_info().rss / 1024 / 1024
        
        single_times = []
        for text in self.test_texts[:3]:  # Test on first 3 texts
            start_time = time.time()
            try:
                _ = model(text)
                inference_time = time.time() - start_time
                single_times.append(inference_time)
            except Exception as e:
                logger.warning(f"Inference failed for {model_info['name']}: {e}")
                single_times.append(None)
        
        # Batch inference
        start_time = time.time()
        try:
            for text in self.test_texts:
                _ = model(text)
            batch_time = time.time() - start_time
            
            # Estimate tokens per second (rough estimate)
            total_tokens = sum(len(text.split()) for text in self.test_texts)
            tokens_per_second = total_tokens / batch_time if batch_time > 0 else 0
        except Exception as e:
            logger.warning(f"Batch inference failed for {model_info['name']}: {e}")
            batch_time = None
            tokens_per_second = None
        
        # Memory after inference
        final_memory = process.memory_info().rss / 1024 / 1024
        inference_memory = final_memory - initial_memory
        
        valid_times = [t for t in single_times if t is not None]
        avg_single_time = sum(valid_times) / len(valid_times) if valid_times else None
        
        return {
            'single_inference_time': avg_single_time,
            'batch_inference_time': batch_time,
            'inference_memory_mb': inference_memory,
            'tokens_per_second': tokens_per_second
        }
    
    def run_comprehensive_benchmark(self):
        """Run complete benchmark suite."""
        logger.info("Starting comprehensive benchmark...")
        
        # Discover available models
        models = self.discover_models()
        
        if not models:
            logger.warning("No models found for benchmarking")
            return
        
        # Benchmark each model
        for model_info in models:
            logger.info(f"Benchmarking model: {model_info['name']}")
            
            # Get file sizes
            file_sizes = self.get_model_file_size(model_info['name'])
            
            # Benchmark loading
            loading_results = self.benchmark_model_loading(model_info)
            
            # Benchmark inference (if loading succeeded)
            inference_results = self.benchmark_inference(
                loading_results['model_object'], 
                model_info
            )
            
            # Compile results
            result = {
                'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
                'model_name': model_info['name'],
                'dataset': model_info['dataset'],
                'n_gram': model_info['n_gram'],
                'vocab_size': model_info['vocab_size'],
                'storage_type': model_info['storage_type'],
                
                # File sizes
                'file_size_ngram_counts_mb': file_sizes.get('ngram_counts_pkl', 0),
                'file_size_metadata_mb': file_sizes.get('metadata_pkl', 0),
                'file_size_mmap_mb': file_sizes.get('ngrams_mmap', 0),
                'file_size_config_mb': file_sizes.get('config_yaml', 0),
                'total_file_size_mb': sum(file_sizes.values()),
                
                # Loading performance
                'loading_time_seconds': loading_results['loading_time_seconds'],
                'loading_success': loading_results['loading_success'],
                'loading_memory_increase_mb': loading_results['memory_increase_mb'],
                'loading_peak_memory_mb': loading_results['peak_memory_mb'],
                
                # Inference performance
                'single_inference_time_seconds': inference_results['single_inference_time'],
                'batch_inference_time_seconds': inference_results['batch_inference_time'],
                'inference_memory_mb': inference_results['inference_memory_mb'],
                'tokens_per_second': inference_results['tokens_per_second'],
                
                # Error information
                'error_message': loading_results['error_message']
            }
            
            self.results.append(result)
            
            # Clean up model object to free memory
            if loading_results['model_object']:
                del loading_results['model_object']
            gc.collect()
            
            logger.info(f"Completed benchmarking {model_info['name']}")
    
    def save_results(self):
        """Save benchmark results to CSV and JSON."""
        if not self.results:
            logger.warning("No results to save")
            return
        
        # Save as CSV
        df = pd.DataFrame(self.results)
        df.to_csv(self.results_file, index=False)
        logger.info(f"Results saved to {self.results_file}")
        
        # Also save as JSON for detailed analysis
        json_file = self.results_file.with_suffix('.json')
        with open(json_file, 'w') as f:
            json.dump(self.results, f, indent=2, default=str)
        logger.info(f"Detailed results saved to {json_file}")
        
        # Print summary
        self.print_summary()
    
    def print_summary(self):
        """Print benchmark summary."""
        if not self.results:
            return
            
        df = pd.DataFrame(self.results)
        
        print("\n" + "="*80)
        print("BENCHMARK SUMMARY")
        print("="*80)
        
        # Group by storage type
        for storage_type in df['storage_type'].unique():
            if storage_type == 'unknown':
                continue
                
            subset = df[df['storage_type'] == storage_type]
            print(f"\n{storage_type.upper()} STORAGE:")
            print("-" * 40)
            
            for _, row in subset.iterrows():
                print(f"Model: {row['model_name']}")
                print(f"  Dataset: {row['dataset']}, Vocab: {row['vocab_size']}")
                print(f"  Loading: {row['loading_time_seconds']:.3f}s")
                if row['single_inference_time_seconds']:
                    print(f"  Inference: {row['single_inference_time_seconds']:.4f}s")
                print(f"  File Size: {row['total_file_size_mb']:.1f}MB")
                print(f"  Memory: {row['loading_memory_increase_mb']:.1f}MB")
                print()


def main():
    """Main benchmark execution."""
    benchmark = ModelBenchmark()
    
    try:
        benchmark.run_comprehensive_benchmark()
        benchmark.save_results()
        
        print(f"\nBenchmark complete! Results saved to:")
        print(f"  CSV: {benchmark.results_file}")
        print(f"  JSON: {benchmark.results_file.with_suffix('.json')}")
        
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        raise


if __name__ == "__main__":
    main()