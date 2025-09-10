#!/usr/bin/env python3
"""
Inference Performance Benchmark for N-gram Models

Measures the key metrics requested by supervisor:
1. Size in memory - RAM usage when model is loaded
2. Initial loading time - Time to load model from disk  
3. Prediction speed - How fast inference runs

Usage:
    python inference_benchmark.py --models all
"""

import argparse
import time
import psutil
import os
import gc
import torch
from pathlib import Path
from typing import List, Dict, Any
import json

from lm_system.models.ngram import NgramModel
from lm_system.tokenizer import Tokenizer
from lm_system.settings import get_logger

logger = get_logger(__name__)


class ModelInferenceBenchmark:
    """Benchmark inference performance focusing on memory, loading, and speed."""
    
    def __init__(self):
        self.process = psutil.Process(os.getpid())
        
        # Simple test input - just needs to be tokenizable
        self.simple_test_input = "the quick brown"
        
    def get_memory_usage_mb(self) -> float:
        """Get current process memory usage in MB."""
        return self.process.memory_info().rss / 1024 / 1024
    
    def get_file_sizes(self, model_name: str) -> Dict[str, float]:
        """Get file sizes for saved model."""
        # Use absolute paths based on your project structure
        base_path = Path("/mnt/ceph/storage/data-in-progress/data-teaching/projects/project-lm-ss25")
        model_dir = base_path / "generated/models/ngram" / model_name
        config_file = base_path / "generated/models/config" / f"{model_name}.yaml"
        
        sizes = {}
        
        # Model-specific files
        if model_name.endswith("-mmap"):
            mmap_file = model_dir / "ngrams.mmap"
            metadata_file = model_dir / "metadata.pkl"
            
            if mmap_file.exists():
                sizes["ngrams_file_mb"] = mmap_file.stat().st_size / 1024 / 1024
            if metadata_file.exists():
                sizes["metadata_file_kb"] = metadata_file.stat().st_size / 1024
        else:
            pickle_file = model_dir / "ngram_counts.pkl"
            if pickle_file.exists():
                sizes["model_file_mb"] = pickle_file.stat().st_size / 1024 / 1024
                
        # Config file
        if config_file.exists():
            sizes["config_file_kb"] = config_file.stat().st_size / 1024
            
        return sizes
    
    def benchmark_model_loading(self, model_name: str, tokenizer_name: str) -> Dict[str, Any]:
        """Benchmark model loading and measure memory impact."""
        
        # Extract storage type from model name
        storage_type = "memory" if model_name.endswith("-memory") else "mmap"
        
        logger.info(f"Benchmarking: {model_name}")
        logger.info(f"Storage type: {storage_type}")
        
        # Force garbage collection and measure baseline
        gc.collect()
        baseline_memory = self.get_memory_usage_mb()
        
        # 1. TOKENIZER LOADING
        tokenizer_start = time.time()
        try:
            tokenizer = Tokenizer.from_pretrained(tokenizer_name)
            tokenizer_load_time = time.time() - tokenizer_start
            memory_after_tokenizer = self.get_memory_usage_mb()
        except Exception as e:
            logger.error(f"Failed to load tokenizer {tokenizer_name}: {e}")
            return {"error": f"Tokenizer loading failed: {e}"}
        
        # 2. MODEL LOADING  
        model_start = time.time()
        try:
            model = NgramModel(
                n=2,
                tokenizer=tokenizer,
                smoothing_method="laplace", 
                trained_model_name=model_name,
                storage_type=storage_type
            )
            model_load_time = time.time() - model_start
            memory_after_model = self.get_memory_usage_mb()
            
        except Exception as e:
            logger.error(f"Failed to load model {model_name}: {e}")
            return {"error": f"Model loading failed: {e}"}
        
        # 3. PREDICTION SPEED TEST
        # Warm up
        for _ in range(3):
            try:
                _ = model(self.simple_test_input)
            except Exception as e:
                logger.warning(f"Prediction warmup failed: {e}")
                break
        
        # Measure prediction speed
        prediction_times = []
        for _ in range(50):  # 50 predictions for average
            pred_start = time.time()
            try:
                _ = model(self.simple_test_input)
                pred_time = time.time() - pred_start
                prediction_times.append(pred_time * 1000)  # Convert to ms
            except Exception as e:
                logger.warning(f"Prediction failed: {e}")
                break
        
        # 4. COLLECT FILE SIZE INFO
        file_sizes = self.get_file_sizes(model_name)
        
        # Calculate memory metrics
        tokenizer_memory_mb = memory_after_tokenizer - baseline_memory
        model_memory_mb = memory_after_model - memory_after_tokenizer
        total_memory_mb = memory_after_model - baseline_memory
        
        # Calculate prediction metrics
        avg_prediction_time_ms = sum(prediction_times) / len(prediction_times) if prediction_times else 0
        predictions_per_second = 1000 / avg_prediction_time_ms if avg_prediction_time_ms > 0 else 0
        
        result = {
            # Model identification
            "model_name": model_name,
            "storage_type": storage_type,
            "tokenizer_name": tokenizer_name,
            
            # MEMORY METRICS (Key supervisor requirement)
            "baseline_memory_mb": baseline_memory,
            "memory_after_loading_mb": memory_after_model,
            "tokenizer_memory_usage_mb": tokenizer_memory_mb,
            "model_memory_usage_mb": model_memory_mb,
            "total_memory_increase_mb": total_memory_mb,
            
            # LOADING TIME METRICS (Key supervisor requirement)  
            "tokenizer_load_time_sec": tokenizer_load_time,
            "model_load_time_sec": model_load_time,
            "total_load_time_sec": tokenizer_load_time + model_load_time,
            
            # PREDICTION SPEED METRICS (Key supervisor requirement)
            "avg_prediction_time_ms": avg_prediction_time_ms,
            "predictions_per_second": predictions_per_second,
            "successful_predictions": len(prediction_times),
            
            # FILE SIZE METRICS
            "file_sizes": file_sizes,
            "vocab_size": len(model.vocab),
            
            # Status
            "benchmark_success": True
        }
        
        # Clean up
        del model
        del tokenizer
        gc.collect()
        
        # Log key results
        logger.info(f"Results for {model_name}:")
        logger.info(f"  Memory usage: +{total_memory_mb:.1f} MB")
        logger.info(f"  Load time: {model_load_time:.3f} sec")
        logger.info(f"  Prediction speed: {predictions_per_second:.1f} pred/sec")
        
        return result
    
    def run_benchmark(self, model_names: List[str]) -> List[Dict[str, Any]]:
        """Run benchmarks for all specified models."""
        
        # Model to tokenizer mapping
        tokenizer_mapping = {
            "ngram-2-dev-whitespace-laplace-433-memory": "whitespace-dev-50000",
            "ngram-2-dev-whitespace-laplace-433-mmap": "whitespace-dev-50000",
            "ngram-2-shakespeare-whitespace-laplace-60647-memory": "whitespace-shakespeare-100000", 
            "ngram-2-shakespeare-whitespace-laplace-60647-mmap": "whitespace-shakespeare-100000",
            "ngram-2-harry-potter-whitespace-laplace-68846-memory": "whitespace-harry-potter-100000",
            "ngram-2-harry-potter-whitespace-laplace-68846-mmap": "whitespace-harry-potter-100000",
            "ngram-2-gutenberg-whitespace-laplace-100002-memory": "whitespace-gutenberg-100000",
            "ngram-2-gutenberg-whitespace-laplace-100002-mmap": "whitespace-gutenberg-100000"
        }
        
        results = []
        
        for model_name in model_names:
            if model_name not in tokenizer_mapping:
                logger.warning(f"No tokenizer mapping for {model_name}")
                continue
                
            tokenizer_name = tokenizer_mapping[model_name]
            
            try:
                result = self.benchmark_model_loading(model_name, tokenizer_name)
                results.append(result)
                
                # Brief pause between models
                time.sleep(1)
                
            except Exception as e:
                logger.error(f"Benchmark failed for {model_name}: {e}")
                results.append({
                    "model_name": model_name, 
                    "benchmark_success": False,
                    "error": str(e)
                })
        
        return results
    
    def save_results(self, results: List[Dict[str, Any]], output_file: str):
        """Save results and create summary."""
        
        # Save detailed results
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2)
        logger.info(f"Detailed results saved to {output_file}")
        
        # Create summary table
        summary_file = output_file.replace('.json', '_summary.csv')
        self.create_summary_table(results, summary_file)
    
    def create_summary_table(self, results: List[Dict[str, Any]], output_file: str):
        """Create summary CSV focusing on key metrics."""
        import pandas as pd
        
        summary_data = []
        
        for result in results:
            if result.get("benchmark_success", False):
                # Extract dataset name and storage type
                model_name = result["model_name"]
                if "dev" in model_name:
                    dataset = "dev"
                elif "shakespeare" in model_name:
                    dataset = "shakespeare"  
                elif "harry-potter" in model_name:
                    dataset = "harry-potter"
                elif "gutenberg" in model_name:
                    dataset = "gutenberg"
                else:
                    dataset = "unknown"
                
                summary_data.append({
                    "dataset": dataset,
                    "storage_type": result["storage_type"],
                    "vocab_size": result["vocab_size"],
                    
                    # Key supervisor metrics
                    "memory_usage_mb": result["total_memory_increase_mb"],
                    "load_time_sec": result["model_load_time_sec"], 
                    "prediction_speed_per_sec": result["predictions_per_second"],
                    
                    # Additional useful metrics
                    "avg_prediction_ms": result["avg_prediction_time_ms"],
                    "total_file_size_mb": sum([v for k, v in result["file_sizes"].items() if "mb" in k.lower()]),
                })
        
        # Create DataFrame and save
        df = pd.DataFrame(summary_data)
        df = df.sort_values(["dataset", "storage_type"])
        df.to_csv(output_file, index=False)
        logger.info(f"Summary table saved to {output_file}")
        
        # Print summary to console
        print("\nBENCHMARK SUMMARY:")
        print("=" * 80)
        print(df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Benchmark N-gram model inference performance")
    
    parser.add_argument("--models", nargs="+",
                       choices=["dev-memory", "dev-mmap", "shakespeare-memory", "shakespeare-mmap",
                               "harry-potter-memory", "harry-potter-mmap", "gutenberg-memory",
                               "gutenberg-mmap", "all"],
                       default=["all"],
                       help="Models to benchmark")
    
    parser.add_argument("--output", type=str, default="/mnt/ceph/storage/data-in-progress/data-teaching/projects/project-lm-ss25/inference_results.json",
                       help="Output file for results")
    
    args = parser.parse_args()
    
    # All trained models
    all_models = [
        "ngram-2-dev-whitespace-laplace-433-memory",
        "ngram-2-dev-whitespace-laplace-433-mmap", 
        "ngram-2-shakespeare-whitespace-laplace-60647-memory",
        "ngram-2-shakespeare-whitespace-laplace-60647-mmap",
        "ngram-2-harry-potter-whitespace-laplace-68846-memory", 
        "ngram-2-harry-potter-whitespace-laplace-68846-mmap",
        "ngram-2-gutenberg-whitespace-laplace-100002-memory",
        "ngram-2-gutenberg-whitespace-laplace-100002-mmap"
    ]
    
    if "all" in args.models:
        models_to_test = all_models
    else:
        # Map short names to full names
        name_mapping = {
            "dev-memory": "ngram-2-dev-whitespace-laplace-433-memory",
            "dev-mmap": "ngram-2-dev-whitespace-laplace-433-mmap",
            "shakespeare-memory": "ngram-2-shakespeare-whitespace-laplace-60647-memory", 
            "shakespeare-mmap": "ngram-2-shakespeare-whitespace-laplace-60647-mmap",
            "harry-potter-memory": "ngram-2-harry-potter-whitespace-laplace-68846-memory",
            "harry-potter-mmap": "ngram-2-harry-potter-whitespace-laplace-68846-mmap",
            "gutenberg-memory": "ngram-2-gutenberg-whitespace-laplace-100002-memory",
            "gutenberg-mmap": "ngram-2-gutenberg-whitespace-laplace-100002-mmap"
        }
        models_to_test = [name_mapping[m] for m in args.models if m in name_mapping]
    
    # Run benchmark
    benchmark = ModelInferenceBenchmark()
    logger.info(f"Starting inference benchmark for {len(models_to_test)} models")
    
    results = benchmark.run_benchmark(models_to_test)
    benchmark.save_results(results, args.output)
    
    logger.info("Benchmark completed!")


if __name__ == "__main__":
    main()