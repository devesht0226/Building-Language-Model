"""Optimized Memory-mapped storage for N-gram counts with improved hash table performance"""

import mmap
import struct
import hashlib
import time
from typing import Tuple, List, Dict
from pathlib import Path
from collections import defaultdict
from lm_system.settings import get_logger

logger = get_logger(__name__)


class MemoryMappedNgramStorage:
    """Optimized memory-mapped storage for N-gram counts.
    
    This class provides efficient storage and retrieval of n-gram counts
    using memory mapping with improved hash table performance for large datasets.
    
    Improvements over original implementation:
    - Dynamic capacity calculation based on dataset size
    - Quadratic probing for better collision resolution
    - Batch processing for improved performance
    - Pre-allocation to avoid file growth overhead
    - Enhanced hash distribution
    - Optimized progress reporting
    """
    
    # File format constants
    HEADER_SIZE = 64      # Bytes for header information
    ENTRY_SIZE = 16       # 8 bytes hash + 4 bytes count + 4 bytes reserved
    MAGIC_NUMBER = b'NGRAM002'  # Updated format identifier
    BATCH_SIZE = 50000    # Process n-grams in batches for better performance
    
    def __init__(self, storage_path: Path, max_entries: int = 1_000_000, dataset_size_hint: int = 0):
        """Initialize optimized memory-mapped storage.
        
        Args:
            storage_path: Path to the memory-mapped file
            max_entries: Maximum number of n-grams this file can store
            dataset_size_hint: Estimated number of tokens to optimize capacity
        """
        self.storage_path = Path(storage_path)
        
        # Dynamic capacity calculation based on dataset size
        if dataset_size_hint > 0:
            # For large datasets, use more conservative load factor
            if dataset_size_hint > 100_000_000:  # >100M tokens
                self.max_entries = max(max_entries, dataset_size_hint // 1)  # Very large buffer
                logger.info(f"Large dataset detected ({dataset_size_hint:,} tokens), using aggressive capacity")
            elif dataset_size_hint > 10_000_000:   # >10M tokens  
                self.max_entries = max(max_entries, dataset_size_hint // 2)  # 50% load factor
                logger.info(f"Medium dataset detected ({dataset_size_hint:,} tokens), using moderate capacity")
            else:
                self.max_entries = max(max_entries, dataset_size_hint)       # 100% load factor for small datasets
                logger.info(f"Small dataset detected ({dataset_size_hint:,} tokens), using standard capacity")
        else:
            self.max_entries = max_entries
            logger.info(f"No dataset size hint provided, using default capacity: {max_entries:,}")
            
        self.file_size = self.HEADER_SIZE + (self.max_entries * self.ENTRY_SIZE)
        
        # Batch processing for better performance
        self._batch_buffer = []
        self._batch_counts = defaultdict(int)
        
        # Performance tracking
        self._collision_count = 0
        self._total_lookups = 0
        
        # Create the file if it doesn't exist
        self._initialize_file()
        
        # Open and map the file
        self._open_file()
        
        logger.info(f"Initialized optimized storage at {storage_path}")
        logger.info(f"Max entries: {self.max_entries:,}, File size: {self.file_size / 1024 / 1024:.1f}MB")
        if dataset_size_hint > 0:
            expected_load = (dataset_size_hint / self.max_entries * 100)
            logger.info(f"Expected load factor: {expected_load:.1f}%")
            if expected_load > 80:
                logger.warning(f"High load factor expected - performance may degrade")
    
    def _initialize_file(self):
        """Create and pre-allocate the memory-mapped file if it doesn't exist."""
        if not self.storage_path.exists():
            # Create parent directories
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            
            logger.info(f"Pre-allocating {self.file_size / 1024 / 1024:.1f}MB file...")
            
            pre_alloc_start = time.time()
            
            # Create and initialize the file with pre-allocation
            with open(self.storage_path, 'wb') as f:
                # Write header
                header = bytearray(self.HEADER_SIZE)
                header[:8] = self.MAGIC_NUMBER
                struct.pack_into('<Q', header, 8, self.max_entries)    # Max entries
                struct.pack_into('<Q', header, 16, 0)                  # Current entries
                struct.pack_into('<Q', header, 24, self.ENTRY_SIZE)    # Entry size
                struct.pack_into('<Q', header, 32, 0)                  # Reserved for future use
                struct.pack_into('<Q', header, 40, 0)                  # Total collisions
                struct.pack_into('<Q', header, 48, 0)                  # Total lookups
                f.write(header)
                
                # Pre-allocate entire file using efficient method
                # Write in larger chunks to reduce system calls
                chunk_size = 1024 * 1024  # 1MB chunks
                empty_chunk = b'\x00' * chunk_size
                remaining_bytes = self.max_entries * self.ENTRY_SIZE
                
                chunks_written = 0
                while remaining_bytes > 0:
                    write_size = min(chunk_size, remaining_bytes)
                    if write_size == chunk_size:
                        f.write(empty_chunk)
                    else:
                        f.write(b'\x00' * write_size)
                    remaining_bytes -= write_size
                    chunks_written += 1
                    
                    # Progress for very large files
                    if chunks_written % 100 == 0:
                        progress = (chunks_written * chunk_size) / (self.max_entries * self.ENTRY_SIZE) * 100
                        logger.debug(f"File allocation progress: {progress:.1f}%")
            
            pre_alloc_time = __import__('time').time() - pre_alloc_start
            logger.info(f"File pre-allocation completed in {pre_alloc_time:.2f}s: {self.storage_path}")
    
    def _open_file(self):
        """Open the file and create memory mapping."""
        try:
            self.file_handle = open(self.storage_path, 'r+b')
            self.memory_map = mmap.mmap(self.file_handle.fileno(), 0)
            
            # Verify file format
            magic = self.memory_map[:8]
            if magic not in [self.MAGIC_NUMBER, b'NGRAM001']:  # Support old format
                raise ValueError(f"Invalid file format. Expected {self.MAGIC_NUMBER}, got {magic}")
            
            # Read header information
            self.max_entries_stored = struct.unpack('<Q', self.memory_map[8:16])[0]
            self.current_entries = struct.unpack('<Q', self.memory_map[16:24])[0]
            
            # Read performance stats if available (new format)
            if magic == self.MAGIC_NUMBER and len(self.memory_map) >= 56:
                self._collision_count = struct.unpack('<Q', self.memory_map[40:48])[0]
                self._total_lookups = struct.unpack('<Q', self.memory_map[48:56])[0]
            
            # Verify capacity matches
            if self.max_entries != self.max_entries_stored:
                logger.warning(f"Capacity mismatch: requested {self.max_entries:,}, file has {self.max_entries_stored:,}")
                self.max_entries = self.max_entries_stored
            
            logger.debug(f"Opened file with {self.current_entries:,} entries")
            if self._total_lookups > 0:
                collision_rate = (self._collision_count / self._total_lookups) * 100
                logger.debug(f"Historical collision rate: {collision_rate:.2f}%")
                
        except Exception as e:
            logger.error(f"Failed to open memory-mapped file: {e}")
            raise
    
    def _ngram_to_hash(self, ngram: Tuple[int, ...]) -> int:
        """Convert n-gram tuple to a hash for storage with improved distribution."""
        if len(ngram) == 0:
            return 0
        
        # Combine n-gram length with content for better collision avoidance
        try:
            ngram_bytes = struct.pack(f'<I{len(ngram)}I', len(ngram), *ngram)
        except struct.error as e:
            logger.error(f"Failed to pack n-gram {ngram}: {e}")
            return 1
        
        # Use SHA-256 hash, take first 8 bytes as 64-bit integer
        hash_bytes = hashlib.sha256(ngram_bytes).digest()[:8]
        hash_value = struct.unpack('<Q', hash_bytes)[0]
        
        # Ensure hash is never 0 (reserved for empty slots)
        return hash_value if hash_value != 0 else 1
    
    def _find_slot_quadratic(self, ngram_hash: int) -> Tuple[int, bool]:
        """Find storage slot using quadratic probing for better collision resolution.
        
        Returns:
            (slot_offset, is_occupied): offset in file and whether slot is occupied
        """
        self._total_lookups += 1
        start_pos = ngram_hash % self.max_entries
        collisions = 0
        
        # Quadratic probing with better collision distribution
        for i in range(self.max_entries):
            # Quadratic probing formula: h(k, i) = (h(k) + i²) mod m
            slot_pos = (start_pos + i * i) % self.max_entries
            slot_offset = self.HEADER_SIZE + (slot_pos * self.ENTRY_SIZE)
            
            # Bounds checking
            if slot_offset + self.ENTRY_SIZE > len(self.memory_map):
                logger.warning(f"Slot offset {slot_offset} would exceed memory map bounds {len(self.memory_map)}")
                continue
            
            if slot_offset + 8 > len(self.memory_map):
                logger.warning(f"Hash read at offset {slot_offset} would exceed memory map bounds")
                continue
            
            try:
                # Read the hash at this position
                hash_slice = self.memory_map[slot_offset:slot_offset + 8]
                
                if len(hash_slice) != 8:
                    logger.warning(f"Got {len(hash_slice)} bytes instead of 8 at offset {slot_offset}")
                    continue
                    
                stored_hash = struct.unpack('<Q', hash_slice)[0]
                
                if stored_hash == 0:
                    # Empty slot found
                    if collisions > 0:
                        self._collision_count += collisions
                    return slot_offset, False
                elif stored_hash == ngram_hash:
                    # Found existing entry
                    if collisions > 0:
                        self._collision_count += collisions
                    return slot_offset, True
                else:
                    # Collision occurred
                    collisions += 1
                    
            except struct.error as e:
                logger.error(f"Struct unpack error at offset {slot_offset}: {e}")
                continue
            except Exception as e:
                logger.error(f"Unexpected error reading slot at offset {slot_offset}: {e}")
                continue
        
        # Table is full
        logger.error(f"Hash table full after {collisions} collisions for hash {ngram_hash}")
        raise RuntimeError("N-gram storage is full - consider increasing capacity")
    
    def store_ngram_count_batch(self, ngram_counts: Dict[Tuple[int, ...], int]):
        """Store multiple n-gram counts in a batch for better performance.
        
        Args:
            ngram_counts: Dictionary mapping n-grams to their counts
        """
        if not ngram_counts:
            return
            
        # Sort by hash value for better cache locality
        sorted_items = []
        hash_errors = 0
        
        for ngram, count in ngram_counts.items():
            if count > 0:
                try:
                    ngram_hash = self._ngram_to_hash(ngram)
                    sorted_items.append((ngram_hash, ngram, count))
                except Exception as e:
                    hash_errors += 1
                    if hash_errors <= 5:  # Log first few errors only
                        logger.warning(f"Hash error for n-gram {ngram}: {e}")
        
        if hash_errors > 5:
            logger.warning(f"Total hash errors in batch: {hash_errors}")
        
        # Sort by hash for better memory access pattern
        sorted_items.sort(key=lambda x: x[0])
        
        new_entries = 0
        storage_errors = 0
        
        for ngram_hash, ngram, count in sorted_items:
            try:
                slot_offset, is_occupied = self._find_slot_quadratic(ngram_hash)
                
                if not is_occupied:
                    new_entries += 1
                
                # Store hash and count
                struct.pack_into('<Q', self.memory_map, slot_offset, ngram_hash)      # 8 bytes
                struct.pack_into('<I', self.memory_map, slot_offset + 8, count)       # 4 bytes
                # Bytes 12-15 are reserved/padding
                
            except RuntimeError as e:
                storage_errors += 1
                if storage_errors <= 5:  # Log first few errors only
                    logger.error(f"Storage full when storing batch: {e}")
                break
            except Exception as e:
                storage_errors += 1
                if storage_errors <= 5:
                    logger.error(f"Unexpected error storing n-gram {ngram}: {e}")
        
        if storage_errors > 5:
            logger.error(f"Total storage errors in batch: {storage_errors}")
        
        # Update entry count in header
        if new_entries > 0:
            self.current_entries += new_entries
            struct.pack_into('<Q', self.memory_map, 16, self.current_entries)
    
    def store_ngram_count(self, ngram: Tuple[int, ...], count: int):
        """Store the count for an n-gram with batching optimization.
        
        Args:
            ngram: Tuple of token IDs (e.g., (1, 5, 23))
            count: Count to store
        """
        if count <= 0:
            return
        
        # Add to batch buffer
        self._batch_counts[ngram] += count
        
        # Process batch when it reaches threshold
        if len(self._batch_counts) >= self.BATCH_SIZE:
            self.flush_batch()
    
    def flush_batch(self):
        """Flush the current batch of n-gram counts to storage."""
        if self._batch_counts:
            batch_size = len(self._batch_counts)
            logger.debug(f"Flushing batch of {batch_size:,} n-grams")
            
            self.store_ngram_count_batch(dict(self._batch_counts))
            self._batch_counts.clear()
            
            # Update performance stats in header
            if hasattr(self, 'memory_map') and len(self.memory_map) >= 56:
                struct.pack_into('<Q', self.memory_map, 40, self._collision_count)
                struct.pack_into('<Q', self.memory_map, 48, self._total_lookups)
    
    def get_ngram_count(self, ngram: Tuple[int, ...]) -> int:
        """Get the count for an n-gram with batch checking.
        
        Args:
            ngram: Tuple of token IDs
            
        Returns:
            Count for the n-gram (0 if not found)
        """
        # First check if it's in the current batch
        batch_count = self._batch_counts.get(ngram, 0)
        
        # Then check storage
        try:
            ngram_hash = self._ngram_to_hash(ngram)
        except Exception as e:
            logger.warning(f"Hash error for n-gram {ngram}: {e}")
            return batch_count
        
        try:
            slot_offset, is_occupied = self._find_slot_quadratic(ngram_hash)
        except RuntimeError:
            return batch_count
        except Exception as e:
            logger.warning(f"Lookup error for n-gram {ngram}: {e}")
            return batch_count
        
        storage_count = 0
        if is_occupied:
            try:
                # Read the count
                count_slice = self.memory_map[slot_offset + 8:slot_offset + 12]
                if len(count_slice) == 4:
                    storage_count = struct.unpack('<I', count_slice)[0]
                else:
                    logger.warning(f"Invalid count slice length: {len(count_slice)}")
            except struct.error as e:
                logger.warning(f"Count read error for n-gram {ngram}: {e}")
            except Exception as e:
                logger.warning(f"Unexpected count read error for n-gram {ngram}: {e}")
        
        return storage_count + batch_count
    
    def flush(self):
        """Ensure all changes are written to disk."""
        try:
            # Flush any pending batch operations
            self.flush_batch()
            
            if hasattr(self, 'memory_map'):
                self.memory_map.flush()
                logger.debug("Memory map flushed to disk")
        except Exception as e:
            logger.error(f"Error during flush: {e}")
    
    def close(self):
        """Close the memory mapping and file."""
        try:
            # Flush any pending operations
            self.flush()
            
            if hasattr(self, 'memory_map'):
                self.memory_map.close()
                logger.debug("Memory map closed")
            if hasattr(self, 'file_handle'):
                self.file_handle.close()
                logger.debug("File handle closed")
        except Exception as e:
            logger.error(f"Error during close: {e}")
    
    def get_stats(self):
        """Get comprehensive storage statistics."""
        # Include batch buffer in stats
        total_entries = self.current_entries + len(self._batch_counts)
        
        collision_rate = 0.0
        if self._total_lookups > 0:
            collision_rate = (self._collision_count / self._total_lookups) * 100
        
        return {
            'current_entries': self.current_entries,
            'batch_entries': len(self._batch_counts),
            'total_entries': total_entries,
            'max_entries': self.max_entries,
            'utilization': total_entries / self.max_entries if self.max_entries > 0 else 0,
            'file_size_mb': self.file_size / (1024 * 1024),
            'collision_count': self._collision_count,
            'total_lookups': self._total_lookups,
            'collision_rate_percent': collision_rate
        }
    
    def optimize_performance(self):
        """Analyze and log performance recommendations."""
        stats = self.get_stats()
        
        logger.info("=== Storage Performance Analysis ===")
        logger.info(f"Utilization: {stats['utilization']*100:.1f}%")
        logger.info(f"Collision rate: {stats['collision_rate_percent']:.2f}%")
        logger.info(f"Total lookups: {stats['total_lookups']:,}")
        
        # Performance recommendations
        if stats['utilization'] > 0.8:
            logger.warning("High utilization (>80%) - consider increasing capacity")
        if stats['collision_rate_percent'] > 30:
            logger.warning("High collision rate (>30%) - performance may be degraded")
        if stats['utilization'] > 0.9 and stats['collision_rate_percent'] > 50:
            logger.error("Critical performance degradation - increase capacity immediately")
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
    
    def __del__(self):
        """Ensure cleanup on object destruction."""
        try:
            self.close()
        except:
            pass  # Ignore errors during cleanup
