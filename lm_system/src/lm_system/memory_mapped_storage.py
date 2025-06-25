"""Memory-Mapped N-gram Storage Implementation for Ultra-Efficient Storage"""

import mmap
import struct
import os
from typing import Dict, Tuple, Optional, Any
import hashlib
from pathlib import Path
import lm_system.settings as cfg
from lm_system.settings import get_logger

logger = get_logger(__name__)


class MemoryMappedNgramStorage:
    """Ultra-efficient memory-mapped storage for N-gram counts."""
    
    # Binary format constants
    HEADER_SIZE = 64  # Header with metadata
    ENTRY_SIZE = 16   # 8 bytes hash + 4 bytes count + 4 bytes padding
    MAGIC_NUMBER = b'NGRAM001'  # File format identifier
    
    def __init__(self, storage_path: Path, max_entries: int = 10_000_000, 
                 cache_size: int = 10000, read_only: bool = False):
        """Initialize memory-mapped N-gram storage.
        
        Args:
            storage_path: Path to memory-mapped file
            max_entries: Maximum number of N-grams to store
            cache_size: Size of in-memory cache for hot N-grams
            read_only: Whether to open in read-only mode
        """
        self.storage_path = storage_path
        self.max_entries = max_entries
        self.cache_size = cache_size
        self.read_only = read_only
        
        # Calculate file size needed
        self.file_size = self.HEADER_SIZE + (max_entries * self.ENTRY_SIZE)
        
        # Memory cache for frequently accessed N-grams
        self.memory_cache = {}
        self.access_count = {}  # Track access frequency for LRU
        self.cache_hits = 0
        self.cache_misses = 0
        
        # Initialize file and memory mapping
        self._initialize_file()
        self._create_memory_map()
        
        logger.info(f"Initialized memory-mapped storage: {storage_path}")
        logger.info(f"Max entries: {max_entries:,}, File size: {self.file_size / 1024 / 1024:.1f}MB")
    
    def _initialize_file(self):
        """Create or open the memory-mapped file."""
        if not self.storage_path.exists() and not self.read_only:
            # Create new file
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            
            with open(self.storage_path, 'wb') as f:
                # Write header
                header = bytearray(self.HEADER_SIZE)
                header[:8] = self.MAGIC_NUMBER
                struct.pack_into('<Q', header, 8, self.max_entries)  # Max entries
                struct.pack_into('<Q', header, 16, 0)  # Current entry count
                struct.pack_into('<Q', header, 24, self.ENTRY_SIZE)  # Entry size
                struct.pack_into('<Q', header, 32, 0)  # Reserved
                f.write(header)
                
                # Pre-allocate file space efficiently
                remaining_size = self.file_size - self.HEADER_SIZE
                chunk_size = 1024 * 1024  # 1MB chunks
                zero_chunk = b'\x00' * chunk_size
                
                while remaining_size > 0:
                    write_size = min(chunk_size, remaining_size)
                    if write_size == chunk_size:
                        f.write(zero_chunk)
                    else:
                        f.write(b'\x00' * write_size)
                    remaining_size -= write_size
            
            logger.info(f"Created new memory-mapped file: {self.storage_path}")
        elif not self.storage_path.exists() and self.read_only:
            raise FileNotFoundError(f"Storage file not found: {self.storage_path}")
    
    def _create_memory_map(self):
        """Create memory mapping of the file."""
        mode = 'r+b' if not self.read_only else 'rb'
        self.file_handle = open(self.storage_path, mode)
        
        if self.read_only:
            self.memory_map = mmap.mmap(self.file_handle.fileno(), 0, access=mmap.ACCESS_READ)
        else:
            self.memory_map = mmap.mmap(self.file_handle.fileno(), 0, access=mmap.ACCESS_WRITE)
        
        # Verify file format
        magic = self.memory_map[:8]
        if magic != self.MAGIC_NUMBER:
            raise ValueError(f"Invalid file format. Expected {self.MAGIC_NUMBER}, got {magic}")
        
        # Read header information
        self.max_entries_stored = struct.unpack('<Q', self.memory_map[8:16])[0]
        self.current_entry_count = struct.unpack('<Q', self.memory_map[16:24])[0]
        self.entry_size_stored = struct.unpack('<Q', self.memory_map[24:32])[0]
        
        # Validate header
        if self.entry_size_stored != self.ENTRY_SIZE:
            raise ValueError(f"Entry size mismatch. Expected {self.ENTRY_SIZE}, got {self.entry_size_stored}")
        
        logger.debug(f"Opened file with {self.current_entry_count:,} entries")
    
    def _ngram_to_hash(self, ngram: Tuple[int, ...]) -> int:
        """Convert N-gram tuple to 64-bit hash for indexing."""
        # Create a stable hash from the N-gram
        if len(ngram) == 0:
            return 0
        
        # Pack as unsigned ints - handle variable length
        try:
            ngram_bytes = struct.pack(f'<{len(ngram)}I', *ngram)
        except struct.error:
            # Fallback for very large token IDs
            ngram_bytes = str(ngram).encode('utf-8')
        
        # Use SHA-256 for good distribution, take first 8 bytes
        hash_bytes = hashlib.sha256(ngram_bytes).digest()[:8]
        hash_value = struct.unpack('<Q', hash_bytes)[0]
        
        # Ensure hash is never 0 (reserved for empty slots)
        return hash_value if hash_value != 0 else 1
    
    def _find_slot(self, ngram_hash: int) -> Tuple[int, bool]:
        """Find storage slot for N-gram hash using linear probing.
        
        Returns:
            Tuple of (slot_offset, is_occupied)
        """
        # Use hash as starting position (modulo max entries)
        start_pos = ngram_hash % self.max_entries
        
        for i in range(self.max_entries):
            slot_pos = (start_pos + i) % self.max_entries
            slot_offset = self.HEADER_SIZE + (slot_pos * self.ENTRY_SIZE)
            
            # Read the hash at this position
            stored_hash = struct.unpack('<Q', self.memory_map[slot_offset:slot_offset + 8])[0]
            
            if stored_hash == 0:
                # Empty slot found
                return slot_offset, False
            elif stored_hash == ngram_hash:
                # Found existing entry
                return slot_offset, True
        
        # Table is full
        raise RuntimeError("N-gram storage table is full")
    
    def store_ngram_count(self, ngram: Tuple[int, ...], count: int):
        """Store N-gram count in memory-mapped file."""
        if self.read_only:
            raise RuntimeError("Cannot write to read-only storage")
        
        if count <= 0:
            return  # Don't store zero counts
        
        ngram_hash = self._ngram_to_hash(ngram)
        
        try:
            slot_offset, is_occupied = self._find_slot(ngram_hash)
        except RuntimeError as e:
            logger.error(f"Storage full when storing {ngram}: {e}")
            return
        
        if not is_occupied:
            # New entry - update count in header
            self.current_entry_count += 1
            struct.pack_into('<Q', self.memory_map, 16, self.current_entry_count)
        
        # Store hash and count
        struct.pack_into('<Q', self.memory_map, slot_offset, ngram_hash)
        struct.pack_into('<I', self.memory_map, slot_offset + 8, count)
        # Bytes 12-15 are padding (unused)
        
        # Update cache
        self._add_to_cache(ngram, count)
    
    def get_ngram_count(self, ngram: Tuple[int, ...]) -> int:
        """Retrieve N-gram count with caching."""
        # Check memory cache first
        if ngram in self.memory_cache:
            self.cache_hits += 1
            self.access_count[ngram] = self.access_count.get(ngram, 0) + 1
            return self.memory_cache[ngram]
        
        self.cache_misses += 1
        
        # Look up in memory-mapped file
        ngram_hash = self._ngram_to_hash(ngram)
        
        try:
            slot_offset, is_occupied = self._find_slot(ngram_hash)
        except RuntimeError:
            return 0
        
        if is_occupied:
            count = struct.unpack('<I', self.memory_map[slot_offset + 8:slot_offset + 12])[0]
            
            # Add to cache
            self._add_to_cache(ngram, count)
            
            return count
        
        return 0  # N-gram not found
    
    def _add_to_cache(self, ngram: Tuple[int, ...], count: int):
        """Add N-gram to memory cache with LRU eviction."""
        if len(self.memory_cache) >= self.cache_size:
            # Evict least recently used N-gram
            if self.access_count:
                lru_ngram = min(self.access_count.items(), key=lambda x: x[1])[0]
                del self.memory_cache[lru_ngram]
                del self.access_count[lru_ngram]
            else:
                # Fallback: remove arbitrary item
                arbitrary_ngram = next(iter(self.memory_cache))
                del self.memory_cache[arbitrary_ngram]
        
        self.memory_cache[ngram] = count
        self.access_count[ngram] = 1
    
    def batch_store_counts(self, ngram_counts: Dict[Tuple[int, ...], int]):
        """Store multiple N-gram counts efficiently."""
        if self.read_only:
            raise RuntimeError("Cannot write to read-only storage")
        
        for ngram, count in ngram_counts.items():
            self.store_ngram_count(ngram, count)
        
        # Flush changes to disk
        self.flush()
        
        logger.info(f"Batch stored {len(ngram_counts)} N-gram counts")
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get comprehensive storage statistics."""
        total_accesses = self.cache_hits + self.cache_misses
        cache_hit_rate = self.cache_hits / max(1, total_accesses)
        
        return {
            'total_entries': self.current_entry_count,
            'max_entries': self.max_entries,
            'file_size_mb': self.file_size / (1024 * 1024),
            'utilization': self.current_entry_count / self.max_entries,
            'cache_size': len(self.memory_cache),
            'cache_hit_rate': cache_hit_rate,
            'cache_hits': self.cache_hits,
            'cache_misses': self.cache_misses,
            'storage_efficiency': self.current_entry_count * self.ENTRY_SIZE / self.file_size
        }
    
    def optimize_cache(self):
        """Optimize cache by keeping only most frequently accessed N-grams."""
        if len(self.memory_cache) < self.cache_size:
            return
        
        # Sort by access count and keep top entries
        sorted_items = sorted(self.access_count.items(), key=lambda x: x[1], reverse=True)
        top_ngrams = [ngram for ngram, _ in sorted_items[:self.cache_size // 2]]
        
        # Rebuild cache with top entries
        new_cache = {}
        new_access_count = {}
        
        for ngram in top_ngrams:
            if ngram in self.memory_cache:
                new_cache[ngram] = self.memory_cache[ngram]
                new_access_count[ngram] = self.access_count[ngram]
        
        self.memory_cache = new_cache
        self.access_count = new_access_count
        
        logger.info(f"Optimized cache: kept {len(new_cache)} most accessed N-grams")
    
    def flush(self):
        """Ensure all changes are written to disk."""
        if not self.read_only and hasattr(self, 'memory_map'):
            self.memory_map.flush()
    
    def close(self):
        """Close memory mapping and file."""
        try:
            if hasattr(self, 'memory_map'):
                self.memory_map.close()
            if hasattr(self, 'file_handle'):
                self.file_handle.close()
        except Exception as e:
            logger.warning(f"Error closing memory-mapped storage: {e}")
    
    def __del__(self):
        """Ensure cleanup when object is destroyed."""
        self.close()
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()


# Utility functions for storage management
def estimate_storage_requirements(vocab_size: int, n: int, corpus_size_tokens: int) -> Dict[str, Any]:
    """Estimate storage requirements for different N-gram orders."""
    estimates = {}
    
    for order in range(1, n + 1):
        # Rough estimate: higher order N-grams are much sparser
        if order == 1:
            unique_ngrams = vocab_size
        elif order == 2:
            unique_ngrams = min(vocab_size ** 2, corpus_size_tokens // 10)
        else:
            # Very rough heuristic for higher orders
            unique_ngrams = min(vocab_size ** order, corpus_size_tokens // (10 ** (order - 1)))
        
        # Storage requirements
        memory_bytes = unique_ngrams * 400  # Python dict overhead
        sqlite_bytes = unique_ngrams * 50   # SQLite overhead
        mmap_bytes = unique_ngrams * 16     # Pure binary storage
        
        estimates[f'{order}-gram'] = {
            'unique_ngrams': unique_ngrams,
            'memory_mb': memory_bytes / (1024 * 1024),
            'sqlite_mb': sqlite_bytes / (1024 * 1024),
            'mmap_mb': mmap_bytes / (1024 * 1024)
        }
    
    return estimates


def recommend_storage_type(vocab_size: int, n: int, corpus_size_tokens: int) -> str:
    """Recommend optimal storage type based on model characteristics."""
    estimates = estimate_storage_requirements(vocab_size, n, corpus_size_tokens)
    
    total_memory_mb = sum(est['memory_mb'] for est in estimates.values())
    total_mmap_mb = sum(est['mmap_mb'] for est in estimates.values())
    
    if total_memory_mb < 100:  # Less than 100MB
        return "memory"
    elif total_memory_mb < 1000:  # Less than 1GB
        return "sqlite"
    else:
        return "mmap"
