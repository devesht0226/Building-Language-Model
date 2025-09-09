"""Memory-mapped storage for N-gram counts"""

import mmap
import struct
import hashlib
from typing import Tuple
from pathlib import Path
from lm_system.settings import get_logger

logger = get_logger(__name__)


class MemoryMappedNgramStorage:
    """Memory-mapped storage for N-gram counts.
    
    This class provides efficient storage and retrieval of n-gram counts
    using memory mapping. It maps tuples of token IDs to counts.
    """
    
    # File format constants
    HEADER_SIZE = 64      # Bytes for header information
    ENTRY_SIZE = 16       # 8 bytes hash + 4 bytes count + 4 bytes reserved
    MAGIC_NUMBER = b'NGRAM001'  # File format identifier
    
    def __init__(self, storage_path: Path, max_entries: int = 1_000_000):
        """Initialize memory-mapped storage.
        
        Args:
            storage_path: Path to the memory-mapped file
            max_entries: Maximum number of n-grams this file can store
        """
        self.storage_path = Path(storage_path)
        self.max_entries = max_entries
        self.file_size = self.HEADER_SIZE + (max_entries * self.ENTRY_SIZE)
        
        # Create the file if it doesn't exist
        self._initialize_file()
        
        # Open and map the file
        self._open_file()
        
        logger.info(f"Initialized memory-mapped storage at {storage_path}")
        logger.info(f"Max entries: {max_entries:,}, File size: {self.file_size / 1024 / 1024:.1f}MB")
    
    def _initialize_file(self):
        """Create the memory-mapped file if it doesn't exist."""
        if not self.storage_path.exists():
            # Create parent directories
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Create and initialize the file
            with open(self.storage_path, 'wb') as f:
                # Write header
                header = bytearray(self.HEADER_SIZE)
                header[:8] = self.MAGIC_NUMBER
                struct.pack_into('<Q', header, 8, self.max_entries)    # Max entries
                struct.pack_into('<Q', header, 16, 0)                  # Current entries
                struct.pack_into('<Q', header, 24, self.ENTRY_SIZE)    # Entry size
                f.write(header)
                
                # Write empty entries (all zeros)
                empty_entry = b'\x00' * self.ENTRY_SIZE
                for _ in range(self.max_entries):
                    f.write(empty_entry)
            
            logger.info(f"Created new memory-mapped file: {self.storage_path}")
    
    def _open_file(self):
        """Open the file and create memory mapping."""
        self.file_handle = open(self.storage_path, 'r+b')
        self.memory_map = mmap.mmap(self.file_handle.fileno(), 0)
        
        # Verify file format
        magic = self.memory_map[:8]
        if magic != self.MAGIC_NUMBER:
            raise ValueError(f"Invalid file format. Expected {self.MAGIC_NUMBER}, got {magic}")
        
        # Read header information
        self.max_entries_stored = struct.unpack('<Q', self.memory_map[8:16])[0]
        self.current_entries = struct.unpack('<Q', self.memory_map[16:24])[0]
        
        logger.debug(f"Opened file with {self.current_entries:,} entries")
    
    def _ngram_to_hash(self, ngram: Tuple[int, ...]) -> int:
        """Convert n-gram tuple to a hash for storage."""
        if len(ngram) == 0:
            return 0
        
        # Convert tuple to bytes for hashing
        ngram_bytes = struct.pack(f'<{len(ngram)}I', *ngram)
        
        # Use SHA-256 hash, take first 8 bytes as 64-bit integer
        hash_bytes = hashlib.sha256(ngram_bytes).digest()[:8]
        hash_value = struct.unpack('<Q', hash_bytes)[0]
        
        # Ensure hash is never 0 (reserved for empty slots)
        return hash_value if hash_value != 0 else 1
    
    def _find_slot(self, ngram_hash: int) -> Tuple[int, bool]:
        """Find storage slot for n-gram using linear probing.
        
        Returns:
            (slot_offset, is_occupied): offset in file and whether slot is occupied
        """
        start_pos = ngram_hash % self.max_entries
        
        for i in range(self.max_entries):
            slot_pos = (start_pos + i) % self.max_entries
            slot_offset = self.HEADER_SIZE + (slot_pos * self.ENTRY_SIZE)
            
            # Add bounds checking to prevent reading beyond memory map
            if slot_offset + self.ENTRY_SIZE > len(self.memory_map):
                logger.warning(f"Slot offset {slot_offset} would exceed memory map bounds {len(self.memory_map)}")
                continue
            
            # Ensure we have at least 8 bytes for the hash
            if slot_offset + 8 > len(self.memory_map):
                logger.warning(f"Hash read at offset {slot_offset} would exceed memory map bounds")
                continue
            
            try:
                # Read the hash at this position
                hash_slice = self.memory_map[slot_offset:slot_offset + 8]
                
                # Verify we got exactly 8 bytes
                if len(hash_slice) != 8:
                    logger.warning(f"Got {len(hash_slice)} bytes instead of 8 at offset {slot_offset}")
                    continue
                    
                stored_hash = struct.unpack('<Q', hash_slice)[0]
                
                if stored_hash == 0:
                    # Empty slot found
                    return slot_offset, False
                elif stored_hash == ngram_hash:
                    # Found existing entry
                    return slot_offset, True
                    
            except struct.error as e:
                logger.error(f"Struct unpack error at offset {slot_offset}: {e}")
                continue
            except Exception as e:
                logger.error(f"Unexpected error reading slot at offset {slot_offset}: {e}")
                continue
        
        # Table is full
        raise RuntimeError("N-gram storage is full")
    
    def store_ngram_count(self, ngram: Tuple[int, ...], count: int):
        """Store the count for an n-gram.
        
        Args:
            ngram: Tuple of token IDs (e.g., (1, 5, 23))
            count: Count to store
        """
        if count <= 0:
            return
        
        ngram_hash = self._ngram_to_hash(ngram)
        
        try:
            slot_offset, is_occupied = self._find_slot(ngram_hash)
        except RuntimeError:
            logger.error(f"Storage full when storing {ngram}")
            return
        
        if not is_occupied:
            # New entry - increment entry count in header
            self.current_entries += 1
            struct.pack_into('<Q', self.memory_map, 16, self.current_entries)
        
        # Store hash and count
        struct.pack_into('<Q', self.memory_map, slot_offset, ngram_hash)      # 8 bytes
        struct.pack_into('<I', self.memory_map, slot_offset + 8, count)       # 4 bytes
        # Bytes 12-15 are reserved/padding
    
    def get_ngram_count(self, ngram: Tuple[int, ...]) -> int:
        """Get the count for an n-gram.
        
        Args:
            ngram: Tuple of token IDs
            
        Returns:
            Count for the n-gram (0 if not found)
        """
        ngram_hash = self._ngram_to_hash(ngram)
        
        try:
            slot_offset, is_occupied = self._find_slot(ngram_hash)
        except RuntimeError:
            return 0
        
        if is_occupied:
            # Read the count
            count = struct.unpack('<I', self.memory_map[slot_offset + 8:slot_offset + 12])[0]
            return count
        
        return 0
    
    def flush(self):
        """Ensure all changes are written to disk."""
        if hasattr(self, 'memory_map'):
            self.memory_map.flush()
    
    def close(self):
        """Close the memory mapping and file."""
        if hasattr(self, 'memory_map'):
            self.memory_map.close()
        if hasattr(self, 'file_handle'):
            self.file_handle.close()
    
    def get_stats(self):
        """Get storage statistics."""
        return {
            'current_entries': self.current_entries,
            'max_entries': self.max_entries,
            'utilization': self.current_entries / self.max_entries,
            'file_size_mb': self.file_size / (1024 * 1024)
        }
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()