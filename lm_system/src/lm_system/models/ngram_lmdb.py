"""LMDB-based storage for N-gram counts with automatic collision management"""

import lmdb
import pickle
import struct
from pathlib import Path
from typing import Tuple, Dict
from collections import defaultdict
import lm_system.settings as cfg


logger = cfg.MODULE_LOG


class LMDBStorage:
    """LMDB-based storage for N-gram counts.
    
    This class for efficient storage and retrieval of n-gram counts
    using LMDB (Lightning Memory-Mapped Database) for automatic collision
    management and excellent read performance.
    """
    
    # Number of n-grams per batch
    BATCH_SIZE = 50000  
    
    # Default initial LMDB map size (virtual address space reservation).
   
    DEFAULT_MAP_SIZE_BYTES = 1024 * 1024 * 1024 * 1024

    def __init__(self, storage_path: Path, capacity: int | None = None, *, map_size_bytes: int | None = None):
        
        self.storage_path = Path(storage_path)
        # Optional: used only for stats/utilization reporting
        self.max_entries = capacity
        
        # Batch processing for better performance
        self._batch_counts = defaultdict(int)
        
        # Entry counter for stats (maintain separately since LMDB doesn't provide direct count)
        self._entry_count = 0
    
        self._total_lookups = 0
        
        # Create parent directory if needed
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initializing LMDB environment
        # LMDB requires a map_size. This is a virtual memory reservation; the DB grows on demand.
        # User requirement: always start with 1TB (unless explicitly overridden).
        # `capacity` is kept only for stats/utilization reporting, not for sizing.
        map_size = map_size_bytes or self.DEFAULT_MAP_SIZE_BYTES
        
        try:
            self.env = lmdb.open(
                str(self.storage_path),
                map_size=map_size,
                max_dbs=1,
                readonly=False,
                create=True,
                subdir=True
            )
            
            # Default database
            self.db = self.env.open_db()
            
            # Count existing entries if database already exists
            self._entry_count = self._count_entries()
            
            logger.info(f"Initialized LMDB storage at {storage_path}")
            logger.info(f"Current entries: {self._entry_count:,}")
            
        except Exception as e:
            logger.error(f"Failed to initialize LMDB storage at {storage_path}: {e}")
            raise
    
    def _ngram_to_key(self, ngram: Tuple[int, ...]) -> bytes:
        # For converting n-gram tuple to LMDB key using pickle (bytes)
        return pickle.dumps(ngram, protocol=pickle.HIGHEST_PROTOCOL)
    
    def _key_to_ngram(self, key: bytes) -> Tuple[int, ...]:
        # For converting LMDB key (bytes) back to n-gram tuple using pickle
        return pickle.loads(key)
    
    def _count_to_bytes(self, count: int) -> bytes:
        # For converting count integer to bytes for storage (4-byte little-endian integer)
        return struct.pack('<I', count)
    
    def _bytes_to_count(self, value: bytes) -> int:
        # For converting bytes back to count integer (4-byte little-endian integer)
        return struct.unpack('<I', value)[0]
    
    def _count_entries(self) -> int:
        # For counting entries in LMDB database
        count = 0
        try:
            with self.env.begin(db=self.db, buffers=True) as txn:
                # Use txn.stat() instead of cursor.stat()
                stat = txn.stat()
                count = stat.get('entries', 0)
        except Exception as e:
            logger.warning(f"Error counting entries: {e}, using cursor iteration")
            # Fallback: iterate and count
            try:
                with self.env.begin(db=self.db, buffers=True) as txn:
                    cursor = txn.cursor()
                    count = sum(1 for _ in cursor)
            except Exception:
                count = 0
        return count
    
    def _grow_map_size(self, factor: float = 1.5):
        #Dynamically grow LMDB map size.
        info = self.env.info()
        current_size = info.get('map_size', 0)
        new_size = int(current_size * factor)
        logger.warning(f"LMDB map full. Growing map size from {current_size / (1024**3):.2f} GB to {new_size / (1024**3):.2f} GB")
        self.env.set_mapsize(new_size)
    
    def store_ngram_count_batch(self, ngram_counts: Dict[Tuple[int, ...], int]):
        if not ngram_counts:
            return
        
        new_entries = 0
        storage_errors = 0

        while True:
            try:
                with self.env.begin(db=self.db, write=True, buffers=True) as txn:
                    for ngram, count in ngram_counts.items():
                        if count <= 0:
                            continue
                        
                        try:
                            key = self._ngram_to_key(ngram)
                            existing_value = txn.get(key, db=self.db)
                            if existing_value is None:
                                new_entries += 1
                                new_count = count
                            else:
                                existing_count = self._bytes_to_count(existing_value)
                                new_count = existing_count + count
                            
                            value = self._count_to_bytes(new_count)
                            txn.put(key, value, db=self.db)
                            
                        except Exception as e:
                            storage_errors += 1
                            if storage_errors <= 5:
                                logger.error(f"Error storing n-gram {ngram}: {e}")
                break
            
            except lmdb.MapFullError:
                self._grow_map_size()
                continue
            except Exception as e:
                storage_errors += 1
                if storage_errors <= 5:
                    logger.error(f"Error storing n-gram counts: {e}")
                raise
            
        if new_entries > 0:
            self._entry_count += new_entries
            if self._entry_count % 100000 == 0:
                actual_count = self._count_entries()
                if abs(actual_count - self._entry_count) > 1000:
                    logger.warning(f"Entry count mismatch: Tracked = {actual_count}, Actual = {self._entry_count}")
                    self._entry_count = actual_count
        
        if storage_errors > 5:
            logger.error(f"Total storage errors in batch: {storage_errors}")
    
    def store_ngram_count(self, ngram: Tuple[int, ...], count: int):
        #For storing the count for an n-gram with batching optimization.
        
        if count <= 0:
            return
        
        # Adding to batch buffer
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
    
    def get_ngram_count(self, ngram: Tuple[int, ...]) -> int:
        #For getting the count for an n-gram with batch checking.
        

        # First check if it's in the current batch
        batch_count = self._batch_counts.get(ngram, 0)
        
        # Then check LMDB storage
        try:
            key = self._ngram_to_key(ngram)
            self._total_lookups += 1
            
            with self.env.begin(db=self.db, buffers=True) as txn:
                value = txn.get(key, db=self.db)
                
                if value is None:
                    return batch_count
                
                storage_count = self._bytes_to_count(value)
                return storage_count + batch_count
                
        except Exception as e:
            logger.warning(f"Lookup error for n-gram {ngram}: {e}")
            return batch_count
    
    def get_stats(self) -> Dict:
        #Get comprehensive storage statistics with returns as a dictionary.
        
        # Including batch buffer in stats
        batch_entries = len(self._batch_counts)
        total_entries = self._entry_count + batch_entries
        
        # Geting database file size
        file_size = 0
        try:
            if self.storage_path.exists():
                # LMDB creates multiple files, sum them all
                for file_path in self.storage_path.rglob('*'):
                    if file_path.is_file():
                        file_size += file_path.stat().st_size
        except Exception as e:
            logger.warning(f"Error calculating file size: {e}")
        
        utilization = (
            total_entries / self.max_entries
            if isinstance(self.max_entries, int) and self.max_entries > 0
            else None
        )
        


        
        return {
            'current_entries': self._entry_count,
            'batch_entries': batch_entries,
            'total_entries': total_entries,
            'max_entries': self.max_entries,
            'utilization': utilization,
            'file_size_mb': file_size / (1024 * 1024),
            'total_lookups': self._total_lookups,

        }
    
    def flush(self):
        """Ensure all changes are written to disk."""
        try:
            # Flush any pending batch operations
            self.flush_batch()
            
            # LMDB handles flushing automatically, but we can sync
            if hasattr(self, 'env') and self.env is not None:
                try:
                    self.env.sync()
                    logger.debug("LMDB database synced to disk")
                except Exception:
                    # Environment may be closed, ignore
                    pass
        except Exception as e:
            # Ignore errors if environment is already closed
            pass
    
    def close(self):
        """Close the LMDB environment."""
        try:
            # Flush any pending operations
            if hasattr(self, 'env') and self.env is not None:
                self.flush_batch()
                self.env.sync()
                self.env.close()
                self.env = None
                logger.debug("LMDB environment closed")
        except Exception as e:
            # Ignore errors during cleanup
            pass
    
    def __enter__(self):
        """Context manager entry."""
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensure cleanup."""
        self.close()
    
    def __del__(self):
        """Ensure cleanup on object destruction."""
        try:
            self.close()
        except:
            pass  # Ignore errors during cleanup

