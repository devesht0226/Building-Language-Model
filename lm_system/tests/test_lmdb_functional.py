
from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("lmdb")

import torch
import lm_system.settings as cfg
from lm_system.models.ngram import NgramModel
from lm_system.models.ngram_lmdb import LMDBStorage
from lm_system.processing.tokenizer import Tokenizer


@pytest.fixture()
def lmdb_path(tmp_path: Path) -> Path:
    # LMDB uses a directory when subdir=True, so give it a directory-like path.
    return tmp_path / "ngrams.lmdb"


def test_key_serialization_roundtrip(lmdb_path: Path): #Here we are testing key to ngram and vice vers conversion
    s = LMDBStorage(lmdb_path)
    try:
        ngram = (123, 456, 789)
        key = s._ngram_to_key(ngram)
        assert isinstance(key, (bytes, bytearray))
        assert s._key_to_ngram(key) == ngram
    finally:
        s.close()


def test_count_bytes_roundtrip_and_uint32_limit(lmdb_path: Path): #here, we are testing the conversion of count to bytes and vice versa and the uint32 limit
    s = LMDBStorage(lmdb_path)
    try:
        for count in (0, 1, 7, 2**16, 2**32 - 1):
            b = s._count_to_bytes(count)
            assert isinstance(b, (bytes, bytearray))
            assert s._bytes_to_count(b) == count

        # Implementation stores counts as unsigned 32-bit little-endian.
        with pytest.raises(Exception):
            _ = s._count_to_bytes(2**32)
    finally:
        s.close()


def test_grow_map_size_increases_from_1tb_to_1_5tb(lmdb_path: Path): # verify whether _grow_map_size() actually works
   
    s = LMDBStorage(lmdb_path)
    try:
        old_size = s.env.info().get("map_size", 0)
        assert old_size == LMDBStorage.DEFAULT_MAP_SIZE_BYTES

        s._grow_map_size()  # default factor = 1.5

        new_size = s.env.info().get("map_size", 0)
        assert new_size == int(old_size * 1.5)
        assert new_size > old_size
    finally:
        s.close()


def test_store_and_get_in_batch_then_after_flush(lmdb_path: Path): #here, we are testing the batching of n-gram counts and the flushing of the batch
    s = LMDBStorage(lmdb_path)
    try:
        ngram = (1, 2, 3)

        # Before flush: value should be visible via batch buffer.
        s.store_ngram_count(ngram, 5)
        assert s.get_ngram_count(ngram) == 5 #because the dictionary is empty, the count should be 0 + 5 = 5

        # Multiple increments accumulate.
        s.store_ngram_count(ngram, 2)
        assert s.get_ngram_count(ngram) == 7 #because the dictionary is not empty, the count should be 5 + 2 = 7

        # After flush: value should persist in LMDB.
        s.flush_batch()
        assert s.get_ngram_count(ngram) == 7 #because the dictionary is not empty, the count should be 5 + 2 = 7    

        stats = s.get_stats()
        assert stats["current_entries"] == 1 #because the dictionary is not empty, the current entries should be 1
        assert stats["batch_entries"] == 0 #because the dictionary is empty, the batch entries should be 0
        assert stats["total_entries"] == 1
    finally:
        s.close()


def test_store_ignores_non_positive_counts(lmdb_path: Path): #here, we are testing that the storage ignores non-positive counts
    s = LMDBStorage(lmdb_path)
    try:
        ngram = (9, 9)
        s.store_ngram_count(ngram, 0)
        s.store_ngram_count(ngram, -5) 
        assert s.get_ngram_count(ngram) == 0 #this comes from condition count <= 0 is still true, so the count should be 0
        s.flush_batch()
        assert s.get_ngram_count(ngram) == 0 #this comes from condition count <= 0 is still true, so the count should be 0

        stats = s.get_stats()
        assert stats["total_entries"] == 0 #because the dictionary is empty, the total entries should be 0
    finally:
        s.close()


def test_batch_store_adds_to_existing_and_skips_non_positive(lmdb_path: Path): #here, we are testing that the batching of n-gram counts adds to existing and skips non-positive counts
    s = LMDBStorage(lmdb_path)
    try:
        s.store_ngram_count_batch({(1, 2): 10, (2, 3): 0, (3, 4): -7})
        assert s.get_ngram_count((1, 2)) == 10
        assert s.get_ngram_count((2, 3)) == 0
        assert s.get_ngram_count((3, 4)) == 0

        # Overlapping keys should be merged (added), not overwritten.
        s.store_ngram_count_batch({(1, 2): 5, (4, 5): 1})
        assert s.get_ngram_count((1, 2)) == 15 # since (1,2) with value 10 is already in the dictionary, the count should be 10 + 5 = 15
        assert s.get_ngram_count((4, 5)) == 1 # since (4,5) with value 1 is not in the dictionary, the count should be 0 + 1 = 1

        stats = s.get_stats()
        assert stats["current_entries"] == 2
        assert stats["batch_entries"] == 0
        assert stats["total_entries"] == 2
    finally:
        s.close()


def test_get_returns_batch_plus_db(lmdb_path: Path): #here, we are testing that the get returns the batch plus the database
    s = LMDBStorage(lmdb_path)
    try:
        ngram = (7, 8, 9)
        s.store_ngram_count_batch({ngram: 10})
        assert s.get_ngram_count(ngram) == 10

        # Add pending increments in batch buffer; get should include both.
        s.store_ngram_count(ngram, 3)
        assert s.get_ngram_count(ngram) == 13

        s.flush_batch()
        assert s.get_ngram_count(ngram) == 13
    finally:
        s.close()


def test_stats_includes_utilization_file_size_and_total_lookups(lmdb_path: Path): #here, we are testing that the stats includes the utilization, file size and total lookups
    s = LMDBStorage(lmdb_path)
    try:
        # `max_entries` is optional; seting it to test utilization math explicitly.
        s.max_entries = 10
        s.store_ngram_count_batch({(1, 1): 1, (2, 2): 2})
        s.store_ngram_count((3, 3), 3)  # pending batch entry

        # Trigger a few reads to bump lookup counter.
        assert s.get_ngram_count((1, 1)) == 1
        assert s.get_ngram_count((3, 3)) == 3

        stats = s.get_stats()
        assert stats["current_entries"] == 2
        assert stats["batch_entries"] == 1
        assert stats["total_entries"] == 3
        assert stats["max_entries"] == 10
        assert stats["utilization"] == pytest.approx(3 / 10)
        assert isinstance(stats["file_size_mb"], float)
        assert stats["file_size_mb"] >= 0.0
        assert stats["total_lookups"] >= 2
    finally:
        s.close()


def test_persists_across_reopen(lmdb_path: Path): #here, we are testing that the storage persists across reopen, to verify disk persistence
   
    s1 = LMDBStorage(lmdb_path)
    try:
        s1.store_ngram_count_batch({(1, 2, 3): 4, (2, 3, 4): 5})
        s1.store_ngram_count((2, 3, 4), 1)  # pending
        s1.flush()  # includes flush_batch + sync
    finally:
        s1.close()

    # Reopen and verify counts are still there.
    s2 = LMDBStorage(lmdb_path)
    try:
        assert s2.get_ngram_count((1, 2, 3)) == 4
        assert s2.get_ngram_count((2, 3, 4)) == 6
        stats = s2.get_stats()
        assert stats["current_entries"] == 2
        assert stats["batch_entries"] == 0
        assert stats["total_entries"] == 2
    finally:
        s2.close()


def test_count_entries_matches_current_entries(lmdb_path: Path): #here, we are testing that the count entries matches the current entries
    s = LMDBStorage(lmdb_path)
    try:
        s.store_ngram_count_batch({(1,): 1, (2,): 2, (3,): 3})
        stats = s.get_stats()
        assert stats["current_entries"] == 3
        assert s._count_entries() == 3
    finally:
        s.close()


def test_context_manager_closes_environment(lmdb_path: Path): #here, we are testing that the context manager closes the environment
    with LMDBStorage(lmdb_path) as s:
        s.store_ngram_count((1,), 1)
        s.flush()

    # After exiting context manager, `close()` should have run.
    assert s.env is None


def test_flush_and_close_are_safe_to_call_multiple_times(lmdb_path: Path): #here, we are testing that the flush and close are safe to call multiple times
    s = LMDBStorage(lmdb_path)
    s.store_ngram_count((1, 2), 1)

    # These should not raise (even if called repeatedly / out of order).
    s.flush()
    s.flush()
    s.close()
    s.close()
    s.flush()


def test_count_entries_fallback_uses_cursor_iteration(): #here, we are testing that the count entries fallback uses cursor iteration
    # This isolates the fallback logic in _count_entries() without needing LMDB to fail.
    s = LMDBStorage.__new__(LMDBStorage)
    s.db = object()

    class _Txn:
        def stat(self):
            raise RuntimeError("force fallback")

        def cursor(self):
            # Pretend there are 4 entries
            return iter([("k1", "v1"), ("k2", "v2"), ("k3", "v3"), ("k4", "v4")])

    class _BeginCtx:
        def __enter__(self):
            return _Txn()

        def __exit__(self, exc_type, exc, tb):
            return False

    class _Env:
        def begin(self, *args, **kwargs):
            return _BeginCtx()

    s.env = _Env()
    assert s._count_entries() == 4


def test_get_ngram_count_returns_batch_only_on_txn_error(): #here, we are testing that the get ngram count returns the batch only on txn error
    # Ensures the exception path in get_ngram_count returns the buffered batch count.
    s = LMDBStorage.__new__(LMDBStorage)
    s.db = object()
    s._batch_counts = {(1, 2): 9}
    s._total_lookups = 0

    class _Env:
        def begin(self, *args, **kwargs):
            raise RuntimeError("forced begin failure")

    s.env = _Env()
    assert s.get_ngram_count((1, 2)) == 9
    assert s._total_lookups == 1


def test_batch_threshold_triggers_automatic_flush(monkeypatch, tmp_path: Path): #here, we are testing that the batch threshold triggers automatic flush and clears the batch
    # Make the batch small so we can trigger the auto-flush behavior deterministically.
    monkeypatch.setattr(LMDBStorage, "BATCH_SIZE", 3)
    lmdb_dir = tmp_path / "auto_flush.lmdb"

    s = LMDBStorage(lmdb_dir)
    try:
        s.store_ngram_count((1,), 1)
        s.store_ngram_count((2,), 1)
        assert len(s._batch_counts) == 2
        assert s.get_stats()["batch_entries"] == 2

        # Third unique n-gram should trigger auto-flush and clear the batch.
        s.store_ngram_count((3,), 1)
        assert len(s._batch_counts) == 0

        # Data should already be in LMDB.
        assert s.get_ngram_count((1,)) == 1
        assert s.get_ngram_count((2,)) == 1
        assert s.get_ngram_count((3,)) == 1

        stats = s.get_stats()
        assert stats["current_entries"] == 3
        assert stats["batch_entries"] == 0
        assert stats["total_entries"] == 3
    finally:
        s.close()


def test_ngram_train_lmdb_smoke(monkeypatch, tmp_path: Path):
    """LMDB integration smoke test for `NgramModel.train`.

    Avoids any real dataset/tokenizer artifacts by monkeypatching:
    - `Tokenizer.from_pretrained` to a stub tokenizer
    - `StreamingDataset` (inside `lm_system.models.ngram`) to a stub stream of token-id lists
    """
    model_root = tmp_path / "models"
    model_cfg = tmp_path / "config"
    model_root.mkdir(parents=True, exist_ok=True)
    model_cfg.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(cfg, "MODEL_PATH", model_root)
    monkeypatch.setattr(cfg, "MODEL_CONFIG_PATH", model_cfg)

    class _StubTokenizer:
        tokenizer_name = "stub-tokenizer"
        tokenizer_type = "stub"
        id_to_token = {0: "<pad>", 1: "a", 2: "b", 3: "c"}

        def __call__(self, text):
            return {"input_ids": torch.tensor([[1, 2, 3]])}

    monkeypatch.setattr(Tokenizer, "from_pretrained", lambda name: _StubTokenizer())

    class _StubStream:
        def __init__(self, *args, **kwargs):
            pass

        def __iter__(self):
            # two tiny "documents"
            yield [1, 2, 3]
            yield [2, 3, 1]

    import lm_system.models.ngram as ngram_mod

    monkeypatch.setattr(ngram_mod, "StreamingDataset", _StubStream)

    model = NgramModel.train(
        dataset_name="dummy",
        tokenizer_name="stub-tokenizer",
        n=2,
        storage_type="lmdb",
    )

    model_dir = cfg.MODEL_PATH / "ngram" / model.model_name
    assert (model_dir / "vocabulary.pkl").exists()
    assert (model_dir / "capacity.txt").exists()
    assert (model_dir / "ngrams.lmdb").exists()

    loaded = NgramModel(
        model_name=model.model_name,
        tokenizer_name="stub-tokenizer",
        n=2,
        storage_type="lmdb",
    )

    # Basic count sanity (should be at least 1 for (1,2) based on stub docs)
    assert loaded._get_ngram_count((1, 2)) >= 1

