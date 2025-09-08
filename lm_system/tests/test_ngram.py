import pytest
import torch
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch
import pickle
import yaml
import re

from lm_system.models.ngram import NgramModel
from lm_system.memory_mapped_ngram_storage import MemoryMappedNgramStorage
from lm_system.tokenizer import Tokenizer
from lm_system.dataset import Dataset
import lm_system.settings as cfg


# Test Dataset
class TinyDataset(Dataset):
    dataset_name = "tiny_set"
    
    def __init__(self):
        super().__init__()
        self.text = "the quick brown fox jumps over the lazy dog the cat sits on the mat"
        self.documents = [self.text]
        self.current_index = 0
    
    def __iter__(self):
        self.current_index = 0
        return self
    
    def __next__(self):
        if self.current_index < len(self.documents):
            document = self.documents[self.current_index]
            self.current_index += 1
            return document
        else:
            raise StopIteration
    
    @classmethod
    def is_available(cls):
        return True


@pytest.fixture(scope="module")
def small_dataset():
    return "tiny_set"


@pytest.fixture(scope="module")
def whitespace_tokenizer():
    """Create a simple tokenizer for testing."""
    try:
        return Tokenizer.from_pretrained("whitespace-dev-100")
    except (ValueError, FileNotFoundError):
        # Create a minimal test tokenizer manually
        from lm_system.tokenizer import WhitespaceTokenizer
        
        tokenizer = WhitespaceTokenizer.__new__(WhitespaceTokenizer)
        tokenizer.trained_tok_name = "test-tokenizer"
        
        # Set up vocabulary matching our test dataset
        words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "cat", "sits", "on", "mat"]
        tokenizer.vocab = ["[START]", "[UNK]"] + words + ["[END]"]
        tokenizer.token_to_id = {tok: idx for idx, tok in enumerate(tokenizer.vocab)}
        tokenizer.id_to_token = {idx: tok for idx, tok in enumerate(tokenizer.vocab)}
        tokenizer.unk_token_id = 1
        tokenizer.bos_token_id = 0
        tokenizer.eos_token_id = len(tokenizer.vocab) - 1
        tokenizer.re_whitespace = re.compile(r"\s+")
        
        return tokenizer


@pytest.fixture
def temp_storage_path():
    """Create a temporary directory for storage tests."""
    temp_dir = tempfile.mkdtemp()
    storage_path = Path(temp_dir) / "test_ngrams.mmap"
    yield storage_path
    shutil.rmtree(temp_dir, ignore_errors=True)


@pytest.fixture
def mock_model_path(tmp_path):
    """Mock the MODEL_PATH setting for testing."""
    with patch.object(cfg, 'MODEL_PATH', tmp_path):
        yield tmp_path


class TestMemoryMappedNgramStorage:
    """Test the core MemoryMappedNgramStorage functionality."""
    
    def test_storage_initialization(self, temp_storage_path):
        """Test that storage file is properly initialized."""
        storage = MemoryMappedNgramStorage(temp_storage_path, max_entries=1000)
        
        assert temp_storage_path.exists()
        expected_size = storage.HEADER_SIZE + (1000 * storage.ENTRY_SIZE)
        assert temp_storage_path.stat().st_size == expected_size
        assert storage.max_entries_stored == 1000
        assert storage.current_entries == 0
        
        storage.close()
    
    def test_basic_storage_retrieval(self, temp_storage_path):
        """Test basic storage and retrieval of n-gram counts."""
        storage = MemoryMappedNgramStorage(temp_storage_path, max_entries=1000)
        
        # Test unigrams
        storage.store_ngram_count((1,), 5)
        assert storage.get_ngram_count((1,)) == 5
        
        # Test bigrams
        storage.store_ngram_count((1, 2), 3)
        assert storage.get_ngram_count((1, 2)) == 3
        
        # Test non-existent n-gram
        assert storage.get_ngram_count((99, 99)) == 0
        
        storage.close()
    
    def test_storage_capacity_limit(self, temp_storage_path):
        """Test behavior when storage reaches capacity."""
        storage = MemoryMappedNgramStorage(temp_storage_path, max_entries=3)
        
        # Fill up the storage
        storage.store_ngram_count((1,), 1)
        storage.store_ngram_count((2,), 2)
        storage.store_ngram_count((3,), 3)
        
        # Based on implementation, it logs error but doesn't raise exception
        storage.store_ngram_count((4,), 4)
        # Verify it wasn't actually stored
        assert storage.get_ngram_count((4,)) == 0
        
        storage.close()
    
    def test_data_persistence(self, temp_storage_path):
        """Test that data persists across storage instances."""
        # Store data in first instance
        storage1 = MemoryMappedNgramStorage(temp_storage_path, max_entries=1000)
        storage1.store_ngram_count((1, 2), 42)
        storage1.flush()
        storage1.close()
        
        # Load data in second instance
        storage2 = MemoryMappedNgramStorage(temp_storage_path, max_entries=1000)
        assert storage2.get_ngram_count((1, 2)) == 42
        storage2.close()


class TestNgramModelMemoryMapped:
    """Test NgramModel with memory-mapped storage implementation."""
    
    def test_model_init_valid_invalid(self, whitespace_tokenizer, tmp_path):
        """Test model initialization with valid and invalid parameters."""
        model = NgramModel(n=2, tokenizer=whitespace_tokenizer, smoothing_method="laplace")
        assert model.n == 2
        assert model.smoothing_method == "laplace"
        assert model.storage is None  # No storage for fresh models

        # Test with trained_model_name (will create storage)
        with patch.object(cfg, 'MODEL_PATH', tmp_path):
            model_with_storage = NgramModel(
                n=2, 
                tokenizer=whitespace_tokenizer, 
                smoothing_method="laplace", 
                trained_model_name="test-model"
            )
            assert model_with_storage.storage is not None

        with pytest.raises(ValueError):
            NgramModel(n=2, tokenizer=whitespace_tokenizer, smoothing_method="invalid")
    
    def test_training_updates_ngram_counts(self, whitespace_tokenizer, small_dataset, mock_model_path):
        """Test that training properly updates N-gram counts in memory-mapped storage."""
        model = NgramModel.train(
            small_dataset, whitespace_tokenizer, n=2, 
            smoothing_method="laplace"
        )

        assert len(model.vocab) > 0
        assert model.storage is not None
        assert isinstance(model.storage, MemoryMappedNgramStorage)
        
        # Test that n-gram counts are stored
        # The vocab after training may be different than the tokenizer's vocab
        # Find a token that should definitely exist in our dataset
        expected_tokens = ["the", "quick", "brown", "fox", "cat", "dog"]
        found_token = None
        for token in expected_tokens:
            if token in model.vocab:
                found_token = token
                break
        
        if found_token:
            # Convert token to ID using the model's vocab
            token_id = None
            for tid, tok in enumerate(model.vocab):
                if tok == found_token:
                    token_id = tid
                    break
            
            if token_id is not None:
                unigram_count = model._get_ngram_count((token_id,))
                assert unigram_count > 0, f"Token '{found_token}' (ID: {token_id}) should have count > 0"
        else:
            # If none of our expected tokens are found, just verify storage exists and has some entries
            assert model.storage.current_entries > 0, "Storage should have some entries after training"
    
    def test_probability_laplace(self, whitespace_tokenizer, small_dataset, mock_model_path):
        """Test Laplace smoothing probability calculations."""
        model = NgramModel.train(
            small_dataset, whitespace_tokenizer, n=2, 
            smoothing_method="laplace"
        )

        ids = whitespace_tokenizer("the quick")["input_ids"][0].tolist()
        
        if len(ids) >= 2:
            prob = model.get_probability((ids[0],), ids[1])
            assert prob > 0.0
    
    def test_probability_backoff(self, whitespace_tokenizer, small_dataset, mock_model_path):
        """Test stupid backoff probability calculations."""
        model = NgramModel.train(
            small_dataset, whitespace_tokenizer, n=2, 
            smoothing_method="stupid_backoff"
        )

        ids = whitespace_tokenizer("the quick")["input_ids"][0].tolist()
        if len(ids) >= 2:
            prob = model.get_probability((ids[0],), ids[1])
            assert prob > 0.0
    
    def test_forward_input_formats(self, whitespace_tokenizer, small_dataset, mock_model_path):
        """Test model forward pass with different input formats."""
        model = NgramModel.train(
            small_dataset, whitespace_tokenizer, n=2, 
            smoothing_method="laplace"
        )

        # Test with string input
        logits_from_text = model("the quick")
        assert logits_from_text.ndim == 3

        # Test with tensor input
        input_tensor = whitespace_tokenizer("the quick")["input_ids"][0]
        logits_from_tensor = model(input_tensor)
        assert logits_from_tensor.ndim == 3
    
    def test_save_and_reload_preserves_state(self, whitespace_tokenizer, small_dataset, mock_model_path):
        """Test that saving and loading preserves model state."""
        # Train model
        model = NgramModel.train(
            small_dataset, whitespace_tokenizer, n=2,
            smoothing_method="laplace"
        )
        
        original_vocab = model.vocab.copy()
        original_trained_name = model.trained_model_name
        
        # Get test counts before saving
        test_tokens = list(model.vocab)[:min(3, len(model.vocab))]
        original_counts = {}
        for token in test_tokens:
            original_counts[token] = model._get_ngram_count((token,))
        
        # Save the model
        model.save()
        
        # Load the model
        loaded = NgramModel(
            n=2, 
            tokenizer=whitespace_tokenizer, 
            smoothing_method="laplace",
            trained_model_name=original_trained_name
        )
        
        # Verify model state preservation
        assert loaded.vocab == original_vocab
        assert loaded.smoothing_method == model.smoothing_method
        assert loaded.n == model.n
        
        # Verify n-gram counts are preserved
        for token in test_tokens:
            loaded_count = loaded._get_ngram_count((token,))
            assert loaded_count == original_counts[token]
    
    def test_ngram_count_abstraction_methods(self, whitespace_tokenizer, small_dataset, mock_model_path):
        """Test _get_ngram_count and _update_ngram_count methods."""
        model = NgramModel.train(
            small_dataset, whitespace_tokenizer, n=2, 
            smoothing_method="laplace"
        )
        
        # Test getting counts for existing n-grams
        vocab_list = list(model.vocab)
        if len(vocab_list) >= 1:
            # Test unigram count
            unigram_count = model._get_ngram_count((vocab_list[0],))
            assert unigram_count >= 0
            
            # Test updating counts
            original_count = model._get_ngram_count((vocab_list[0],))
            model._update_ngram_count((vocab_list[0],), 5)
            new_count = model._get_ngram_count((vocab_list[0],))
            assert new_count == original_count + 5
    
    def test_forward_pass_consistency(self, whitespace_tokenizer, small_dataset, mock_model_path):
        """Test that forward pass produces consistent results."""
        model = NgramModel.train(
            small_dataset, whitespace_tokenizer, n=2, 
            smoothing_method="laplace"
        )
        
        test_text = "the quick"
        logits1 = model(test_text)
        logits2 = model(test_text)
        
        # Results should be identical
        assert torch.allclose(logits1, logits2)
        assert logits1.ndim == 3
        assert not torch.isnan(logits1).any()


class TestNgramModelIntegration:
    """Integration tests for complete workflows."""
    
    def test_end_to_end_workflow(self, whitespace_tokenizer, small_dataset, mock_model_path):
        """Test complete workflow from training to inference."""
        # Train model
        model = NgramModel.train(
            small_dataset, whitespace_tokenizer, n=2, 
            smoothing_method="laplace"
        )
        
        # Verify model is properly trained
        assert len(model.vocab) > 0
        assert model.storage is not None
        assert model.trained_model_name is not None
        
        # Test inference capabilities
        test_input = "the cat"
        logits = model(test_input)
        assert logits.ndim == 3
        assert not torch.isnan(logits).any()
        
        # Test model persistence
        model.save()
        
        # Verify files were created
        model_dir = mock_model_path / "ngram" / model.trained_model_name
        assert (model_dir / "metadata.pkl").exists()
        assert (model_dir / "ngrams.mmap").exists()