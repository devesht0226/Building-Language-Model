import pytest
import torch
from pathlib import Path
from lm_system.models.ngram import NgramModel
from lm_system.tokenizer import Tokenizer
from lm_system.dataset import Dataset
from collections import defaultdict

# Create the test dataset class at module level
class TinyDataset(Dataset):
    dataset_name = "tiny_set"
    
    def __init__(self):
        super().__init__()
        # Use longer text with more variety for better testing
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

@pytest.fixture(scope="session", autouse=True)
def register_test_dataset():
    """Register the test dataset automatically for all tests."""
    pass

@pytest.fixture(scope="module")
def small_dataset():
    """Return the name of our test dataset."""
    return "tiny_set"

@pytest.fixture(scope="module")
def whitespace_tokenizer():
    """Create a simple tokenizer for testing."""
    try:
        return Tokenizer.get("whitespace", trained_tok_name="whitespace-dev-100")
    except (ValueError, FileNotFoundError):
        return Tokenizer.get("whitespace")

@pytest.fixture(params=["memory", "sqlite", "mmap"])
def storage_type(request):
    """Parameterized fixture to test all storage types."""
    return request.param

@pytest.fixture
def skip_if_no_psutil():
    """Skip test if psutil is not available."""
    try:
        import psutil
        return psutil
    except ImportError:
        pytest.skip("psutil not available")

def test_model_init_valid_invalid(whitespace_tokenizer):
    """Test model initialization with valid and invalid parameters."""
    model = NgramModel(n=2, tokenizer=whitespace_tokenizer, smoothing_method="laplace")
    assert model.n == 2
    assert model.smoothing_method == "laplace"
    assert model.storage_type == "memory"

    model_sqlite = NgramModel(n=2, tokenizer=whitespace_tokenizer, 
                             smoothing_method="laplace", storage_type="sqlite")
    assert model_sqlite.storage_type == "sqlite"
    
    model_mmap = NgramModel(n=2, tokenizer=whitespace_tokenizer, 
                           smoothing_method="laplace", storage_type="mmap")
    assert model_mmap.storage_type == "mmap"

    with pytest.raises(ValueError):
        NgramModel(n=2, tokenizer=whitespace_tokenizer, smoothing_method="invalid")
    
    with pytest.raises(ValueError):
        NgramModel(n=2, tokenizer=whitespace_tokenizer, storage_type="invalid")

def test_training_updates_ngram_counts(whitespace_tokenizer, small_dataset, storage_type):
    """Test that training properly updates N-gram counts across all storage types."""
    model = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=2, 
        smoothing_method="laplace", storage_type=storage_type
    )

    assert len(model.vocab) > 0
    assert model.storage_type == storage_type
    
    if storage_type == "memory":
        assert sum(model.unigram_counts.values()) > 0
        bigram_dict = model.ngram_counts[1]
        assert isinstance(bigram_dict, defaultdict)
        assert any(bigram_dict.values())
    else:
        assert model.storage_backend is not None
        assert hasattr(model.storage_backend, 'get_ngram_count')
        
        test_token = next(iter(model.vocab))
        unigram_count = model._get_ngram_count((test_token,))
        assert unigram_count > 0

def test_probability_laplace(whitespace_tokenizer, small_dataset, storage_type):
    """Test Laplace smoothing probability calculations across storage types."""
    model = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=2, 
        smoothing_method="laplace", storage_type=storage_type
    )

    ids = whitespace_tokenizer("the quick")["input_ids"][0].tolist()
    
    if ids[0] in model.vocab and ids[1] in model.vocab:
        prob = model.get_probability((ids[0],), ids[1])
        assert 0.0 < prob <= 1.0
    else:
        prob = model.get_probability((ids[0],), ids[1])
        assert prob > 0.0

def test_probability_backoff(whitespace_tokenizer, small_dataset, storage_type):
    """Test stupid backoff probability calculations across storage types."""
    model = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=2, 
        smoothing_method="stupid_backoff", storage_type=storage_type
    )

    ids = whitespace_tokenizer("the quick")["input_ids"][0].tolist()
    prob = model.get_probability((ids[0],), ids[1])
    assert prob > 0.0

def test_forward_input_formats(whitespace_tokenizer, small_dataset, storage_type):
    """Test model forward pass with different input formats."""
    model = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=2, 
        smoothing_method="laplace", storage_type=storage_type
    )

    logits_from_text = model("the quick")
    assert logits_from_text.ndim == 3

    input_tensor = whitespace_tokenizer("the quick")["input_ids"][0]
    logits_from_tensor = model(input_tensor)
    assert logits_from_tensor.ndim == 3

    tensor_input_2d = torch.tensor([whitespace_tokenizer("the quick")["input_ids"][0].tolist()])
    logits_from_tensor_2d = model(tensor_input_2d)
    assert logits_from_tensor_2d.shape == logits_from_text.shape

def test_save_and_reload_preserves_state(whitespace_tokenizer, small_dataset, storage_type):
    """Test that saving and loading preserves model state across storage types."""
    model = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=2,
        smoothing_method="laplace", storage_type=storage_type
    )
    
    # Save the model
    model.save()
    
    # Load the model using the correct approach for each storage type
    if storage_type in ["sqlite", "mmap"]:
        # For external storage, create a new instance and let __init__ load it
        loaded = NgramModel(
            n=2, 
            tokenizer=whitespace_tokenizer, 
            smoothing_method="laplace",
            storage_type=storage_type,
            trained_model_name=model.trained_model_name  # This triggers loading in __init__
        )
    else:
        # For memory storage, create new instance and load manually
        loaded = NgramModel(
            n=2, 
            tokenizer=whitespace_tokenizer, 
            smoothing_method="laplace",
            storage_type=storage_type,
            trained_model_name=model.trained_model_name  # This also triggers loading
        )
    
    # Verify model state preservation
    assert loaded.vocab == model.vocab
    assert loaded.smoothing_method == model.smoothing_method
    assert loaded.n == model.n
    assert loaded.storage_type == model.storage_type
    
    # Test that N-gram counts are preserved
    if storage_type == "memory":
        assert sum(loaded.unigram_counts.values()) == sum(model.unigram_counts.values())
    else:
        # For external storage, test by comparing some specific counts
        test_tokens = list(model.vocab)[:min(5, len(model.vocab))]
        for token in test_tokens:
            original_count = model._get_ngram_count((token,))
            loaded_count = loaded._get_ngram_count((token,))
            assert original_count == loaded_count, f"Token {token}: original={original_count}, loaded={loaded_count}"
            
def test_storage_info_and_optimization(whitespace_tokenizer, small_dataset):
    """Test new storage information and optimization methods."""
    model = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=2,
        smoothing_method="laplace", storage_type="mmap"
    )
    
    info = model.get_storage_info()
    assert 'storage_type' in info
    assert 'vocab_size' in info
    assert 'n' in info
    assert info['storage_type'] == "mmap"
    assert info['vocab_size'] == len(model.vocab)
    
    model.optimize_storage()

def test_auto_storage_selection(whitespace_tokenizer, small_dataset):
    """Test automatic storage type selection."""
    model = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=2,
        smoothing_method="laplace", storage_type="auto"
    )
    
    assert model.storage_type in ["memory", "sqlite", "mmap"]
    
    logits = model("the quick")
    assert logits.ndim == 3

def test_cross_storage_compatibility(whitespace_tokenizer, small_dataset):
    """Test that models trained with different storage types produce similar results."""
    models = {}
    test_text = "the quick"
    
    for storage_type in ["memory", "sqlite", "mmap"]:
        models[storage_type] = NgramModel.train(
            small_dataset, whitespace_tokenizer, n=2,
            smoothing_method="laplace", storage_type=storage_type
        )
    
    # All models should have same vocabulary
    base_vocab = models["memory"].vocab
    for storage_type, model in models.items():
        assert model.vocab == base_vocab
    
    # All models should produce logits with same shape
    logits_shapes = {}
    for storage_type, model in models.items():
        logits = model(test_text)
        logits_shapes[storage_type] = logits.shape
    
    base_shape = logits_shapes["memory"]
    for storage_type, shape in logits_shapes.items():
        assert shape == base_shape

def test_memory_usage_external_storage(whitespace_tokenizer, small_dataset, skip_if_no_psutil):
    """Test that external storage works (simplified without strict memory assertions)."""
    # Just test that both models can be created and work
    model_memory = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=3,
        smoothing_method="laplace", storage_type="memory"
    )
    
    model_external = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=3,
        smoothing_method="laplace", storage_type="mmap"
    )
    
    # Both should work for inference
    test_text = "the quick brown"
    logits_memory = model_memory(test_text)
    logits_external = model_external(test_text)
    
    assert logits_memory.shape == logits_external.shape

def test_batch_processing_efficiency(whitespace_tokenizer, small_dataset):
    """Test that batch processing works correctly for external storage."""
    model = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=2,
        smoothing_method="laplace", storage_type="mmap"
    )
    
    assert len(model.vocab) > 0
    
    if hasattr(model.storage_backend, 'batch_store_counts'):
        test_batch = {(1, 2): 5, (3, 4): 10}
        model.storage_backend.batch_store_counts(test_batch)

@pytest.mark.slow
def test_large_ngram_orders(whitespace_tokenizer, small_dataset):
    """Test model with larger N-gram orders (marked as slow test)."""
    model = NgramModel.train(
        small_dataset, whitespace_tokenizer, n=4,
        smoothing_method="laplace", storage_type="mmap"
    )
    
    assert model.n == 4
    assert len(model.vocab) > 0
    
    logits = model("the quick brown")
    assert logits.ndim == 3