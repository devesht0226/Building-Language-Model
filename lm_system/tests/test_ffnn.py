import pytest
import torch
from lm_system.models.FFNN import FFNNModel
from lm_system.tokenizer import Tokenizer
from lm_system.dataset import Dataset


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    """Create a small test dataset for FFNN training."""
    text = "the quick brown fox jumps over the lazy dog the quick brown fox"
    path = tmp_path_factory.mktemp("data") / "ffnn_test.txt"
    path.write_text(text)
    Dataset.register("ffnn_test_set", str(path))
    return "ffnn_test_set"


@pytest.fixture(scope="module")
def whitespace_tokenizer():
    """Get a whitespace tokenizer for testing."""
    return Tokenizer.get("whitespace-dev-100")


def test_model_init_valid_invalid(whitespace_tokenizer):
    """Test FFNN model initialization with valid and invalid parameters."""
    # Valid initialization
    model = FFNNModel(context_size=3, embedding_dim=64, hidden_dim=128, tokenizer=whitespace_tokenizer)
    assert model.context_size == 3
    assert model.embedding_dim == 64
    assert model.hidden_dim == 128
    assert model.model_name == "ffnn"
    
    # Invalid context size
    with pytest.raises(ValueError):
        FFNNModel(context_size=0, tokenizer=whitespace_tokenizer)


def test_training_updates_model_state(small_dataset, whitespace_tokenizer):
    """Test that training properly updates model state."""
    # Train model
    model = FFNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        context_size=2,
        embedding_dim=32,
        hidden_dim=64,
        epochs=1,
        batch_size=4
    )
    
    # Check model state after training
    assert model.network is not None
    assert model.vocab is not None
    assert len(model.vocab) > 0
    assert model.trained_model_name is not None
    assert model.trained_tokenizer_name is not None


def test_save_and_reload_preserves_state(small_dataset, whitespace_tokenizer, tmp_path):
    """Test that saving and reloading preserves model state."""
    # Train and save model
    original_model = FFNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        context_size=2,
        embedding_dim=32,
        hidden_dim=64,
        epochs=1
    )
    original_model.save(tmp_path / "test_ffnn")
    
    # Load model
    loaded_model = FFNNModel.load(tmp_path / "test_ffnn")
    
    # Check preserved state
    assert loaded_model.context_size == original_model.context_size
    assert loaded_model.embedding_dim == original_model.embedding_dim
    assert loaded_model.hidden_dim == original_model.hidden_dim
    assert loaded_model.vocab == original_model.vocab
    assert loaded_model.trained_model_name == original_model.trained_model_name


def test_forward_pass_with_text(small_dataset, whitespace_tokenizer):
    """Test forward pass with text input."""
    model = FFNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        context_size=2,
        embedding_dim=32,
        hidden_dim=64,
        epochs=1
    )
    
    # Test with sufficient context
    text = "the quick"
    output = model(text)
    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, len(model.vocab))  # (batch_size=1, vocab_size)


def test_forward_pass_with_tensor(small_dataset, whitespace_tokenizer):
    """Test forward pass with tensor input."""
    model = FFNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        context_size=2,
        embedding_dim=32,
        hidden_dim=64,
        epochs=1
    )
    
    # Test with 1D tensor (single sequence)
    input_ids = torch.tensor([1, 2])
    output = model(input_ids)
    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, len(model.vocab))  # (batch_size=1, vocab_size)
    
    # Test with 2D tensor (batch)
    input_ids = torch.tensor([[1, 2], [3, 4]])
    output = model(input_ids)
    assert output.shape == (2, len(model.vocab))  # (batch_size=2, vocab_size)


def test_insufficient_context_handling(small_dataset, whitespace_tokenizer):
    """Test model behavior with insufficient context - should use padding."""
    model = FFNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        context_size=3,
        embedding_dim=32,
        hidden_dim=64,
        epochs=1
    )
    
    # Test with insufficient context - should work with padding
    short_text = "the"  # Only 1 token, need 3 - will be padded with [PAD] tokens (or 0)
    output = model(short_text)
    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, len(model.vocab))  # (batch_size=1, vocab_size) 