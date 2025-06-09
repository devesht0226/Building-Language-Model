import pytest
import torch
from lm_system.models.RNN import RNNModel
from lm_system.tokenizer import Tokenizer
from lm_system.dataset import Dataset


@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    """Create a small test dataset for RNN training."""
    text = "the quick brown fox jumps over the lazy dog the quick brown fox jumps over the lazy dog"
    path = tmp_path_factory.mktemp("data") / "rnn_test.txt"
    path.write_text(text)
    Dataset.register("rnn_test_set", str(path))
    return "rnn_test_set"


@pytest.fixture(scope="module")
def whitespace_tokenizer():
    """Get a whitespace tokenizer for testing."""
    return Tokenizer.get("whitespace-dev-100")


def test_model_init_valid_invalid(whitespace_tokenizer):
    """Test RNN model initialization with valid and invalid parameters."""
    # Valid initialization
    model = RNNModel(embedding_dim=64, hidden_dim=128, num_layers=2, rnn_type="gru", tokenizer=whitespace_tokenizer)
    assert model.embedding_dim == 64
    assert model.hidden_dim == 128
    assert model.num_layers == 2
    assert model.rnn_type == "gru"
    assert model.model_name == "rnn"
    
    # Test different RNN types
    for rnn_type in ["simple", "gru", "lstm"]:
        model = RNNModel(rnn_type=rnn_type, tokenizer=whitespace_tokenizer)
        assert model.rnn_type == rnn_type
    
    # Invalid RNN type
    with pytest.raises(ValueError):
        RNNModel(rnn_type="invalid", tokenizer=whitespace_tokenizer)


def test_training_updates_model_state(small_dataset, whitespace_tokenizer):
    """Test that training properly updates model state."""
    # Train model
    model = RNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=1,
        rnn_type="gru",
        seq_length=10,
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
    original_model = RNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=1,
        rnn_type="lstm",
        seq_length=10,
        epochs=1
    )
    original_model.save(tmp_path / "test_rnn")
    
    # Load model
    loaded_model = RNNModel.load(tmp_path / "test_rnn")
    
    # Check preserved state
    assert loaded_model.embedding_dim == original_model.embedding_dim
    assert loaded_model.hidden_dim == original_model.hidden_dim
    assert loaded_model.num_layers == original_model.num_layers
    assert loaded_model.rnn_type == original_model.rnn_type
    assert loaded_model.vocab == original_model.vocab
    assert loaded_model.trained_model_name == original_model.trained_model_name


def test_forward_pass_with_text(small_dataset, whitespace_tokenizer):
    """Test forward pass with text input."""
    model = RNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=1,
        seq_length=10,
        epochs=1
    )
    
    # Test with text input
    text = "the quick brown"
    output = model(text)
    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, len(model.vocab))  # (batch_size=1, vocab_size)


def test_forward_pass_with_tensor(small_dataset, whitespace_tokenizer):
    """Test forward pass with tensor input."""
    model = RNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=1,
        seq_length=10,
        epochs=1
    )
    
    # Test with 1D tensor (single sequence)
    input_ids = torch.tensor([1, 2, 3])
    output = model(input_ids)
    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, len(model.vocab))  # (batch_size=1, vocab_size)
    
    # Test with 2D tensor (batch)
    input_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    output = model(input_ids)
    assert output.shape == (2, len(model.vocab))  # (batch_size=2, vocab_size)


def test_rnn_types_training(small_dataset, whitespace_tokenizer):
    """Test that all RNN types can be trained successfully."""
    for rnn_type in ["simple", "gru", "lstm"]:
        model = RNNModel.train(
            dataset_name=small_dataset,
            tokenizer=whitespace_tokenizer,
            embedding_dim=16,
            hidden_dim=32,
            num_layers=1,
            rnn_type=rnn_type,
            seq_length=5,
            epochs=1,
            batch_size=2
        )
        
        # Check that model is properly initialized
        assert model.network is not None
        assert model.rnn_type == rnn_type
        assert model.trained_model_name.endswith(rnn_type)


def test_hidden_state_handling(small_dataset, whitespace_tokenizer):
    """Test that hidden state is properly handled in forward pass."""
    model = RNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=1,
        rnn_type="lstm",
        seq_length=10,
        epochs=1
    )
    
    # Test with hidden state
    text = "the quick brown"
    output, hidden = model.forward(text)
    assert isinstance(output, torch.Tensor)
    assert hidden is not None
    
    # For LSTM, hidden should be a tuple (h, c)
    if model.rnn_type == "lstm":
        assert isinstance(hidden, tuple)
        assert len(hidden) == 2
    else:
        assert isinstance(hidden, torch.Tensor)


def test_evaluation_method(small_dataset, whitespace_tokenizer):
    """Test that the evaluation method works correctly."""
    model = RNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=1,
        seq_length=10,
        epochs=1
    )
    
    # Test evaluation
    metrics = model.evaluate(dataset_name=small_dataset, tokenizer=whitespace_tokenizer)
    
    # Check that all expected metrics are present
    assert "perplexity" in metrics
    assert "avg_log_likelihood" in metrics
    assert "total_tokens" in metrics
    
    # Check that metrics are reasonable
    assert metrics["perplexity"] > 0
    assert metrics["total_tokens"] > 0


def test_from_config(whitespace_tokenizer):
    """Test model creation from configuration."""
    config = {
        "embedding_dim": 64,
        "hidden_dim": 128,
        "num_layers": 2,
        "rnn_type": "gru",
        "seq_length": 15,
        "tokenizer_type": "whitespace",
        "trained_tokenizer_name": "whitespace-dev-100"
    }
    
    model = RNNModel.from_config(config)
    assert model.embedding_dim == 64
    assert model.hidden_dim == 128
    assert model.num_layers == 2
    assert model.rnn_type == "gru"
    assert model.seq_length == 15


def test_is_available():
    """Test that the model reports as available."""
    assert RNNModel.is_available() == True 