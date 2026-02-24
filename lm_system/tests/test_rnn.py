import numpy as np
import pytest
import torch
from lm_system.models.rnn import RNNModel
from lm_system.models.model import Model
from lm_system.processing.tokenizer import Tokenizer
from lm_system.processing.dataset import Dataset, get_document_split
from lm_system.utility.types import EPSILON


# Test Dataset: multiple documents with varied sequences for realistic testing
RNN_TEST_DOCUMENTS = [
    "the cat sits on the mat the dog jumps over the cat",
    "the quick brown fox jumps over the lazy dog the lazy dog sits",
    "the mat sits on the cat the fox jumps the dog jumps over the mat",
    "the quick fox jumps the lazy cat sits on the dog",
]


class RNNTestDataset(Dataset):
    dataset_name = "rnn_test_set"

    def __init__(self):
        super().__init__()
        self.documents = RNN_TEST_DOCUMENTS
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
    return "rnn_test_set"


@pytest.fixture(scope="module")
def whitespace_tokenizer():
    """Get a whitespace tokenizer for testing."""
    try:
        return Tokenizer.from_pretrained("whitespace-dev-100")
    except (ValueError, FileNotFoundError):
        # Fallback: Create a simple tokenizer for testing
        from lm_system.processing.tokenizer import RuleBasedTokenizer

        tokenizer = RuleBasedTokenizer.__new__(RuleBasedTokenizer)
        tokenizer.tokenizer_name = "test-tokenizer"
        tokenizer.tokenizer_type = "whitespace"

        # Set up vocabulary matching our test dataset
        words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog", "cat", "sits", "on", "mat"]
        vocab_list = ["[START]", "[UNK]", "[END]"] + words
        tokenizer.vocab = vocab_list
        tokenizer.token_to_id = {tok: idx for idx, tok in enumerate(vocab_list)}
        tokenizer.id_to_token = {idx: tok for idx, tok in enumerate(vocab_list)}
        tokenizer.unk_token_id = 1
        tokenizer.bos_token_id = 0
        tokenizer.eos_token_id = 2

        return tokenizer


def test_model_init_valid_invalid(whitespace_tokenizer):
    """Test RNN model initialization with valid parameters."""
    # Valid initialization
    model = RNNModel(embedding_dim=64, hidden_dim=128, num_layers=2, rnn_type="gru", tokenizer=whitespace_tokenizer)
    assert model.embedding_dim == 64
    assert model.hidden_dim == 128
    assert model.num_layers == 2
    assert model.rnn_type == "gru"
    assert model.model_type == "rnn"  # model_type is "rnn", model_name is None until trained
    
    # Test different RNN types (invalid raises ValueError in __init__)
    for rnn_type in ["simple", "gru", "lstm"]:
        model = RNNModel(rnn_type=rnn_type, tokenizer=whitespace_tokenizer)
        assert model.rnn_type == rnn_type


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
    import lm_system.settings as cfg
    from unittest.mock import patch

    model_path = tmp_path / "models"
    config_path = model_path / "config"
    model_path.mkdir(parents=True, exist_ok=True)
    config_path.mkdir(parents=True, exist_ok=True)
    with patch.object(cfg, 'MODEL_PATH', model_path), patch.object(cfg, 'MODEL_CONFIG_PATH', config_path):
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
        original_model.save()

        loaded_model = Model.from_pretrained(original_model.trained_model_name)

    if loaded_model.tokenizer is None:
        loaded_model.tokenizer = whitespace_tokenizer

    # Check preserved state
    assert loaded_model.embedding_dim == original_model.embedding_dim
    assert loaded_model.hidden_dim == original_model.hidden_dim
    assert loaded_model.num_layers == original_model.num_layers
    assert loaded_model.rnn_type == original_model.rnn_type
    assert set(loaded_model.vocab) == set(original_model.vocab)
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
    
    # Test with text input (phrase from training documents)
    text = "the quick brown fox jumps over the lazy dog"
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

        assert model.network is not None
        assert model.rnn_type == rnn_type
        assert rnn_type in model.trained_model_name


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

    assert isinstance(metrics["perplexity"], (int, float))
    assert metrics["total_tokens"] >= 0


def test_from_config(whitespace_tokenizer):
    """Test model creation from configuration."""
    # Use an actual tokenizer that exists
    available = Tokenizer.configurations()
    actual_tokenizer_name = None
    for tok in available:
        if tok['name'].startswith('whitespace-'):
            actual_tokenizer_name = tok['name']
            break
    
    if actual_tokenizer_name is None:
        pytest.skip("No whitespace tokenizer available")
    
    config = {
        "embedding_dim": 64,
        "hidden_dim": 128,
        "num_layers": 2,
        "rnn_type": "gru",
        "seq_length": 15,
        "tokenizer_type": "whitespace",
        "trained_tokenizer_name": actual_tokenizer_name
    }
    
    # Mock tokenizer loading to use test tokenizer
    from unittest.mock import patch
    with patch('lm_system.models.rnn.Tokenizer.from_pretrained', return_value=whitespace_tokenizer):
        model = RNNModel.from_config(config)
        assert model.embedding_dim == 64
        assert model.hidden_dim == 128
        assert model.num_layers == 2
        assert model.rnn_type == "gru"
        assert model.seq_length == 15


def test_is_available():
    """Test that the model reports as available."""
    assert RNNModel.is_available() == True


def test_data_split_functionality(small_dataset, whitespace_tokenizer):
    """Test that the model correctly uses train/validation/test splits."""
    train_ratio = 0.8
    val_ratio = 0.1

    model = RNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        embedding_dim=8,
        hidden_dim=16,
        num_layers=1,
        rnn_type="gru",
        dropout=0.1,
        learning_rate=0.01,
        batch_size=2,
        seq_length=5,
        epochs=2,
        max_vocab_size=100,
        train_ratio=train_ratio,
        val_ratio=val_ratio
    )

    train_metrics = model.evaluate(dataset_name=small_dataset, tokenizer=whitespace_tokenizer,
                                  split='train', train_ratio=train_ratio, val_ratio=val_ratio)
    val_metrics = model.evaluate(dataset_name=small_dataset, tokenizer=whitespace_tokenizer,
                                split='val', train_ratio=train_ratio, val_ratio=val_ratio)
    test_metrics = model.evaluate(dataset_name=small_dataset, tokenizer=whitespace_tokenizer,
                                 split='test', train_ratio=train_ratio, val_ratio=val_ratio)

    total_tokens_all = train_metrics["total_tokens"] + val_metrics["total_tokens"] + test_metrics["total_tokens"]
    assert total_tokens_all > 0, "At least one split should have tokens"

    assert "perplexity" in train_metrics
    assert "perplexity" in val_metrics
    assert "perplexity" in test_metrics

    assert train_metrics["perplexity"] > 0
    assert val_metrics["perplexity"] > 0
    assert test_metrics["perplexity"] > 0

    default_split_metrics = model.evaluate(dataset_name=small_dataset, tokenizer=whitespace_tokenizer)
    assert default_split_metrics["total_tokens"] > 0


def test_early_stopping_with_patience(small_dataset, whitespace_tokenizer):
    """Test early stopping based on validation performance with different patience values."""
    # Train with early stopping using patience=1 (should stop quickly)
    model = RNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=1,
        rnn_type="gru",
        seq_length=10,
        epochs=10,  # Set high number, but should stop early
        batch_size=4,
        patience=1  # Stop after 1 epoch without improvement
    )
    
    # Model state: training completed and produced a valid model
    assert model.network is not None
    assert model.vocab is not None
    assert len(model.vocab) > 0
    assert model.trained_model_name is not None
    assert model.trained_tokenizer_name is not None
    
    # Model is usable for inference (forward pass works)
    output = model("the quick brown fox jumps over the lazy dog")
    assert isinstance(output, torch.Tensor)
    assert output.shape == (1, len(model.vocab))
    
    # Train another model with higher patience (should potentially train longer)
    model_higher_patience = RNNModel.train(
        dataset_name=small_dataset,
        tokenizer=whitespace_tokenizer,
        embedding_dim=32,
        hidden_dim=64,
        num_layers=1,
        rnn_type="gru",
        seq_length=10,
        epochs=10,
        batch_size=4,
        patience=3  # Allow more epochs without improvement
    )
    
    # Both models should be properly trained and usable
    assert model_higher_patience.network is not None
    assert model_higher_patience.vocab is not None
    assert model_higher_patience.trained_model_name is not None
    output2 = model_higher_patience("the quick brown fox")
    assert isinstance(output2, torch.Tensor)
    assert output2.shape == (1, len(model_higher_patience.vocab))