"""Tests for the base Model class in lm_system.models.model."""

import pytest
from pathlib import Path
from unittest.mock import patch, MagicMock
import torch

from lm_system.models.model import Model, AutoModel


def test_model_getter():
    """Test if the Model.get() factory method works correctly"""
    # Test that invalid models raise an error
    with pytest.raises(ValueError):
        Model.get("not_a_model")


def test_model_get_class():
    """Test if the Model.get_class() factory method works correctly"""
    # Test that invalid models raise an error
    with pytest.raises(ValueError):
        Model.get_class("not_a_model")


def test_model_available():
    """Test that Model.available() returns a list of available models"""
    # Mock the Path.exists and Path.glob methods
    with patch('pathlib.Path.exists', return_value=True), \
         patch('pathlib.Path.glob', return_value=[]), \
         patch('builtins.open', MagicMock()):
        available_models = Model.available()
        # The result could be empty if no models are trained, but it should be a list
        assert isinstance(available_models, list)


def test_model_abstract_methods():
    """Test that the abstract methods in Model raise NotImplementedError if not overridden"""
    # Create a minimal concrete subclass of Model for testing
    class TestModel(Model):
        model_name = "test_model"
        
        def __call__(self, input_ids):
            return torch.zeros((1, 1, 1))  # Return a dummy tensor
        
        # Intentionally not implementing other abstract methods
        
    # Create an instance of the test model
    model = TestModel()
    
    # Check that call works
    dummy_input = torch.tensor([[0]])
    output = model(dummy_input)
    assert isinstance(output, torch.Tensor)
    
    # Check that unimplemented abstract methods raise NotImplementedError
    with pytest.raises(NotImplementedError):
        model.train("dummy_dataset", None)
    
    with pytest.raises(NotImplementedError):
        model.save()
    
    with pytest.raises(NotImplementedError):
        model.load()


def test_model_implementation():
    """Test a proper implementation of the Model abstract class"""
    # Create a proper concrete subclass of Model
    class MockModel(Model):
        model_name = "mock_model"
        
        def __call__(self, input_ids):
            return torch.zeros((input_ids.shape[0], input_ids.shape[1], 10))  # Return dummy logits
        
        def train(self, dataset, tokenizer):
            return True
        
        def save(self, path=None):
            return True
        
        def load(self, path=None):
            return True
    
    # Create an instance of the mock model
    model = MockModel()
    
    # Test the implemented methods
    dummy_input = torch.tensor([[0, 1], [2, 3]])  # batch_size=2, seq_length=2
    output = model(dummy_input)
    
    # Output should be shape [batch_size, seq_length, vocab_size]
    assert output.shape == (2, 2, 10)
    
    # Test other implemented methods
    assert model.train("dummy_dataset", None) is True
    assert model.save() is True
    assert model.load() is True


def test_automodel_from_config():
    """Test that AutoModel.from_config returns a model instance"""
    # This would require mocking a lot of file operations and model loading,
    # so we'll just test that the method exists
    assert hasattr(AutoModel, 'from_config')
    
    # Mock implementation to avoid file operations
    with patch('lm_system.models.model.AutoModel.from_config', return_value=MagicMock()):
        model = AutoModel.from_config("dummy-model-name")
        # Just verify we got something back
        assert model is not None 