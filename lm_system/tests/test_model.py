"""Tests for the base Model class in lm_system.models.model."""

import pytest
import os
from pathlib import Path
from unittest.mock import patch

from lm_system.models.model import Model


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
    # This test mostly verifies that the method doesn't raise an error
    available_models = Model.available()
    # The result could be empty if no models are trained, but it should be a list
    assert isinstance(available_models, list)


def test_model_is_available():
    """Test the is_available class method"""
    # Create a mock subclass of Model for testing
    class MockModel(Model):
        model_name = "mock_model"
        
        def __call__(self, input_ids):
            pass
        
        def train_model(self, dataset, tokenizer):
            pass
        
        def save_model(self, path=None):
            pass
        
        def load_model(self, path=None):
            pass
    
    # Test with missing model file
    with patch('os.path.exists', return_value=False):
        assert not MockModel.is_available()
    
    # Test with existing model file
    with patch('os.path.exists', return_value=True):
        assert MockModel.is_available() 