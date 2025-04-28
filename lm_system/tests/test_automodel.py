"""Tests for the AutoModel implementation."""

import pytest
import os
import json
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

from lm_system.models.model import AutoModel
from lm_system.models.ngram import NgramModel, LAPLACE_SMOOTHING


def test_from_pretrained_missing_config():
    """Test that from_pretrained raises FileNotFoundError for missing config.json"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # No config.json in directory
        with pytest.raises(FileNotFoundError):
            AutoModel.from_pretrained(tmp_dir)


def test_from_pretrained_invalid_model_type():
    """Test that from_pretrained raises ValueError for unknown model type"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create a config.json with unknown model type
        config = {
            "model_type": "unknown_model",
            "n": 2,
            "tokenizer_type": "whitespace",
            "smoothing_method": LAPLACE_SMOOTHING
        }
        
        config_path = os.path.join(tmp_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(config, f)
        
        # Should raise ValueError for unknown model type
        with pytest.raises(ValueError):
            AutoModel.from_pretrained(tmp_dir)


def test_from_pretrained_ngram():
    """Test that from_pretrained correctly loads an NgramModel"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create a config.json for ngram model
        config = {
            "model_type": "ngram",
            "n": 2,
            "tokenizer_type": "whitespace",
            "smoothing_method": LAPLACE_SMOOTHING
        }
        
        config_path = os.path.join(tmp_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(config, f)
        
        # Mock the load_model method to avoid actual file operations
        # Note: We don't use assert_called_once_with because load_model is called twice:
        # once during NgramModel initialization and once by from_pretrained
        with patch.object(NgramModel, 'load_model', return_value=None) as mock_load:
            model = AutoModel.from_pretrained(tmp_dir)
            
            # Check that the model was created with the right parameters
            assert isinstance(model, NgramModel)
            assert model.n == 2
            assert model.tokenizer_type == "whitespace"
            assert model.smoothing_method == LAPLACE_SMOOTHING
            
            # Check that load_model was called with the right path
            # The second call should be with the tmp_dir path
            assert mock_load.call_count == 2
            assert mock_load.call_args_list[1] == [(tmp_dir,), {}]


def test_from_pretrained_load_error_handling():
    """Test that from_pretrained properly handles errors from load_model"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create a config.json for ngram model
        config = {
            "model_type": "ngram",
            "n": 2,
            "tokenizer_type": "whitespace",
            "smoothing_method": LAPLACE_SMOOTHING
        }
        
        config_path = os.path.join(tmp_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(config, f)
        
        # Mock load_model to raise an error
        with patch.object(NgramModel, 'load_model', side_effect=FileNotFoundError("Model file not found")):
            with pytest.raises(FileNotFoundError):
                AutoModel.from_pretrained(tmp_dir)


def test_from_pretrained_integration():
    """Integration test for from_pretrained with a real NgramModel"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Create a model and save it
        model = NgramModel(n=2, tokenizer_type="whitespace", smoothing_method=LAPLACE_SMOOTHING)
        model.vocab = {0, 1, 2}
        model._update_ngram_count((0,), 5)
        model._update_ngram_count((0, 1), 2)
        
        # Create the config file
        config = {
            "model_type": "ngram",
            "n": 2,
            "tokenizer_type": "whitespace",
            "smoothing_method": LAPLACE_SMOOTHING
        }
        
        config_path = os.path.join(tmp_dir, "config.json")
        with open(config_path, "w") as f:
            json.dump(config, f)
        
        # Save the model
        model.save_model(tmp_dir)
        
        # Load the model using from_pretrained
        loaded_model = AutoModel.from_pretrained(tmp_dir)
        
        # Check that the model was loaded correctly
        assert isinstance(loaded_model, NgramModel)
        assert loaded_model.n == 2
        assert loaded_model.tokenizer_type == "whitespace"
        assert loaded_model.smoothing_method == LAPLACE_SMOOTHING
        
        # This should be loaded from the model file
        assert loaded_model._get_ngram_count((0,)) == 5
        assert loaded_model._get_ngram_count((0, 1)) == 2 