import pytest
import torch
import yaml
from pathlib import Path
from lm_system.models.model import Model
from lm_system.models.ngram import NgramModel
from lm_system.processing.tokenizer import Tokenizer
from lm_system.processing.dataset import Dataset
import lm_system.settings as cfg


@pytest.fixture(scope="module")
def dummy_dataset(tmp_path_factory):
    path = tmp_path_factory.mktemp("modeldata") / "small.txt"
    path.write_text("the quick brown fox")
    Dataset.register("model_test_set", str(path))
    return "model_test_set"


@pytest.fixture(scope="module")
def whitespace_tokenizer():
    return Tokenizer.get("whitespace-dev-100")


def test_model_get_class_and_get(whitespace_tokenizer):
    # Registered class
    _class = Model.get("ngram")
    assert issubclass(_class, Model)

    # Instantiation through get()
    instance = Model.get("ngram")
    assert isinstance(instance, Model)


def test_model_available(tmp_path):
    # Simulate a YAML config
    config_dir = Path(cfg.MODEL_PATH) / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / "ngram-2-test.yaml"
    config_content = {
        "model_type": "ngram",
        "n": 2,
        "tokenizer_type": "whitespace",
        "smoothing_method": "laplace"
    }
    with open(config_path, "w") as f:
        yaml.dump(config_content, f)

    available = Model.available()
    assert any(m["name"] == "ngram" for m in available)


def test_model_from_pretrained(dummy_dataset, whitespace_tokenizer):
    """Test loading a model using from_pretrained."""
    # First train and save a model
    model = NgramModel.train(dummy_dataset, whitespace_tokenizer, n=2, tokenizer_type="whitespace")
    model.save()
    
    # Now load it back using Model.from_pretrained
    loaded = Model.from_pretrained(model.trained_model_name)
    assert isinstance(loaded, NgramModel)
    assert loaded.n == 2
    assert loaded.tokenizer_type == "whitespace"
