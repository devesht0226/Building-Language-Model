import pytest
import torch
from lm_system.models.ngram import NgramModel
from lm_system.tokenizer import Tokenizer
from lm_system.dataset import Dataset
from collections import defaultdict

@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory):
    text = "the quick brown fox"
    path = tmp_path_factory.mktemp("data") / "tiny.txt"
    path.write_text(text)
    Dataset.register("tiny_set", str(path))
    return "tiny_set"

@pytest.fixture(scope="module")
def whitespace_tokenizer():
    # maybe create this tokenizer to be independent?
    # all tests fail if this tokenizer is not there
    return Tokenizer.get("whitespace-dev-100")

def test_model_init_valid_invalid(whitespace_tokenizer):
    model = NgramModel(n=2, tokenizer=whitespace_tokenizer, smoothing_method="laplace")
    assert model.n == 2
    assert model.smoothing_method == "laplace"

    with pytest.raises(ValueError):
        NgramModel(n=2, tokenizer=whitespace_tokenizer, smoothing_method="invalid")

def test_training_updates_ngram_counts(whitespace_tokenizer, small_dataset):
    model = NgramModel.train(small_dataset, whitespace_tokenizer, n=2, smoothing_method="laplace")

    assert len(model.vocab) > 0
    assert sum(model.unigram_counts.values()) > 0
    bigram_dict = model.ngram_counts[1]
    assert isinstance(bigram_dict, defaultdict)
    assert any(bigram_dict.values())

def test_probability_laplace(whitespace_tokenizer, small_dataset):
    model = NgramModel.train(small_dataset, whitespace_tokenizer, n=2, smoothing_method="laplace")

    ids = whitespace_tokenizer("the quick")["input_ids"][0].tolist()
    prob = model.get_probability((ids[0],), ids[1])
    assert 0.0 < prob <= 1.0

def test_probability_backoff(whitespace_tokenizer, small_dataset):
    model = NgramModel.train(small_dataset, whitespace_tokenizer, n=2, smoothing_method="stupid_backoff")

    ids = whitespace_tokenizer("the quick")["input_ids"][0].tolist()
    prob = model.get_probability((ids[0],), ids[1])
    assert prob > 0.0

def test_forward_input_formats(whitespace_tokenizer, small_dataset):
    model = NgramModel.train(small_dataset, whitespace_tokenizer, n=2, smoothing_method="laplace")

    # Test with text input
    logits_from_text = model("the quick")
    assert logits_from_text.ndim == 3

    # Tensor format (the proper PyTorch way)
    input_tensor = whitespace_tokenizer("the quick")["input_ids"][0]  # Get tensor directly
    logits_from_tensor = model(input_tensor)
    assert logits_from_tensor.ndim == 3

    # Test with 2D tensor format (batch format)
    tensor_input_2d = torch.tensor([whitespace_tokenizer("the quick")["input_ids"][0].tolist()])
    logits_from_tensor_2d = model(tensor_input_2d)
    assert logits_from_tensor_2d.shape == logits_from_text.shape

def test_save_and_reload_preserves_state(whitespace_tokenizer, small_dataset):
    model = NgramModel.train(small_dataset, whitespace_tokenizer, n=2, smoothing_method="laplace")
    model.save()

    loaded = NgramModel(n=2, tokenizer=whitespace_tokenizer, smoothing_method="laplace", trained_model_name=model.trained_model_name)
    loaded.load()

    assert loaded.vocab == model.vocab
    assert loaded.smoothing_method == model.smoothing_method
    assert loaded.n == model.n
    assert sum(loaded.unigram_counts.values()) == sum(model.unigram_counts.values())
