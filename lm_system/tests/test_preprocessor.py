from lm_system.processing.preprocessor import Preprocessor
import pytest


def test_preprocessor_getter():
    """Test if preprocessors are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Preprocessor.get("not_a_preprocessor")

    # Test if the available modules can be instanciated
    for preprocessor_name in Preprocessor.available():
        Preprocessor.get(preprocessor_name)


def test_whitespace():
    """Test if the whitespace preprocessor works as expected"""
    preprocessor = Preprocessor.get('verbatim')
    
    assert preprocessor("the quick brown fox") == "the quick brown fox"
