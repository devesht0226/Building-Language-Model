from lm_system.preprocessor import Preprocessor
import pytest


def test_preprocessor_getter():
    """Test if preprocessors are created and exceptions are thrown"""
    with pytest.raises(ValueError):
        Preprocessor.get("not_a_preprocessor")

    for preprocessor in Preprocessor.__subclasses__():
        Preprocessor.get(preprocessor.preprocessor_name)


def test_whitespace():
    """Test if the whitespace preprocessor works as expected"""
    preprocessor = Preprocessor.get('verbatim_preprocessor')
    
    assert preprocessor("the quick brown fox") == "the quick brown fox"
