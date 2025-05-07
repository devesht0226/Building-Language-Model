"""Language model implementations for the lm_system package."""

from lm_system.models.model import Model, AutoModel
from lm_system.models.ngram import NgramModel

__all__ = ['Model', 'AutoModel', 'NgramModel']

