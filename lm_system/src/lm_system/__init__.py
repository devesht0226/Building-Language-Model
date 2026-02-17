"""Language model implementations for the lm_system package."""

from lm_system.settings import MODULE_LOG

# Use centralized logging from settings
MODULE_LOG.info("Language Model System package initialized with centralized logging")

# Lazy imports - only import when actually needed to avoid requiring torch for preprocessing
def __getattr__(name):
    """Lazy import for optional dependencies."""
    if name == 'Tokenizer':
        from lm_system.processing.tokenizer import Tokenizer
        return Tokenizer
    elif name == 'Dataset':
        from lm_system.processing.dataset import Dataset
        return Dataset
    elif name in ('Model', 'NgramModel', 'FFNNModel', 'RNNModel'):
        # These require torch - import only when needed
        try:
            from lm_system.models import Model, NgramModel, FFNNModel, RNNModel
            if name == 'Model':
                return Model
            elif name == 'NgramModel':
                return NgramModel
            elif name == 'FFNNModel':
                return FFNNModel
            elif name == 'RNNModel':
                return RNNModel
        except ImportError as e:
            raise ImportError(f"{name} requires torch. Install it with: pip install torch") from e
    elif name in ('Pipeline', 'TextGenerationPipeline'):
        try:
            from lm_system.generate import TextGenerationPipeline
            return TextGenerationPipeline
        except ImportError as e:
            raise ImportError(f"{name} requires torch. Install it with: pip install torch") from e
    raise AttributeError(f"module '{__name__}' has no attribute '{name}'")

__all__ = [
    'Tokenizer',
    'Model', 'NgramModel', 'FFNNModel', 'RNNModel',
    'Dataset',
    'Pipeline', 'TextGenerationPipeline'
]
