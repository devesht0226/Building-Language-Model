"""Language model implementations for the lm_system package."""

from lm_system.models import Model, AutoModel, NgramModel
from lm_system.pipeline import Pipeline, TextGenerationPipeline, TextCompletionPipeline, PerplexityPipeline
import logging
import sys
from pathlib import Path

__all__ = [
    'Model', 'AutoModel', 'NgramModel',
    'Pipeline', 'TextGenerationPipeline', 'TextCompletionPipeline', 'PerplexityPipeline'
]



# Set up basic logging configuration for the package
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    stream=sys.stdout
)

# Create a logger for this package
logger = logging.getLogger(__name__)

# Create a file handler that logs even debug messages
log_dir = Path(__file__).parent.parent.parent / "logs"
log_dir.mkdir(exist_ok=True)
log_file = log_dir / "lm_system.log"

file_handler = logging.FileHandler(log_file)
file_handler.setLevel(logging.DEBUG)
file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(file_formatter)

# Add the handlers to the logger
logger.addHandler(file_handler)

logger.info(f"Language Model System package initialized. Logs will be written to {log_file}")

