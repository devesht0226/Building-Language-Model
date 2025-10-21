from pathlib import Path
import yaml
import logging
import sys

settings = yaml.load(open(Path(__file__).parent / "settings.yaml"), yaml.Loader)

BASE_PATH = Path(settings.get('base_path', Path(__file__).parents[2]))

# This directory should contain one directory for every dataset, and nothing else
DATA_PATH = Path(settings.get('data_path', Path(__file__).parents[2] / "datasets"))
DATA_PATH.mkdir(exist_ok=True, parents=True)
RESOURCE_PATH = Path(settings.get('base_path', Path(__file__).parents[2])) / "resources"
RESOURCE_PATH.mkdir(exist_ok=True, parents=True)
FASTTEXT_MODEL = settings.get('fasttext', 'cc.en.300.bin')

MODEL_PATH = BASE_PATH / 'generated' / 'models'
MODEL_PATH.mkdir(exist_ok=True, parents=True)

TOKENIZER_PATH = BASE_PATH / 'generated' / 'tokenizers'
TOKENIZER_PATH.mkdir(exist_ok=True, parents=True)
TOKENIZER_CONFIG_PATH = TOKENIZER_PATH / "config"
TOKENIZER_CONFIG_PATH.mkdir(exist_ok=True, parents=True)

# Centralized Logging Configuration
LOG_DIR = BASE_PATH / 'logs'
LOG_DIR.mkdir(exist_ok=True, parents=True)

# Path for storing timing data
TIMING_PATH = LOG_DIR / 'times'
TIMING_PATH.mkdir(exist_ok=True, parents=True)

DEBUG = settings.get('debug', False)

# Networking
origins = settings.get('origins', ['*'])  # Allow all origins by default, can be overridden in production

# Logging
def setup_logging():
    """Set up centralized logging configuration for the entire lm_system package."""
    # Configure root logger with basic settings
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        stream=sys.stdout,
        force=True  # Override any existing configuration
    )
    
    # Create main log file handler for all components
    main_log_file = LOG_DIR / "lm_system.log"
    file_handler = logging.FileHandler(main_log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    
    # Add file handler to root logger (all modules log here)
    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)
    
    # Log the initialization
    logger = logging.getLogger(__name__)
    logger.info(f"Logging initialized. All logs saved to: {main_log_file}")


setup_logging()


def get_logger(name):
    """Get a configured logger for any module.
    
    Args:
        name (str): The name for the logger, typically __name__ from the calling module
        
    Returns:
        logging.Logger: A configured logger instance
    """
    return logging.getLogger(name)



# TODO code that loads all of the configurations in variables
class SettingX:
    """Helper for tokenizer file paths and directories."""

    @classmethod
    def ensure_dirs(cls):
        # Making sure vocab and config directories exist.
        # TOKENIZER_PATH.mkdir(parents=True, exist_ok=True)
        # (TOKENIZER_PATH / "config").mkdir(parents=True, exist_ok=True)
        pass

    @classmethod
    def vocab_path(cls, tokenizer_name: str) -> Path:
        # Path - tokenizer's vocabulary JSON.
        cls.ensure_dirs()
        return TOKENIZER_PATH / tokenizer_name / "vocabulary.json"

    @classmethod
    def config_path(cls, trained_tok_name: str) -> Path:
        # Path - trained tokenizer's whitespace config (YAML).
        cls.ensure_dirs()
        return TOKENIZER_PATH / "config" / f"{trained_tok_name}.yaml"
