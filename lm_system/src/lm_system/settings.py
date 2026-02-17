from pathlib import Path
import yaml
import logging
import sys
from lorem_text import lorem

settings = yaml.load(open(Path(__file__).parent / "settings.yaml"), yaml.Loader)

# BASE_PATH = Path(settings.get('base_path', Path(__file__).parents[3]))
# ----------------------------------------------------------------------
# Determine whether Ceph (lab) path exists; else use local path
# ----------------------------------------------------------------------
configured_base = Path(settings.get("base_path", "")).expanduser()
configured_data = Path(settings.get("data_path", "")).expanduser()

if (
    configured_base.is_absolute()
    and configured_data.is_absolute()
    and configured_base.exists()
    and configured_data.exists()
):
    BASE_PATH = configured_base
    DATA_PATH = configured_data
else:
    # Auto-detecting project root
    current_file = Path(__file__).resolve()
    for parent in current_file.parents:
        # Look specifically for your known project folder name
        if parent.name == "project-lm-ss25":
            BASE_PATH = parent
            break
    else:
        # fallback if the folder name changes in future
        BASE_PATH = current_file.parents[3]

    DATA_PATH = BASE_PATH / "datasets"
    

# Ensuring local folders exist BEFORE anything else
DATA_PATH.mkdir(parents=True, exist_ok=True)

# Auto-generating lorem dataset if DATA_PATH is empty
if not any(DATA_PATH.iterdir()):
    lorem_dir = DATA_PATH / "loremipsum"
    lorem_dir.mkdir(parents=True, exist_ok=True)
    sample_file = lorem_dir / "lorem-ipsum.txt"
    sentences = [lorem.sentence() for _ in range(1000)]
    with open(sample_file, "w", encoding="utf-8") as f:
        f.write("\n".join(sentences))

# This directory should contain one directory for every dataset, and nothing else
RESOURCE_PATH = BASE_PATH / "resources"
RESOURCE_PATH.mkdir(exist_ok=True, parents=True)
FASTTEXT_MODEL = settings.get('fasttext', 'cc.en.300.bin')

MODEL_PATH = BASE_PATH / 'generated' / 'models'
MODEL_PATH.mkdir(exist_ok=True, parents=True)
MODEL_CONFIG_PATH = MODEL_PATH / "config"
MODEL_CONFIG_PATH.mkdir(exist_ok=True, parents=True)

TOKENIZER_PATH = BASE_PATH / 'generated' / 'tokenizers'
TOKENIZER_PATH.mkdir(exist_ok=True, parents=True)
TOKENIZER_CONFIG_PATH = TOKENIZER_PATH / "config"
TOKENIZER_CONFIG_PATH.mkdir(exist_ok=True, parents=True)

# Centralized Logging Configuration
LOG_DIR = BASE_PATH / 'logs'
LOG_DIR.mkdir(exist_ok=True, parents=True)

# Dataset Paths (Issue #10: Enhanced preprocessing with paragraph-based storage)
# Note: Raw and preprocessed datasets are stored in:
#   - datasets/{dataset_name}/raw/{dataset_name}.txt
#   - datasets/{dataset_name}/preprocessed/{dataset_name}.txt
# Paths are managed via get_raw_path() and get_preprocessed_path() in preprocessed_datasets.py

# Performance Profiling Path (Issue #14)
PROFILE_DIR = LOG_DIR / 'profile'
PROFILE_DIR.mkdir(exist_ok=True, parents=True)

# Path for storing timing data
TIMING_DIR = LOG_DIR / 'times'
TIMING_DIR.mkdir(exist_ok=True, parents=True)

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
    system_log_file = LOG_DIR / "system.log"
    file_handler = logging.FileHandler(system_log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG if DEBUG else logging.WARNING)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)

    root_logger = logging.getLogger()
    root_logger.addHandler(file_handler)
    
    module_log_file = LOG_DIR / "modules.log"
    file_handler = logging.FileHandler(module_log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG if DEBUG else logging.WARNING)
    file_formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(file_formatter)
    
    # Add file handler to root logger (all modules log here)
    modules_logger = logging.getLogger("modules")
    modules_logger.addHandler(file_handler)

    # Log the initialization
    logger = logging.getLogger("modules")
    logger.info(f"Logging initialized. \nSystem logs saved to: {system_log_file}\nModule logs saved to: {module_log_file}")
    return logger


MODULE_LOG = setup_logging()
