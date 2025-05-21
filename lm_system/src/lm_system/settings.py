from pathlib import Path
import yaml

settings = yaml.load(open(Path(__file__).parent / "settings.yaml"), yaml.Loader)

BASE_PATH = Path(settings.get('base_path', Path(__file__).parents[2]))
# This directory should containt one directory for every dataset, and nothing else
DATA_PATH = Path(settings.get('data_path', Path(__file__).parents[2] / "datasets"))
DATA_PATH.mkdir(exist_ok=True, parents=True)

MODEL_PATH = BASE_PATH / 'generated' / 'models'
MODEL_PATH.mkdir(exist_ok=True, parents=True)

TOKENIZER_PATH = BASE_PATH / 'generated' / 'tokenizers'
TOKENIZER_PATH.mkdir(exist_ok=True, parents=True)

# TODO code that loads all of the configurations in variables
