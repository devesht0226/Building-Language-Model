import pathlib


BASE_PATH = pathlib.Path(__file__).parents[2]
BASE_PATH = pathlib.Path("/mnt/ceph/storage/data-in-progress/data-teaching/projects/project-lm-ss25")
# This directory should containt one directory for every dataset, and nothing else
DATA_BASE_PATH = pathlib.Path("/mnt/ceph/storage/data-in-progress/data-teaching/projects/project-lm-ss25/datasets")
MODEL_BASE_PATH = BASE_PATH / 'generated' / 'models'
MODEL_BASE_PATH.mkdir(exist_ok=True, parents=True)

TOKENIZER_BASE_PATH = BASE_PATH / 'generated' / 'tokenizers'
TOKENIZER_BASE_PATH.mkdir(exist_ok=True, parents=True)

# The directory names in DATA_BASE will serve as dataset identifiers
DATASETS = [
    _.stem
    for _ in DATA_BASE_PATH.glob("*")
    ]
