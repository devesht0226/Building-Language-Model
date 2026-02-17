Basis module for the LM system. 

### Dependencies

Dependencies are managed via poetry, see the documentation for installation notes:py

- Install dependencies: 

    `poetry install`

- Add a new dependency:

    `poetry add <dependency name>`

- To run the project or tests, activate the environment first:

    `poetry shell`

- Run the api:

    `fastapi dev src/lm_system/main.py --port 8080`

- Run the cli to train models:

    `python3 train.py --help`

### Settings

- Set the appropriate paths in `./src/lm_system/settings.yaml`
- !Important: When changing the settings file, set `git update-index --assume-unchanged lm_system/src/lm_system/settings.yaml`. Do not commit changes to this file.

### Tests

- To run the test, go to `./tests` and run `pytest`

#### Test Coverage (Issue #13)

Test coverage is configured using `pytest-cov`. To run tests with coverage:

**Windows:**
```bash
run_coverage.bat
```

**Linux/Mac:**
```bash
chmod +x run_coverage.sh
./run_coverage.sh
```

**Manual:**
```bash
pytest --cov=src --cov-report=html --cov-report=term-missing
```

**View Coverage Report:**
- HTML Report: Open `htmlcov/index.html` in your browser
- Terminal Report: Shown after running tests

**Coverage Configuration:**
- Coverage settings are in `pyproject.toml` under `[tool.coverage.*]`
- Source code: `src/`
- Excluded: tests, venv, generated files, cache files

### Build container (i.e. for Slurm)

From this directory (`/lm_system`), run:

- Build the base image. Do this only once, unless the dependencies change. 

    `make build-base`

- Build the image with the local code:

    `make build-base`

- Push the image to the gitlab registry:

    `make publish`

Note: The working-directory in the container is `/lm_system/src/lm_system`

You can test if the container works with: 

`docker run registry.webis.de/code-teaching/projects/project-lm-ss25:0.0.1 python3 -c "import torch; print(torch.cuda.is_available())"`

