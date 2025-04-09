Basis module for the LM system. 

### Dependencies

Dependencies are managed via poetry, see the documentation for installation notes: https://python-poetry.org/docs/

- Install dependencies: 

    `poetry install`

- Add a new dependency:

    `poetry add <dependency name>`

- To run the project or tests, activate the environment first:

    `poetry shell`

### Settings

- Set the appropriate paths in `./src/lm_system/settings.yaml`

### Tests

- To run the test, go to `./tests` and run `pytest`
