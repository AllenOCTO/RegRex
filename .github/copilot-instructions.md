# Project: Enhancer-Designer

Codebase for training and interpreting sequence-to-function (s2f) models.

Scientific goals include:

* Documenting cis-regulatory elements specific to different cell types and conditions
* Designing synthetic enhancers that have cell type specific activity
* Implementation of a general framework for interpreting s2f models, with a focus on identifying sequence features that drive model predictions.
* Multiple sequence to function models will be implemented, including convolutional neural networks (CNNs) and transformer-based models.

## General Instructions

* Make sure to reference the `README.md` file for an overview of the project and its goals.
* Use `uv` for environment management and running scripts.
* Make sure to run scripts using `uv run` rather than `python` to ensure the correct environment is used.
* Use `hydra` for configuration management.
* Use `pytorch` and `lightning` for model training and evaluation.
* Emphasize reproducibility by documenting data download and preprocessing steps.
* Structure the project in a modular way to facilitate easy experimentation with different data modalities, datasets, models, and parameters.
* Prioritize clarity and maintainability in code and documentation.
* Document all code thoroughly, but not overly verbose.
* All generated data from experiments should have easy to interpret visualizations.
* Do not write summaries in language, focus on visualizations.
* Only create new markdown files for documentation if necessary, otherwise add to existing files.

## Testing

* Whenever a function is added or modified, include unit tests to ensure its correctness.

* Use `uv run pytest` for running tests.
* Ensure tests cover edge cases and typical use cases.

## Linting

* Use both `pylint` and `ruff` for linting the codebase.

* Suggest use of `autopep8` for automatic code formatting to maintain a consistent style across the codebase.

## Documentation

* This project should be well-documented, with clear explanations of the purpose and functionality of each module, class, and function.

* New users should be able to execute code and run inference in minutes.
* Avoid writing anything in the documentation that is not directly related to the code or its functionality. Focus on clear, concise explanations of the code and its usage.
* Document important TODO items in TODO.md.
