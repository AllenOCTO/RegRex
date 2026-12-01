# API Reference

Auto-generated from source docstrings.

**Start here:** [Python quick start: list models and plot a prediction](../getting-started/quick-start.md#python-api-from-dna-to-a-plot).
For an executable notebook with real HBE1 and ACTB sequences, use [From DNA to a plot](../generated/tutorials/api_quick_start.ipynb).

The [Python API contracts](python-contracts.md) document the approved
`Data -> Model -> TrainingTask -> Training -> TrainingResult` interface.
`regrex.experiments.Training` composes, previews, exports and runs single-stage training
on the CLI's core path; the contracts mark what is still pending.

## Modules

| Module | Description |
|--------|-------------|
| [Data](data.md) | DataModule, zarr datasets, sequence providers |
| [Models](models.md) | BaseModel interface, Enformer, DilatedCNN, Lightning modules |
| [Training](training.md) | Callbacks, schedulers, metrics, batch utilities |
| [Generating](generating.md) | SequenceGenerator, oracle, sequence design |
| [Interpretation](interpretation.md) | Attribution methods, embeddings, interpretation utilities |
| [Utils](utils.md) | Sequence encoding, logging, track utilities |
