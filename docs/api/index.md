# API Reference

Auto-generated from source docstrings.

The [Python API contracts](python-contracts.md) document the approved
`Data -> Model -> Task -> TrainingExperiment -> TrainingResult` interface.
They are mostly contract-only scaffolding, not an executable replacement for
the CLI; stored `Data(path)` selection, metadata and value access is the implemented part.

## Modules

| Module | Description |
|--------|-------------|
| [Data](data.md) | DataModule, zarr datasets, sequence providers |
| [Models](models.md) | BaseModel interface, Enformer, DilatedCNN, Lightning modules |
| [Training](training.md) | Callbacks, schedulers, metrics, batch utilities |
| [Generating](generating.md) | LedidiGenerator, oracle, sequence design |
| [Interpretation](interpretation.md) | Attribution methods, embeddings, interpretation utilities |
| [Utils](utils.md) | Sequence encoding, logging, track utilities |
