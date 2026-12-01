---
title: API Reference
---

<div class="regrex-hero regrex-hero--section" markdown="1">

<div class="regrex-hero-copy" markdown="1">

# API Reference

<p class="regrex-tagline">Every public symbol.<br>Read from its docstring.</p>

Every public symbol has its own page, generated from the source docstrings.
The tables below and on each module page link to them.

[Core workflow](#core-workflow){ .md-button .md-button--primary }
[Python API contracts](python-contracts.md){ .md-button }

</div>

![RegRex mascot: a green T. rex in a lab coat and sunglasses playing a DNA double helix like a guitar](../assets/regrex-logo.png){ .regrex-mascot width="1254" height="1254" }

</div>

**Start here:** [Python quick start: list models and plot a prediction](../getting-started/quick-start.md#python-api-from-dna-to-a-plot).
For an executable notebook with real HBE1 and ACTB sequences, use [From DNA to a plot](../generated/tutorials/api_quick_start.ipynb).

## Core workflow

```python
import regrex
```

These are re-exported at the package root and are the stable entry points for the
core workflow.

The [Python API contracts](python-contracts.md) document the approved
`Data -> Model -> TrainingTask -> Training -> TrainingResult` interface.
`regrex.experiments.Training` composes, previews, exports and runs single-stage training
on the CLI's core path; the contracts mark what is still pending.

<!-- autosummary:
regrex.api.data.Data
regrex.api.model.Model
regrex.api.task.Task
regrex.api.training.TrainingResult
regrex.api.training.TrainingStageResult
regrex.models.model_zoo.list_models
regrex.api.attribution.contributions
regrex.api.attribution.ContributionScores
regrex.api.generation.GenerationResult
regrex.api.generation.GenerationCollection
regrex.data.storage.target_storage.TargetMetadata
regrex.api._config_context.set_config_dirs
-->

## Modules

| Module | Responsibility |
|--------|----------------|
| [Data](data.md) | Sequence containers, dataset stores, annotations, datamodules |
| [Models](models.md) | `BaseModel`, the model zoo, Enformer, DilatedCNN |
| [Training](training.md) | Metrics, schedulers, callbacks |
| [Evaluation](evaluation.md) | Manifests, predictors, metrics registry, reporting |
| [Generating](generating.md) | Sequence design and the design oracle |
| [Interpretation](interpretation.md) | Attribution, marginalization, embeddings |
| [Plotting](plotting.md) | Publication style and figure primitives |
| [Utils](utils.md) | Sequence encoding, padding geometry, tracks, logging |
