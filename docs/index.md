---
hide:
  - navigation
  - toc
---

<div class="regrex-hero" markdown="1">

<div class="regrex-hero-copy" markdown="1">

# RegRex

<p class="regrex-tagline">Regulatory regex.<br>Nature’s own regular expression.</p>

Learn how DNA sequence shapes regulatory activity. Train and compare models,
interpret their predictions, and design candidate enhancers for specific cell types.

[Get started](getting-started/installation.md){ .md-button .md-button--primary }
[Try a small example](#try-the-pipeline-on-your-computer){ .md-button }

</div>

![RegRex mascot: a green T. rex in a lab coat and sunglasses playing a DNA double helix like a guitar](assets/regrex-logo.png){ .regrex-mascot width="512" height="512" }

</div>

## Why RegRex?

**RegRex = regulatory regex.** A *regular expression* describes patterns in text;
RegRex explores patterns in regulatory DNA. Transcription factor binding motifs are
part of that story, alongside their sequence context and interactions. The name is
an analogy, not a claim that regulatory biology follows a simple text-matching rule.
Our T. rex brings the DNA guitar.

## What would you like to do?

<div class="feature-grid" markdown="1">

<div class="feature-card" markdown="1">

### Predict activity

Apply a sequence-to-function model to DNA sequences. Compare model predictions
with measurements, keeping track of the species, output bins, and target tracks.

[Prediction and evaluation guide](guides/evaluation.md)

</div>

<div class="feature-card" markdown="1">

### Interpret a model

Explore attribution scores, in silico mutations, motifs, and embeddings.
Ask which sequence features influence the model’s predictions.

[Inference and interpretation guide](guides/inference.md)

</div>

<div class="feature-card" markdown="1">

### Train or finetune

Fit a model to your sequence and measurement data, or adapt a pretrained model.
Keep training, validation, and test data separate.

[Training](guides/training.md) · [Finetuning](guides/finetuning.md)

</div>

<div class="feature-card" markdown="1">

### Compare models

Evaluate models on held-out data using explicit datasets, targets, and metrics.
Inspect where each model performs well and where it falls short.

[Evaluation guide](guides/evaluation.md)

</div>

<div class="feature-card" markdown="1">

### Design sequences

Use Ledidi to optimize candidate DNA sequences toward a model-based objective.
Predicted activity is a hypothesis; candidates still need experimental validation.

[Sequence design guide](guides/generation.md)

</div>

<div class="feature-card" markdown="1">

### Prepare your data

Bring sequence tables or genomic coordinates and measurements into a dataset store.
Preserve sequence identity, target annotations, and split information.

[Data preparation guide](guides/data-preparation/overview.md)

</div>

</div>

## Try the pipeline on your computer

!!! tip "Start small"
    After [installation](getting-started/installation.md), run this example from the
    repository directory. It uses a small, **untrained** DilatedCNN: no pretrained
    weights, external dataset, GPU, or W&B sign-in are needed for the run.
    This is a software demonstration, not a biologically meaningful enhancer design.

```bash
WANDB_MODE=disabled uv run python regrex/generate.py \
    generator=demo/ledidi \
    generation_objective@generator.generation_objective=composite_specificity \
    data=generate/random data.length=128 \
    name=generation_demo
```

The example optimizes a 128-base sequence, allowing edits only in its central
64 bases. It writes the original sequence, ranked candidate sequences, and a FASTA
file under `hydraruns/generation_demo/<date>/<time>/generated_sequences/`.
The toy target names (`cellA`, `cellB`, `cellC`) do not represent real cell types.

[Understand the demo and its outputs](guides/generation.md#verify-your-installation),
then explore [configuration and other workflows](getting-started/quick-start.md).

## Build on a shared model interface

RegRex supports **DilatedCNN, Enformer, Borzoi, and AlphaGenome** through a shared
model interface. Input lengths, output tracks, species, and resource requirements
differ between models; check the selected model before starting an analysis.

Use [Hydra configuration](getting-started/quick-start.md#configuration-system) for
reproducible CLI runs, explore the [Python API reference](api/index.md), or
[implement a model](contributing/development.md#adding-a-new-model).
The [Python API contracts](api/python-contracts.md) distinguish implemented behavior
from planned interfaces.

!!! warning "Beta: pin your version"
    APIs and configuration can change between versions. Pin a release or commit for
    reproducible analyses, and use the documentation version that matches your code.
