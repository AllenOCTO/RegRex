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

[Try it yourself!](#try-it-yourself){ .md-button .md-button--primary }
[Python quick start](getting-started/quick-start.md#python-api-from-dna-to-a-plot){ .md-button }
[Install & set up](getting-started/installation.md){ .md-button }

</div>

![RegRex mascot: a green T. rex in a lab coat and sunglasses playing a DNA double helix like a guitar](assets/regrex-logo.png){ .regrex-mascot width="512" height="512" }

</div>

## Try it yourself

**New to the Python API?** [List available models and go from real DNA to a plot](getting-started/quick-start.md#python-api-from-dna-to-a-plot)
with pretrained Enformer, HBE1 and ACTB sequences, and named K562/HepG2 tracks. The prediction example
requires a CUDA GPU and public downloads; listing models does not download weights.

Start from a biological question. The links below take you to worked tutorials
or a focused guide, with data and compute requirements stated up front.
[Browse all tutorials](tutorials/index.md) for the complete overview.

<div class="feature-grid" markdown="1">

<div class="feature-card" markdown="1">

### Benchmark models

<p class="workflow-status">Tutorial planned</p>

Compare models on the same held-out data, target tracks, and metrics.
We still need to train the benchmark models and write the worked tutorial.

The [evaluation guide](guides/evaluation.md) documents the existing machinery;
benchmark results and a ready-to-run comparison are not available yet.

</div>

<div class="feature-card" markdown="1">

### Train or finetune

Predict cell-type-specific accessibility or adapt pretrained weights to your data.

- [Train a DilatedCNN on human motor-cortex data](generated/tutorials/train_dilated_cnn_peak_regression.ipynb)
  — worked tutorial; requires the M1 dataset, a BF16-capable CUDA GPU, and W&B setup.
- [Explore Enformer training on human barnyard data](generated/tutorials/train_enformer.ipynb)
  — four batches demonstrate the API; requires a prepared dataset and BF16-capable CUDA GPU.
- [Finetune Enformer](guides/finetuning.md#enformer-finetuning)
  — configuration guide; bring your own prepared dataset and download pretrained weights.

</div>

<div class="feature-card" markdown="1">

### Design sequences

Use pretrained Enformer to design candidate sequences toward specified predicted
DNase activity in **HepG2** and **K562**. The example downloads model weights;
its candidates still need experimental validation.

[Follow the sequence-design guide](guides/generation.md#basic-usage)

</div>

<div class="feature-card" markdown="1">

### Prepare data

Turn human motor-cortex **10X Multiome** peaks and cell-type bigWig signals into a
training dataset. The tutorial uses Zemke et al. data and includes S3 download commands;
you need access to those files before running it.

[Build the M1 dataset](generated/tutorials/build_zarr_peak_regression.ipynb)

[Other input formats](guides/data-preparation/overview.md)

</div>

</div>

## More worked examples

### Learn reporter activity in HepG2

[Finetune AlphaGenome on lentiMPRA measurements](generated/tutorials/alphagenome_mpra_finetuning.ipynb).
This tutorial downloads public data and pretrained weights and requires a GPU.
Its default preview uses a bounded run; it does not reproduce the full-training metrics.

### Explain Enformer predictions

Use the real-data [Enformer promoter-attribution tutorial](generated/tutorials/gradient_attribution.ipynb)
to explain HBE1/ALB predictions for K562 and HepG2, then
[compare LDLR mutation effects with measured HepG2 MPRA results](generated/tutorials/attribution_validation_ldlr.ipynb).
Both need a CUDA GPU, pretrained weights, and the versioned tutorial inputs.
The promoter examples illustrate attribution; they do not establish held-out
model performance or experimentally prove the attributed mechanisms.

## Before you run

[Install & set up](getting-started/installation.md) to prepare your environment.
For W&B tracking, put your API key in your local `.env` file and select an account
or team that can write to the chosen project. W&B tracking is recommended; the
setup guide also explains how to opt out.

For the M1 workflow, **prepare the dataset first, then train the DilatedCNN**.
These are full data and training workflows, not short CPU demonstrations.
Use the [configuration quick start](getting-started/quick-start.md) when you need
to adapt an example to your model, data, or compute environment.

## Why RegRex?

**RegRex = regulatory regex.** A *regular expression* describes patterns in text;
RegRex explores patterns in regulatory DNA. Transcription factor binding motifs are
part of that story, alongside their sequence context and interactions. The name is
an analogy, not a claim that regulatory biology follows a simple text-matching rule.
Our T. rex brings the DNA guitar.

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
