---
title: Guides
---

<div class="regrex-hero regrex-hero--section" markdown="1">

<div class="regrex-hero-copy" markdown="1">

# Guides

<p class="regrex-tagline">From raw signal<br>to designed sequence.</p>

A guide explains one part of RegRex: what its entry point does, which options
matter, and how to read what comes back. They are arranged in the order a project
runs — prepare data, train, analyse, design — so you can read only the stage you
are on.

[Prepare a dataset](data-preparation/overview.md){ .md-button .md-button--primary }
[Train a model](training.md){ .md-button }

</div>

![Professor Rex holds a pointer and opens his other hand in a welcoming gesture](../assets/rex-guide-matched.png){ .regrex-mascot width="1254" height="1254" }

</div>

## The workflow

Each guide is tagged with how it drives RegRex: **API** from Python, **Hydra**
through configuration or a CLI entry point. Many guides carry both.

<div class="feature-grid" markdown="1">

<div class="feature-card" markdown="1">

### Prepare data

Turn FASTA, BED and bigWig files into a Zarr dataset, then open and split it.

- [Datasets](datasets.md){ .interface-tag } — the store layout, annotations, and splits
- [Data preparation](data-preparation/overview.md){ .interface-tag } — the conversion pipeline, with
  [single-species](data-preparation/single-species.md),
  [multi-species](data-preparation/multi-species.md),
  [published TFRecords](data-preparation/published-tfrecords.md) and
  [sequence tables](data-preparation/tables.md) routes
- [Sequence containers](sequence-containers.md){ .interface-tag } — feed DNA strings or coordinates
  into a *trained* model without encoding them by hand

</div>

<div class="feature-card" markdown="1">

### Train and finetune

Fit a model from scratch, or adapt pretrained weights to your tracks.

- [Training](training.md){ .interface-tag } — how `regrex/train.py` assembles a run from configuration
- [Finetuning](finetuning.md){ .interface-tag } — replace the output head and freeze layers for
  Enformer, Borzoi or AlphaGenome

Both take a prepared dataset. The [tutorials](../tutorials/index.md) run these end
to end on real data.

</div>

<div class="feature-card" markdown="1">

### Analyse predictions

Score sequences, explain them, and compare models on common ground.

- [Inference & interpretation](inference.md){ .interface-tag } — embeddings, attribution and
  variant effects, each its own entry point
- [Evaluation](evaluation.md){ .interface-tag } — benchmark checkpoints with the same metrics
  training computed
- [Validated enhancers](validated_enhancers.md){ .interface-tag } — score a manifest of measured
  enhancers against one or more models

</div>

<div class="feature-card" markdown="1">

### Design and share

Optimise sequences toward predicted activity, then publish what you trained.

- [Sequence generation](generation.md){ .interface-tag } — design candidates against a model's
  on- and off-target tracks
- [HuggingFace Hub](huggingface-hub.md){ .interface-tag } — load private models and push checkpoints

Designed candidates are hypotheses. They still need experimental validation.

</div>

</div>

## Guides, tutorials, and the API reference

| If you want | Go to |
| --- | --- |
| To understand an entry point and its configuration | A guide on this page |
| A runnable workflow with data and compute stated up front | [Tutorials](../tutorials/index.md) |
| The signature and docstring of one function or class | [API reference](../api/index.md) |
| To get RegRex running at all | [Installation](../getting-started/installation.md) and [quick start](../getting-started/quick-start.md) |
