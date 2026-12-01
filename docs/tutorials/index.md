# Tutorials

!!! tip "Choose a starting point"
    For a first Python result, [list models and plot HBE1 and ACTB predictions](../generated/tutorials/api_quick_start.ipynb)
    with public pretrained Enformer weights (CUDA GPU required).
    For real-data training, [prepare the human motor-cortex dataset](../generated/tutorials/build_zarr_peak_regression.ipynb)
    and then [train a DilatedCNN](../generated/tutorials/train_dilated_cnn_peak_regression.ipynb).
    For a public reporter-assay dataset, start with [AlphaGenome on HepG2 lentiMPRA](../generated/tutorials/alphagenome_mpra_finetuning.ipynb).
    Check the data and GPU requirements below before running a notebook.

Each tutorial walks through a workflow with code you can inspect and adapt.
Start with [installation](../getting-started/installation.md), then
choose the question you want to explore. Tutorial pages state whether their code
was executed for the documentation build; source-only previews show code without
computed results.

## First prediction from Python

[From DNA to a plot](../generated/tutorials/api_quick_start.ipynb) lists registered models,
loads real HBE1 and ACTB sequences, and plots pretrained Enformer CAGE predictions for K562
and HepG2. **Requirements:** one CUDA GPU and public downloads; no training or W&B
login. The [compact quick start](../getting-started/quick-start.md#python-api-from-dna-to-a-plot)
shows the same code and both example figures.

## Work with real biological data

<div class="feature-grid" markdown="1">

<div class="feature-card" markdown="1">

### Predict accessibility in human motor cortex

Use human M1 10X Multiome data from Zemke et al. to connect DNA sequences with
cell-type-specific accessibility.

1. [Build the dataset](../generated/tutorials/build_zarr_peak_regression.ipynb)
   from a genome FASTA, peak coordinates, and per-cell-type bigWigs.
2. [Train a DilatedCNN](../generated/tutorials/train_dilated_cnn_peak_regression.ipynb)
   with chromosome splits, then inspect metrics and checkpoints.

**Requirements:** access to the tutorial's S3 files. Training needs the prepared
store, a BF16-capable CUDA GPU, and a writable W&B project. These are manual,
full-workflow tutorials; the training recipe runs for 100 epochs.

</div>

<div class="feature-card" markdown="1">

### Learn measured reporter activity in HepG2

[Finetune AlphaGenome on lentiMPRA](../generated/tutorials/alphagenome_mpra_finetuning.ipynb)
using a frozen-encoder probe followed by full finetuning, then compare predictions
with held-out reporter measurements.

**Requirements:** a GPU, public data downloads, and pretrained model weights.
The default preview uses a bounded run. Use full mode for comparison with the
reported full-training metrics; preview results are not a reproduction of them.

</div>

</div>

## Interpret real sequences

- [Explain Enformer predictions at a promoter](../generated/tutorials/gradient_attribution.ipynb)
  — inspect HBE1 predictions for K562, with an optional ALB example for HepG2.
  Attribution and motif overlap suggest hypotheses; they do not identify causal mechanisms.
- [Compare LDLR mutation effects with experiment](../generated/tutorials/attribution_validation_ldlr.ipynb)
  — compare predictions with measured HepG2 MPRA results, keeping the chosen-first
  analysis separate from the optional post-hoc check.

Both tutorials need a CUDA GPU, pretrained Enformer weights, and versioned inputs
from the tutorial S3 bucket. Check each notebook’s memory and download requirements.

## Find another workflow

- **Train Enformer:** [use the human barnyard training tutorial](../generated/tutorials/train_enformer.ipynb).
  It requires a prepared store and a BF16-capable CUDA GPU; four training batches
  teach the API, producing one optimizer step rather than a trained predictor.
- **Finetune Enformer:** follow the [Enformer finetuning guide](../guides/finetuning.md#enformer-finetuning)
  with your own prepared dataset. This is a configuration guide, not a bundled
  real-data training notebook.
- **Design candidate sequences:** the [sequence-design guide](../guides/generation.md#basic-usage)
  uses pretrained Enformer with named HepG2 and K562 prediction targets.
  Candidates still need experimental validation.
- **Benchmark models:** the benchmark models and worked tutorial are planned.
  The [evaluation guide](../guides/evaluation.md) documents the existing evaluation tools.

## Learn the APIs with synthetic examples

These examples teach interfaces and controlled comparisons. Synthetic sequences,
measurements, or models do not establish biological performance.

### Small CPU examples

- [Save a sequence table as a dataset store](../generated/tutorials/supervised_table_export.ipynb)
  — work through sequence/target tables, annotations, and export.
- [Finetune a DilatedCNN with a custom head](../generated/tutorials/dilated_cnn_finetuning.ipynb)
  — replace the output head and explore freezing with a small synthetic model and data.
- [Implement a new model](../generated/tutorials/implement_new_model.ipynb)
  — implement the shared model interface and check differentiable one-hot inputs.

- [Design sequences from Python](../generated/tutorials/sequence_design.ipynb)
  — run, reopen, and inspect a design workflow with a small random oracle. Its
  candidates teach the interface and have no biological meaning.

### GPU analysis examples

These tutorials are classified for GPU execution and may download pretrained weights.

- [Inference fill strategies](../generated/tutorials/inference_fill_strategies.ipynb)
  — compare how surrounding context changes a short sequence's prediction.
- [Genomic region visualization](../generated/tutorials/genomic_region_visualization.ipynb)
  — learn the plotting API with synthetic tracks.
- [Motif marginalization](../generated/tutorials/marginalization_analysis.ipynb)
  — explore motif and position effects on synthetic sequences.
- [Model interpretation](../generated/tutorials/model_interpretation.ipynb)
  — extract embeddings and compare dimensionality-reduction views of synthetic inputs.

## Share a model

[Push a model to Hugging Face Hub](../generated/tutorials/push_model_to_hub.ipynb)
shows a model-card preview and the upload workflow. Its preview uses a synthetic
checkpoint. Uploads require your own checkpoint, credentials, and a repository
you can write to; run the publishing steps deliberately. This tutorial is manual
because it writes to an external service.

## Tutorials with unavailable inputs

These sources remain available for reference, but are not ready to run from a
fresh checkout. Public replacements for their private inputs are still needed.

- [DilatedCNN inference](../generated/tutorials/dilated_cnn_inference.ipynb)
  requires the AnnData, genome FASTA, and checkpoint used by that workflow.
- [DilatedCNN classification finetuning](../generated/tutorials/dilated_cnn_classification_finetuning.ipynb)
  requires its benchmark table and starting checkpoint.
