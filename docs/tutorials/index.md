---
title: Tutorials
---

<div class="regrex-hero regrex-hero--section" markdown="1">

<div class="regrex-hero-copy" markdown="1">

# Tutorials

<p class="regrex-tagline">Runnable workflows.<br>Real data where it matters.</p>

Each tutorial is a complete workflow you can inspect, run and adapt. Every
entry states whether it works on real or synthetic data, and what it needs
before you start it.

[Start here](#start-here){ .md-button .md-button--primary }
[What each tutorial needs](#what-each-tutorial-needs){ .md-button }

</div>

![Professor Rex raises a hand beside two sample boxes, with one behind a striped barrier](../assets/rex-held-out-matched.png){ .regrex-mascot width="1254" height="1254" }

</div>

!!! tip "TL;DR"
    For a first result, run [Python quick start: from DNA to a plot](../generated/tutorials/api_quick_start.ipynb)
    (a CUDA GPU or about 6 GB of CPU memory, public downloads, no training).
    For real data, [build the peak-regression store](../generated/tutorials/build_zarr_peak_regression.ipynb)
    and then [train a DilatedCNN](../generated/tutorials/train_dilated_cnn_peak_regression.ipynb).
    Check [what each tutorial needs](#what-each-tutorial-needs) before you start one.

The sections below follow the navigation, so a tutorial sits where you would look for it: under the
model it uses, or under the task it teaches.

Install RegRex first — see [installation](../getting-started/installation.md).
Tutorial pages state whether their code was executed for this build; source-only
previews show code without computed results.

!!! note "Real data or synthetic"
    Tutorials on **real data** support biological conclusions, within the limits each
    one states. Tutorials on **synthetic** sequences, measurements, or models teach an
    interface and controlled comparisons only — their numbers and designs carry no
    biological meaning. Every entry below says which it is.

## Start here

[Python quick start: from DNA to a plot](../generated/tutorials/api_quick_start.ipynb)
lists registered models, loads real HBE1 and ACTB sequences, and plots pretrained
Enformer CAGE predictions for K562 and HepG2. **Real data.** Runs on a CUDA GPU or a CPU, with public
downloads; no training and no W&B login. The
[compact quick start](../getting-started/quick-start.md#python-api-from-dna-to-a-plot)
shows the same code with both example figures.

## Datasets

Prepare the stores the training tutorials read.

- [Building a peak-regression dataset store](../generated/tutorials/build_zarr_peak_regression.ipynb)
  — assemble human M1 10X Multiome data from Zemke et al. into a Zarr store from a
  genome FASTA, peak coordinates, and per-cell-type bigWigs. **Real data**, and the
  prerequisite for the DilatedCNN training tutorial.
- [Saving a sequence table as a dataset store](../generated/tutorials/supervised_table_export.ipynb)
  — work through sequence/target tables, annotations, and export. **Synthetic**, and
  the fastest way to learn the storage API.

## Dilated CNN

- [Training for peak regression](../generated/tutorials/train_dilated_cnn_peak_regression.ipynb)
  — bind the prepared M1 store to a `dilated_cnn` model, compose a training recipe with
  chromosome splits, then inspect metrics and checkpoints. **Real data.** Needs the
  store above, a BF16-capable CUDA GPU, and a writable W&B project; the recipe runs
  for 100 epochs.
- [Finetuning](../generated/tutorials/dilated_cnn_finetuning.ipynb)
  — replace the output head and explore freezing. **Synthetic**, CPU-sized.
- [Classification finetuning](../generated/tutorials/dilated_cnn_classification_finetuning.ipynb)
  — turn the pretrained accessibility model into a classifier of which cortical cell class
  (glutamatergic, GABAergic or non-neuronal) a validated enhancer targets. **Real data**,
  CPU-sized; downloads a public checkpoint and enhancer table.
- [Inference](../generated/tutorials/dilated_cnn_inference.ipynb)
  — run the pretrained basal ganglia model on 1,000 held-out regions, compare its
  predictions with measured accessibility in 59 cell types, and check whether it finds
  the cell type a region is specific to. **Real data.** CPU, about a minute, public
  downloads under 30 MB.

## Enformer

[Training from scratch](../generated/tutorials/train_enformer.ipynb) runs four training
batches against a human barnyard store to teach the API — one optimizer step, not a
trained predictor. **Real data.** Needs a prepared store, configured input/output paths,
a BF16-capable CUDA GPU, and network access for public pretrained weights. The
illustrative human/mouse CLI commands are documentation and are not executed.

To finetune Enformer on your own prepared dataset, follow the
[Enformer finetuning guide](../guides/finetuning.md#enformer-finetuning); it is a
configuration guide rather than a bundled notebook.

## AlphaGenome

[lentiMPRA finetuning](../generated/tutorials/alphagenome_mpra_finetuning.ipynb) learns
measured reporter activity in HepG2 by fine-tuning the pretrained encoder with a new
MPRA head, then compares predictions with held-out measurements. **Real data**, from a
public reporter assay, prepared and pinned in regrex-data. Needs a GPU, public downloads,
and pretrained weights. The
default preview is a bounded run; preview results do not reproduce the reported
full-training metrics.

## Custom model

[Implement a new model](../generated/tutorials/implement_new_model.ipynb) implements the
shared model interface and checks that differentiable one-hot inputs preserve gradients.
It then trains the model with `Training.run` to find a planted motif, checks held-out
predictions and attributions, and declares it in YAML for the command line.
**Synthetic**, about two minutes on a CPU. Start here before adding an architecture.

## Interpretation

Attribution and motif overlap suggest hypotheses; they do not establish causal
mechanisms.

- [Attribution at a promoter, by cell type](../generated/tutorials/gradient_attribution.ipynb)
  — explain Enformer predictions at HBE1 for K562, with an optional ALB example for
  HepG2. **Real data.**
- [Attribution against experiment: LDLR saturation mutagenesis](../generated/tutorials/attribution_validation_ldlr.ipynb)
  — compare predicted mutation effects with measured HepG2 MPRA results, keeping the
  chosen-first analysis separate from the optional post-hoc check. **Real data.**
- [Marginalization analysis](../generated/tutorials/marginalization_analysis.ipynb)
  — explore motif and position effects. **Synthetic.**
- [Predicting the effect of a single-base variant](../generated/tutorials/variant_effect_prediction.ipynb)
  — score SNPs from a VCF, a table or paired sequences with `regrex.score_variants`.
  **Synthetic.**
- [Variant effects against experiment: LDLR promoter substitutions](../generated/tutorials/variant_effect_ldlr.ipynb)
  — score 945 measured substitutions with Enformer and compare with the HepG2 MPRA.
  **Real data.**
- [Enhancer cell types across Enformer layers](../generated/tutorials/model_interpretation.ipynb)
  — probe every Enformer layer for the cell type that cortical enhancers label in mouse.
  **Real data.**

Attribution at a promoter, Attribution against experiment, Variant effects against
experiment, and Enhancer cell types across Enformer layers need a CUDA GPU, pretrained
Enformer weights, and versioned inputs from the tutorial S3 bucket. Marginalization
analysis also needs CUDA; Predicting the effect of a single-base variant runs on a CPU.
Check each notebook's memory and download requirements.

## Sequence design

[Designing a sequence for one cell type](../generated/tutorials/sequence_design.ipynb) edits
a sequence until the public basal ganglia Dilated CNN predicts more accessibility in D1
medium spiny neurons, compares the Ledidi and GrAdaBeam optimizers, and reopens the run.
**Real model, arbitrary starting sequence**, about three minutes on a CPU. For design
against Enformer with named HepG2 and K562 targets, see the
[generation guide](../guides/generation.md#basic-usage). Candidates from either route
still need experimental validation.

## Plotting

[Genomic region visualization](../generated/tutorials/genomic_region_visualization.ipynb)
teaches the plotting API — tracks, regions, and annotation overlays. **Synthetic** tracks.

## Inference and padding

[Inference fill strategies](../generated/tutorials/inference_fill_strategies.ipynb)
compares how the surrounding context you pad a short sequence with changes its
prediction. **Synthetic** sequences against pretrained weights.

## Hugging Face Hub

[Push a model to Hugging Face Hub](../generated/tutorials/push_model_to_hub.ipynb) shows
a model-card preview and the upload workflow, using a **synthetic** checkpoint. Real
uploads need your own checkpoint, credentials, and a repository you can write to; run
the publishing steps deliberately. It is a manual tutorial because it writes to an
external service.

## What each tutorial needs

"Manual" tutorials are complete workflows that are not executed during the
documentation build, because they need private data, long runs, or an external account.

| Tutorial | Runs on | Data | Notes |
| --- | --- | --- | --- |
| [Python quick start](../generated/tutorials/api_quick_start.ipynb) | GPU or CPU | Real | Public downloads only |
| [Building a peak-regression store](../generated/tutorials/build_zarr_peak_regression.ipynb) | Manual | Real | About 10 GB of public downloads |
| [Saving a sequence table](../generated/tutorials/supervised_table_export.ipynb) | CPU | Synthetic | |
| [DilatedCNN training](../generated/tutorials/train_dilated_cnn_peak_regression.ipynb) | Manual | Real | Prepared store, BF16 GPU, W&B |
| [DilatedCNN finetuning](../generated/tutorials/dilated_cnn_finetuning.ipynb) | CPU | Synthetic | |
| [DilatedCNN classification finetuning](../generated/tutorials/dilated_cnn_classification_finetuning.ipynb) | CPU | Real | Pretrained weights, S3 inputs |
| [DilatedCNN inference](../generated/tutorials/dilated_cnn_inference.ipynb) | CPU | Real | Public downloads only |
| [Enformer training](../generated/tutorials/train_enformer.ipynb) | Manual | Real | Prepared store, BF16 GPU |
| [AlphaGenome lentiMPRA finetuning](../generated/tutorials/alphagenome_mpra_finetuning.ipynb) | GPU | Real | Bounded preview by default |
| [Implement a new model](../generated/tutorials/implement_new_model.ipynb) | CPU | Synthetic | |
| [Attribution at a promoter](../generated/tutorials/gradient_attribution.ipynb) | GPU | Real | Pretrained weights, S3 inputs |
| [Attribution vs LDLR experiment](../generated/tutorials/attribution_validation_ldlr.ipynb) | GPU | Real | Pretrained weights, S3 inputs |
| [Marginalization analysis](../generated/tutorials/marginalization_analysis.ipynb) | GPU | Synthetic | |
| [Predicting a variant's effect](../generated/tutorials/variant_effect_prediction.ipynb) | CPU | Synthetic | Pretrained weights |
| [Variant effects vs LDLR experiment](../generated/tutorials/variant_effect_ldlr.ipynb) | GPU | Real | Pretrained weights, S3 inputs |
| [Enhancer cell types across Enformer layers](../generated/tutorials/model_interpretation.ipynb) | GPU | Real | Pretrained weights, S3 inputs |
| [Designing a sequence for one cell type](../generated/tutorials/sequence_design.ipynb) | CPU | Real model, arbitrary start sequence | |
| [Genomic region visualization](../generated/tutorials/genomic_region_visualization.ipynb) | GPU | Synthetic | |
| [Inference fill strategies](../generated/tutorials/inference_fill_strategies.ipynb) | GPU | Synthetic | |
| [Push a model to the Hub](../generated/tutorials/push_model_to_hub.ipynb) | Manual | Synthetic | Writes to an external service |

## Not yet covered

- **Benchmarking models:** the benchmark models and a worked tutorial are planned. The
  [evaluation guide](../guides/evaluation.md) documents the evaluation tools that exist
  today.
