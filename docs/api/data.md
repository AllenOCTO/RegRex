# Data API

## Sequence containers

The container classes provide a uniform, read-only interface for feeding
encoded DNA into models during inference, interpretation, and generation.
See the [Sequence Containers guide](../guides/sequence-containers.md) for
usage patterns.

### Base interface

::: regrex.data.base
    options:
      show_source: true
      members_order: source

### SequenceData

::: regrex.data.sequence_data
    options:
      show_source: true
      members_order: source

### GenomicData

::: regrex.data.genomic_data
    options:
      show_source: true
      members_order: source

## DataModule

::: regrex.data.lightning_datamodule
    options:
      show_source: true
      members_order: source

## Dataset format

::: regrex.data.dataset
    options:
      show_source: true
      members_order: source

## Zarr dataset

::: regrex.data.zarr_dataset
    options:
      show_source: true
      members_order: source

## Zarr build

::: regrex.data.zarr_build
    options:
      show_source: true
      members_order: source

## Dataset builder

`DatasetBuilder` is a thin, config-driven Python facade over `zarr_build`'s
`build_from_cfg`: `python -m regrex.data.zarr_build` and `DatasetBuilder(...).run()`
delegate to the exact same build implementation.

For a single species, pass input paths directly; no Hydra or OmegaConf setup is required:

```python
from regrex.data.dataset_builder import DatasetBuilder

builder = DatasetBuilder.from_inputs(
  fasta="reference.fa",
  regions="regions.bed",
  tracks={
    "celltype_A": "celltype_A.bw",
    "celltype_B": "celltype_B.bw",
  },
  species="Homo_sapiens",
  output="outputs/dataset.zarr",
  sequence_length=1000,
  bin_size=100,
)

preview = builder.preview()
builder.save_config("outputs/preparation.yaml")
result = builder.run()
```

Paths accept strings or `pathlib.Path` objects. Track insertion order determines target
order. Omitting `bin_size` scores each original BED region as one target bin; setting it
scores the sequence window in bins of that width. Signal aggregation defaults to `mean`;
use `aggregation_method="sum"` for summed signal.

Construction validates basic arguments without reading input files. Inspect
`preview.compatibility` and `preview.non_serializable` before running; preview does not
check input-file existence or contents. Use a fresh output path for a new dataset.
`result.output_dir` points to the Zarr store and `result.provenance_path` to its provenance.
The generated configuration remains available as `builder.config`.

For presets, multiple species, or advanced preprocessing options, the existing
`DatasetBuilder.from_config(...)` and `DatasetBuilder(config)` APIs remain available.

This replaces `DataPreparationJob` and `DataPreparationResult` from
`regrex.data.preparation_job`. Update imports to `DatasetBuilder` and
`DatasetBuildResult` from `regrex.data.dataset_builder`; the old names are not aliases.

::: regrex.data.dataset_builder
    options:
      show_source: true
      members_order: source

## Sequence providers

::: regrex.data.sequences.SequenceProvider
    options:
      show_source: true

::: regrex.data.sequences.RandomSequenceProvider
    options:
      show_source: true

::: regrex.data.sequences.FileSequenceProvider
    options:
      show_source: true

::: regrex.data.sequences.YamlSequenceProvider
    options:
      show_source: true

::: regrex.data.sequences.GenomicRegionProvider
    options:
      show_source: true

## Orthology

::: regrex.data.orthology
    options:
      show_source: true
      members_order: source
