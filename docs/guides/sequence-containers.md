# Sequence Containers

!!! tip "TL;DR"
    Wrap your DNA strings or genomic coordinates in a container, then iterate
    one-hot batches straight into a model — no manual encoding, padding, or
    device juggling.

    ```python
    from regrex.data import SequenceData, GenomicData

    seqs = SequenceData.from_model(["ACGT...", "TTGCA..."], model=model)
    regions = GenomicData.from_model(df, genome_path="hg38.fa", model=model)

    for start, end, batch in seqs.iter_onehot_batches(batch_size=32):
        preds = model.forward_onehot(batch)
    ```

## Why containers?

Inference, interpretation, and generation pipelines all need the same things
from their inputs: integer encoding, padding to the model's `input_length`,
optional one-hot expansion, the right device, and per-sequence metadata.
Doing this by hand at every call site is repetitive and a frequent source of
shape/device bugs.

The [regrex.data](../api/data.md) package provides three classes
that centralise this logic:

| Class | Source of sequences | Typical use |
| --- | --- | --- |
| [`BaseSequenceData`](../api/reference/regrex.data.inputs.base.BaseSequenceData.md) | abstract | Type-hint for functions that accept either concrete container |
| [`SequenceData`](../api/reference/regrex.data.inputs.sequence_data.SequenceData.md) | raw DNA strings or pre-encoded integer tensors | Custom / synthetic / generated sequences |
| [`GenomicData`](../api/reference/regrex.data.inputs.genomic_data.GenomicData.md) | genomic coordinates + FASTA | Real genomic regions, single- or multi-genome |

All containers share a common, read-only interface — see
[Common interface](#common-interface) below.

```mermaid
graph LR
    A[DNA strings] --> S[SequenceData]
    B[Integer tensor] --> S
    C[chr:start-end<br/>+ FASTA] --> G[GenomicData]
    D[DataFrame of regions<br/>+ genome dict] --> G
    S --> I[BaseSequenceData<br/>interface]
    G --> I
    I --> M[Model<br/>forward_onehot]
    I --> X[Interpretation<br/>contribution_scores,<br/>extract_layer_embeddings]
```

## Quick start

### From DNA strings

```python
from regrex.data import SequenceData
from regrex.models import load_model

model = load_model("BG-human-dilatedCNN")

# Geometry is taken from the model (input_length, bin_size, device).
seqs = SequenceData.from_model(
    ["ACGTACGT" * 100, "TTGCAATG" * 80],
    model=model,
)

# Full padded one-hot tensor on the model's device.
x = seqs.prepare_onehot()              # (N, input_length, 4) float32
preds = model.forward_onehot(x)        # (N, output_bins, num_tracks)
```

### From genomic coordinates

```python
import pandas as pd
from regrex.data import GenomicData

regions = pd.DataFrame({
    "Coordinates": ["chr1:1000-2000", "chr2:5000-5500"],
})

gd = GenomicData.from_model(
    regions,
    genome_path="/data/genomes/hg38.fa",
    model=model,
    coord_column="Coordinates",
)

# Each region is centred within the model's input window and extended
# with flanking genomic context. Chromosome edges are respected.
preds = model.forward_onehot(gd.prepare_onehot())
```

### Multi-genome

When working across species or assemblies, pass a `genome_path` dict and an
`assembly_column`:

```python
df = pd.DataFrame({
    "Coordinates": ["chr1:1000-2000", "chr2:500-800"],
    "Species": ["hg38", "mm10"],
})

gd = GenomicData.from_model(
    df,
    genome_path={
        "hg38": "/data/genomes/hg38.fa",
        "mm10": "/data/genomes/mm10.fa",
    },
    model=model,
    assembly_column="Species",
)
```

Regions longer than `model.input_length` are centre-cropped; shorter regions are
extended with flanking genome, and windows at a chromosome end are shifted inside
the chromosome (see `window_start` in `metadata()`).

### Unfetchable rows raise

`GenomicData` never drops rows: `len(gd)`, `names` and row order always match
the regions you passed, so predictions stay aligned with your table. A row that
cannot be fetched makes construction raise `GenomicRegionError` (a `ValueError`
from `regrex.data.inputs.genomic_data`) that lists every failing row with its
position, index label, region and cause:

- assembly not in the `genome_path` dict;
- coordinates that do not parse, or an inverted/empty interval such as `chr1:20-10`;
- chromosome missing from the FASTA, or shorter than `input_length`;
- region starting at or beyond the chromosome end.

Rows are checked before any sequence is read, so a request with bad rows fails
fast and no partial container is built. A failed or short read of the FASTA
itself raises the same error for that row. Correct or remove the listed rows and
construct again.

The error's `failures` attribute holds the same rows as `(position, reason)`
pairs, positions counted from 0 over the rows you passed. If your workflow
records and removes bad rows under its own policy, catch the error, record the
rows it names, remove them by position and construct again. For the multi-genome
table above:

```python
import numpy as np

from regrex.data.inputs.genomic_data import GenomicData, GenomicRegionError
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)
genome_paths = {"hg38": "/data/genomes/hg38.fa", "mm10": "/data/genomes/mm10.fa"}

while True:
    try:
        gd = GenomicData.from_model(df, genome_path=genome_paths, model=model, assembly_column="Species")
        break
    except GenomicRegionError as exc:
        for _position, reason in exc.failures:
            logger.warning(reason)
        keep = np.ones(len(df), dtype=bool)
        keep[[position for position, _ in exc.failures]] = False
        df = df.iloc[keep]
```

Remove rows by position, as above, not by label: `df.drop(index=...)` removes
every row sharing a label, so duplicate labels would silently drop valid rows.
To check a table before a long run without reading any sequence, call
`unfetchable_rows(df, genome_paths, input_length=model.input_length, assembly_column="Species")`
from the same module; it returns the same pairs for every failure except a
failed or short FASTA read, which only the constructor can detect.

The validated-enhancer evaluation uses this pattern to report `fetch_failed` rows.
Earlier releases skipped such rows with a warning and returned a shorter
container; code that compared `len(gd)` with the input length to detect
drops can remove that check.

## Common interface

Both `SequenceData` and `GenomicData` expose the same read-only API
inherited from [`BaseSequenceData`](../api/reference/regrex.data.inputs.base.BaseSequenceData.md).
Type-hint against the base class so functions accept either container.

### Encoded views

| Property / method | Shape | Notes |
| --- | --- | --- |
| `integer_encoded` | `(N, L)` `int64` | Source of truth. Padding positions hold `PADDING_INDEX` (`-1`). |
| `one_hot` | `(N, L, 4)` `float32` | Recomputed on every access. Don't cache it yourself — see below. |
| `padding_mask` | `(N, L)` `bool` | `True` at padding positions. |
| `prepare_onehot(requires_grad=False)` | `(N, L, 4)` `float32` | Padded to `input_length`, moved to `model_device`. Optionally enables autograd. |
| `iter_onehot_batches(batch_size, desc=None, requires_grad=False)` | yields `(start, end, batch)` | Memory-bounded; never materialises the full tensor on GPU. |

`L` always equals `input_length` after construction — sequences shorter than
`input_length` are centre-padded with `PADDING_INDEX` (`-1`); sequences longer than
`input_length` are centre-cropped.

### Geometry & device

`input_length`, `bin_size`, and `model_device` are cached at construction.
Use `from_model(...)` to inherit them automatically, or pass them explicitly:

```python
SequenceData(["ACGT..."], input_length=2114, bin_size=1, device="cuda")
```

Verify that a container is compatible with a given model before forwarding
batches:

```python
seqs.assert_compatible_with(model)   # raises ValueError on mismatch
```

This catches the most common silent bug — feeding sequences encoded for one
model into another with a different `input_length`, `bin_size`, or device.

### Metadata

| Property / method | Returns |
| --- | --- |
| `metadata_df` | The optional per-sequence `pandas.DataFrame` (one row per sequence). |
| `names` | The DataFrame index as a list of strings, or `None`. |
| `original_lengths` | List of pre-padding sequence lengths in bp. |
| `metadata()` | List of per-sequence dicts. `GenomicData` includes `chrom`, `start`, `end`, `window_start`, `window_end`, `left_pad`, `right_pad`, `original_length`, `target_length` plus any extra columns you supplied. `window_start`/`window_end` are the fetched window's genomic coordinates (shifted inside the chromosome at its ends); `left_pad`/`right_pad` count the flanking genomic bases before and after the region inside that window. |

User columns whose names collide with reserved metadata keys are skipped
with a warning; rename them in your input DataFrame to keep them.

### Slicing

Containers are immutable. Use `__getitem__` to derive a new instance — this
preserves padding, metadata alignment, and the model binding:

```python
first_ten = seqs[:10]
top_hits  = seqs[corr_series.values > 0.5]   # boolean mask
picked    = seqs[[3, 7, 12]]                 # explicit indices
```

`GenomicData` slicing reuses the already-fetched integer tensor and never
re-opens the FASTA.

## Memory-bounded inference

Use `iter_onehot_batches` whenever the full one-hot tensor would not fit on
GPU. Each yielded batch is taken from the CPU integer tensor, transferred,
one-hot encoded, and (if needed) padded to `input_length`:

```python
all_preds = []
with torch.no_grad():
    for start, end, batch in gd.iter_onehot_batches(batch_size=32, desc="Inference"):
        preds = model.forward_onehot(batch)            # batch already on device
        all_preds.append(preds.cpu())
predictions = torch.cat(all_preds, dim=0)
```

Pass `requires_grad=True` when computing saliency or integrated gradients —
each batch is then a detached clone with autograd enabled.

## Building from a pre-encoded tensor

When you already have an integer tensor (e.g. the output of a generator),
build a `SequenceData` directly to avoid a lossy round-trip through DNA
strings (which would clip `PADDING_INDEX` positions to `A`):

```python
SequenceData.from_integer_encoded_with_model(integer_encoded, model=model)
```

## Converting `GenomicData` to `SequenceData`

`GenomicData.to_sequence_data()` returns a `SequenceData` view backed by the
already-fetched tensor, with the genomic metadata preserved in
`metadata_df`. Useful when downstream code is typed specifically against
`SequenceData`.

## Cropping back to the original region

`GenomicData.crop_to_regions(crop_size, indices=None)` returns
`(start, end)` slices into the padded tensor that recover a fixed-size
window centred on each original region — useful for plotting contribution
scores over the input region instead of the full padded window.

## End-to-end examples

Complete worked examples live in the
[tutorials](https://github.com/AllenOCTO/RegRex/tree/main/tutorials):

- `tutorials/dilated_cnn/dilated_cnn_inference.py` — `SequenceData.from_model` driving
  batched inference of a brain-cell-type DilatedCNN over 1,000 held-out regions, with
  per-cell-type correlation analysis.
- `tutorials/interpretation/model_interpretation.py` — `SequenceData.from_model` over
  synthetic motif sequences, then layer-embedding extraction on Enformer.

To run them as notebooks:

```bash
uv sync --extra notebooks
uv run regrex-tutorials --output-dir tutorials/notebooks
uv run jupyter lab tutorials/notebooks/03_dilated_cnn/04_dilated_cnn_inference.ipynb
```

## See also

- [Data API](../api/data.md) — full reference for `BaseSequenceData`,
  `SequenceData`, `GenomicData`, sequence providers, and the Zarr stack.
- [Inference guide](inference.md) — model loading and prediction loops.
- [Data Preparation overview](data-preparation/overview.md) — building Zarr
  datasets used by `ZarrDataModule` for training.
