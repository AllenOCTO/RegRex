# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Saving a sequence table as a dataset store
#
# You have a table of regulatory sequences with measured activities, for example MPRA
# constructs or peak sequences with ATAC signal. Training in RegRex reads a persistent dataset
# store, so the table has to be saved once, in a defined row order, with its targets, splits
# and the padding geometry the loader needs. This tutorial shows the four ways to get there and
# what each one records. Everything is synthetic and runs on a CPU in under a minute.
#
# | You want to | Call | What is stored |
# | --- | --- | --- |
# | Save a table that is already exact (one length, uppercase `ACGTN`, canonical split values) | `dm.to_store(path, preparation="strict", ...)` | The rows as written; nothing cleaned, dropped, cropped or padded |
# | Save what the datamodule would train on | `dm.to_store(path, preparation="configured", ...)` | Cleaned rows, centre cropped/padded to `input_length`, with the fill marked in the geometry |
# | Change the table first (filter rows, append a promoter) | pandas, then either call above | The modified table is the declared source |
# | Keep a subset of an existing store | `data.select(...)` / `data.isel(...)` then `data.to_zarr(path)` | The selected rows and tracks with their existing metadata, nothing prepared again |
#
# A store holds the dataset. Batching, shuffling, `drop_last` and augmentation belong to the
# training loader and never change what is saved.

# %% [markdown]
# ## Setup
#
# A synthetic table of 16 constructs. Each row has a construct ID, a DNA sequence, a measured
# activity, a quality flag and a cross-validation partition. The sequences deliberately vary in
# length so that cropping and padding have something to do, one sequence carries a pasted
# space, one split value is sloppy and one activity is missing.

# %%
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import regrex
from regrex.data.loading.sequence_regression import SequenceRegressionDataModule
from regrex.data.preparation.splitters import ColumnSplitter

workdir = Path(tempfile.mkdtemp(prefix="regrex-table-export-"))
rng = np.random.default_rng(7)

INPUT_LENGTH = 48  # the model input length; a real lentiMPRA construct is 281 bp


def random_dna(length: int) -> str:
    return "".join(rng.choice(list("ACGT"), length))


lengths = [48, 48, 40, 56, 48, 41, 48, 48, 36, 48, 44, 60, 48, 48, 48, 48]
table = pd.DataFrame(
    {
        "construct_id": [f"c{i:03d}" for i in range(16)],
        "dna": [random_dna(n) for n in lengths],
        "activity": np.round(rng.normal(0.0, 1.5, 16), 3).astype(str),
        "quality": ["pass"] * 13 + ["fail"] * 3,
        "partition": ["train"] * 10 + ["val"] * 3 + ["test"] * 3,
    }
)
table["dna"] = table["dna"].str.slice(0, 20) + "N" + table["dna"].str.slice(21)  # one ambiguous base per construct
table.loc[2, "partition"] = "Train "  # a sloppy split value
table.loc[3, "dna"] = table.loc[3, "dna"][:30] + " " + table.loc[3, "dna"][30:]  # a pasted newline/space
table.loc[15, "activity"] = ""  # a construct without a measurement
table.to_csv(workdir / "constructs.tsv", sep="\t", index=False)
table.assign(length=table["dna"].str.len())

# %% [markdown]
# ## 1. Strict export of an already prepared table
#
# Strict export stores the table exactly as written, so it refuses anything the datamodule
# would have to change. Start from the rows that already are exactly `INPUT_LENGTH` bp with a
# canonical split value. The datamodule's constructor describes the table once; `to_store`
# takes only the destination and the export settings.

# %%
exact = table.loc[
    (table["dna"].str.len() == INPUT_LENGTH)
    & table["partition"].isin(["train", "val", "test"])
    & table["activity"].ne("")
]
exact.to_csv(workdir / "exact.tsv", sep="\t", index=False)

dm = SequenceRegressionDataModule(
    table_path=workdir / "exact.tsv",
    sequence_column="dna",
    target_columns=["activity"],
    input_length=INPUT_LENGTH,
    splitter=ColumnSplitter("partition"),
    species="Homo_sapiens",
    seed=42,
    batch_size=4,
)
report = dm.to_store(
    workdir / "exact.zarr",
    preparation="strict",
    id_column="construct_id",
    duplicate_sequence_policy="reject",
)
print(f"{report.n_rows} of {report.n_source_rows} rows, splits {dict(report.split_counts)}, tracks {report.track_ids}")

# %% [markdown]
# No `setup()` was needed and the datamodule is unchanged. Reopen the store with `regrex.Data`;
# the rows are in source order, identified by the supplied IDs, and every geometry count is
# zero because the sequences were stored intact.

# %%
data = regrex.Data(report.store_path).split(report.split_column)
data.sequences[["id", "partition", "source_row", "left_pad", "right_pad"]].head()

# %% [markdown]
# Hand the strict export the full table and it fails on the first row it would have to alter,
# naming the row, its file line and the column:

# %%
messy_dm = SequenceRegressionDataModule(
    table_path=workdir / "constructs.tsv",
    sequence_column="dna",
    target_columns=["activity"],
    input_length=INPUT_LENGTH,
    splitter=ColumnSplitter("partition"),
    species="Homo_sapiens",
    seed=42,
    batch_size=4,
)
try:
    messy_dm.to_store(workdir / "never.zarr", preparation="strict", duplicate_sequence_policy="reject")
except ValueError as error:
    print(error)

# %% [markdown]
# ## 2. Configured export: save the cleaning and the crop/pad
#
# `preparation="configured"` stores what `setup()` would serve for the same datamodule:
# whitespace is removed from sequences, target cells are trimmed, rows with a blank sequence
# or target are dropped, sequences are centre cropped or padded to `input_length` with `N`
# fill, and the tolerant `ColumnSplitter` matches `"Train "` as `train`. The report says what
# happened to the rows.

# %%
report = messy_dm.to_store(
    workdir / "constructs.zarr",
    preparation="configured",
    id_column="construct_id",
    duplicate_sequence_policy="allow",
)
print(f"{report.n_rows} of {report.n_source_rows} rows kept; dropped {dict(report.dropped_rows)}")
print(f"{report.padded_rows} padded, {report.cropped_rows} cropped, splits {dict(report.split_counts)}")

# %% [markdown]
# The stored geometry separates biological content from fill. `left_pad` and `right_pad`
# count the fill positions, and the loader turns them into `content_mask`. A padded position
# and an ambiguous base are both stored as `N`; only the mask tells them apart. Row `c008`
# (36 bp) is padded by 6 on each side; its own `N` at position 20 sits inside the content.

# %%
from regrex.utils.sequence_utils import content_mask_for_length

data = regrex.Data(report.store_path).split("partition")
geometry = data.sequences.set_index("id")[["partition", "partition_source", "source_row", "left_pad", "right_pad"]]
geometry.loc[["c002", "c003", "c008", "c011"]]

# %%
sequence = data.seq(["c008"], as_str=True)[0]
mask = content_mask_for_length(INPUT_LENGTH - 12, INPUT_LENGTH)  # 36 bp of content centred in 48
print(sequence)
print("".join("^" if content else "." for content in mask))
assert sequence[:6] == "N" * 6 and not mask[:6].any()  # fill: N with mask False
assert sequence[6 + 20] == "N" and mask[6 + 20]  # the construct's own ambiguous base: N with mask True

# %% [markdown]
# `partition` holds the resolved split and `partition_source` the text as written, so a
# normalized value is never presented as the original. The sequences annotation's provenance
# records the policy, the counts and the source table's fingerprint. It describes what this
# operation did; it does not keep the table itself.

# %%
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR

provenance = resolve(report.store_path, "Homo_sapiens", "sequences").dataset().attrs[PROVENANCE_ATTR]
{key: provenance[key] for key in ("rows", "sequence", "split")}

# %% [markdown]
# ## 3. Filter the table and append a promoter, then export
#
# Ordinary table edits happen before export, with pandas, and the edited table becomes the
# declared source. Here the failed constructs are dropped and a short synthetic promoter is
# appended to every sequence. Read the table with `dtype=str` so IDs with leading zeros survive.
# Because the promoter must survive, the declared length is the longest modified construct: no
# row is cropped, shorter rows are padded. (Cropping was demonstrated deliberately in section 2.)

# %%
PROMOTER = "ACGTACGT"  # illustrative; a real minimal promoter is longer

frame = pd.read_csv(workdir / "constructs.tsv", sep="\t", dtype=str, keep_default_na=False)
frame = frame.loc[frame["quality"].eq("pass")].copy()
frame["dna"] = frame["dna"].str.replace(r"\s+", "", regex=True) + PROMOTER
frame.to_csv(workdir / "selected-modified.tsv", sep="\t", index=False)

MODIFIED_LENGTH = int(frame["dna"].str.len().max())  # 60 bp construct + 8 bp promoter = 68
lengths_kept = sorted(int(n) for n in frame["dna"].str.len().unique())
print(f"{len(frame)} constructs kept; lengths {lengths_kept}; export at {MODIFIED_LENGTH} bp")

modified_dm = SequenceRegressionDataModule(
    table_path=workdir / "selected-modified.tsv",
    sequence_column="dna",
    target_columns=["activity"],
    input_length=MODIFIED_LENGTH,
    splitter=ColumnSplitter("partition"),
    species="Homo_sapiens",
    seed=42,
)
report = modified_dm.to_store(
    workdir / "modified.zarr",
    preparation="configured",
    id_column="construct_id",
    duplicate_sequence_policy="allow",
)
modified = regrex.Data(report.store_path)
print(f"{report.n_rows} rows; {report.padded_rows} padded, {report.cropped_rows} cropped")
assert report.cropped_rows == 0

# %% [markdown]
# The appended promoter is biological content: the crop/pad applies to the modified sequence
# as a whole, and the mask is `True` across it. Every row's stored content ends with the
# promoter. The activity column is still the label you supplied; appending a promoter does not
# recompute a measurement.

# %%
geometry = modified.sequences.set_index("id")[["left_pad", "right_pad"]]
for construct_id, sequence in zip(modified.sequences["id"], modified.seq(as_str=True), strict=True):
    left, right = (int(v) for v in geometry.loc[construct_id])
    content = sequence[left : len(sequence) - right]
    assert content.endswith(PROMOTER), (construct_id, content[-len(PROMOTER) :])
    if construct_id in ("c003", "c008", "c011"):  # a cropped-in-section-2 row, the shortest row, the longest row
        print(construct_id, sequence)
        print(" " * 5 + " " * left + "^" * len(content))

# %% [markdown]
# ## 4. Keep a subset of an existing store
#
# A `Data` view selects rows or tracks without copying anything. `to_zarr` persists the
# selection as a new store: the rows keep their IDs, annotations, split values and geometry
# in the view's order, and the source store is untouched. Nothing is prepared or split again.

# %%
validated = regrex.Data(workdir / "constructs.zarr").split("partition")
subset = validated.select(sequences=validated.sequences["partition"].ne("test"))
saved = subset.to_zarr(workdir / "train-val.zarr")

reopened = regrex.Data(workdir / "train-val.zarr").split("partition")
print(
    f"{len(reopened.sequences)} of {len(validated.sequences)} rows; split choice kept: {saved.config['split_config']}"
)
reopened.sequences[["id", "partition", "source_row", "left_pad", "right_pad"]].tail(3)

# %% [markdown]
# ## From store to batches
#
# Any of these stores feeds the stored loader through its replayable config. The batch is the
# first place batching exists: `content_mask` comes from the stored geometry, and the single
# scalar target bin is valid for every row.

# %%
from regrex.data.loading.lightning_datamodule import ZarrDataModule

loader = ZarrDataModule(**dict(reopened.config), batch_size=4, num_workers=0, pin_memory=False)
loader.setup("train")
batch = next(iter(loader.val_dataloader()))
{name: tuple(value.shape) for name, value in batch.items() if hasattr(value, "shape")}

# %%
batch["content_mask"].sum(dim=1)  # biological positions per row; 48 means no padding

# %% [markdown]
# ## Where to go next
#
# - [Supervised sequence tables](../../../guides/data-preparation/tables/) documents both
#   policies, the store layout and the recorded provenance.
# - `prepare_table_store` in `regrex.data.preparation.table_export` runs the same operation without a
#   Lightning datamodule, and the lentiMPRA recipe in `regrex.data.preparation.mpra_preparation` adds the
#   assay's defaults.
# - The store written above (`report.store_path`) is the dataset that training reads. Pass it as
#   `data.zarr_root=...` on the command line, or open it with `regrex.Data(store_path)` and hand that
#   `Data` to `regrex.experiments.Training`; see [Training](../../../guides/training/).
