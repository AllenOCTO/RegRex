# Python API contracts

`Data`, `Model`, `Task`, `TrainingResult`, `TrainingStageResult`, `TargetMetadata`, `ContributionScores`
and `contributions` are importable from `regrex`, alongside `set_config_dirs`;
`regrex.experiments.Training` runs training on the CLI's core path
([Training declaration and preview](#training-declaration-and-preview)). This page specifies their
behavior. `set_config_dirs` stores validated global defaults, which `Data(config=...)`, `Model` and
`Task` declarations consume.

Not implemented: `Data.load`, `Data.to_xarray` and `Data.describe` log and raise
`NotImplementedError`, as do `Training(two_stage=...)`, `Training(resume=...)` and two-stage
training setups.

Root API declarations and module exports (`evaluation`, `generating`, `hub`, `models`,
`training`, `utils`) import on access. Plain `import regrex` does not load the API
or model/data dependencies; accessing an API type or importing `regrex.api` may
load its dependencies. Import errors propagate rather than being hidden.
`dir(regrex)` lists the sorted public exports.

## Data, model and task

```text
set_config_dirs(config_dirs: Sequence[str | Path]) -> None
Data(path=None, *, config=None, config_dirs=<omitted>, **config_params)
Data.from_arrays(
    seq, targets, *, tracks, sequences, species, target_metadata,
    duplicate_sequence_policy="auto", sequence_roles=<omitted>, track_roles=<omitted>
) -> Data
Model(config, *, data=None, checkpoint=None, head=None, output_tracks=None, config_dirs=<omitted>, **config_params)
Model.from_checkpoint(path) -> Model
Model.from_module(module: BaseModel) -> Model
list_models() -> dict[str, str]
Task(config=None, *, config_dirs=<omitted>, **config_params)
Task.list(*, model=None, data=None, config_dirs=<omitted>) -> list[Task]
Task.from_yaml(path) -> Task
Task.to_yaml(path) -> Path
```

Paths accept `str` or `Path`; config arguments name Hydra groups. Data paths and
config names are alternatives. Discovery includes packaged groups and external
Hydra search paths. Model config names are **never checkpoint paths**. Config
parameters select/override existing pieces, not a parallel Python registry.
Unknown parameters must eventually fail with actionable suggestions.

`set_config_dirs` replaces the ordered global defaults for external configuration
directories. Each entry must be an existing local directory; relative paths resolve
against the working directory when the defaults are set, and later `cwd` changes do
not move them. `None`, a single path rather than a sequence, URIs and missing
directories fail with a logged error. The `Data`, `Model`, `Task` and
`regrex.experiments.Training` constructors, and `Task.list`, accept keyword-only
`config_dirs: Sequence[str | Path] | _Omitted = <omitted>`.
Omitting it snapshots the current global defaults for that declaration or
discovery call. An explicit sequence replaces those defaults, never appends to
them; `[]` selects packaged configs only. `None` is invalid, not another spelling
of omission. Later global changes do not alter existing declarations.
Captured directories are searched in order after the packaged configs, exactly
where Hydra places `hydra.searchpath`, so a packaged config wins a same-named
collision; the zoo index stays bundled-only. They are exported as
`hydra.searchpath` entries of the form `file://<absolute directory>`. The
path-based YAML factories restore recorded configuration and search directories, rather than reinterpreting an export using new global
defaults. The global setting and internal capture/composition are implemented;
`Data(config=...)`, `Model`, `Task`, `Task.list`, `Training` and the YAML factories use them, while the other
constructors do not. An explicit
capture and a `hydra.searchpath` specification in the same composition fail rather
than silently combining.

For `Model(checkpoint=...)`, a string resolves as a model zoo name, then a named
`checkpoint/` config, then an `s3://` URI (selected by its scheme), then a Hugging
Face repo, and finally a local path. Only a confirmed no-match advances to the next
source. A matching config that fails to compose, or an authorization, network,
download or checkpoint-loading error, surfaces with its original type rather than
silently falling back to another source. Resolution and loading happen for each run
([Model declarations](#model-declarations)).

Data opens metadata only. `from_arrays` accepts NumPy arrays or tensors: integer
DNA `(N, L)` and targets `(N, output_bins, C)`, optionally a mapping of named target
arrays. Each call supplies one `species` group. `tracks` and `sequences` are pandas
annotation tables. `tracks` must provide `track_id` values; persisted Data stores
also require a registered tracks annotation. Sequence row IDs are
always unique within a species. Construction does not require a split; training
composition requires one, either declared split columns or real coordinates, and no
fake coordinates are generated. `duplicate_sequence_policy` is
`"auto"`, `"allow"`, or `"reject"` (default: `"auto"`). In auto mode, equal DNA is
allowed only when every duplicate row has a complete real and distinct
`chromosome`/`start`/`end` coordinate tuple; coordinate-free and same-locus
duplicates are rejected. Short DNA sequences at distinct genomic loci can
legitimately match, which is why auto mode does not enforce blanket DNA
uniqueness. `"allow"` and `"reject"` explicitly override this rule. A persisted
store records and verifies the selected policy.
`target_metadata` is keyed by target array name (`"target"` for an unnamed array)
and requires `kind` as one of `counts`, `continuous`, `binary` or `categorical`;
categorical targets also require `class_order`. Scientific kind, class order and
species are declared inputs, never inferred from values. Stored Data may still
contain multiple species.

| Data surface | Target contract |
| --- | --- |
| `select(*, species=None, tracks=None, sequences=None)` | New `Data`; track/sequence IDs or boolean annotation Series |
| `isel(*, tracks=None, sequences=None)` | New `Data`; zero-based positions within the current view |
| `split(column)` | New `Data` choosing a declared split column; keeps every row and its assignment |
| `load()` | New in-memory `Data`, loading only the selected subset |
| `to_zarr(path)` | New persisted/exportable `Data`, **not** mutation of the source |
| `seq(ids=None, as_str=False)` | Integer array/tensor `(B, L)`, or `list[str]` |
| `target(tracks=None, sequences=None, array="target")` | Array/tensor `(B, output_bins, C)` |
| `to_xarray()` | Lazy `xarray.Dataset`, signal dimensions `sequence`, `bin`, `track` |
| `preview()` | Metadata/capability/exportability mapping, without reading values or building objects |
| `describe(*, num_workers=0)` | Reads all selected values in chunks for per-track statistics as a pandas table; zero means no worker processes |

Properties: `config`, `species`, `tracks`, `sequences`, `target_metadata`, `split_options`,
`input_length`, `stranded`, `has_target_mask`. Per-species access requires an
explicit species selection on multi-species data. `target_metadata` maps array names to
`kind`, derived `output_bins`, `num_tracks`, recorded `processing`, and categorical
`class_order`. Exposing recorded processing does not introduce a normalization strategy.
`stranded` is true when any selected track has strand `+` or `-`, and false for zero
selected tracks. `has_target_mask` reports a declared geometric capability, not a
scan for invalid or missing values.
Species and split options are tuples; tracks/sequences are pandas tables.
Selections/loading/persistence do not mutate the source. Views of in-memory Data
have no replayable `config`. Training streams data without requiring `load()`;
loading never generates new splits. Target masking and normalization are deferred.

### Stored Data access

`Data(path)` opens an existing RegRex Zarr store, or a directory containing exactly one,
from metadata only. Opening fails when a species has no registered tracks annotation, or
when that annotation's row count differs from the target's C tracks. Stored Data supports:

```python
data = Data("dataset.zarr")
data.species                          # ("human", "mouse")
human = data.select(species="human")  # new view; data is unchanged
human.tracks                          # verified pandas table with track_id
human.sequences                       # verified pandas table with id
human.split_options                   # ("chromosome", "fold")
human.input_length                    # L, excluding any stored shift flank
```

On a multi-species view, the per-species accessors fail until a species is selected.
Each view verifies an annotation on first access and returns a copy the caller owns;
views selected from it reuse the tables it has already verified.
`sequences` verification reads stored DNA rows in chunks to check their hashes, so the
first access scales with the dataset size.

Track and sequence selection and value reads also run, per species:

```python
view = human.select(tracks=["liver", "heart"], sequences=["seq_9", "seq_2"])
view.seq()                    # int64 (2, L), rows in requested order
view.seq(ids=["seq_2"], as_str=True)  # list[str]; N stays "N", padding is "."
view.target()                 # (2, output_bins, 2): every selected row x track
human.target(array="target__raw", tracks=["heart"])
folds = human.sequences["fold"] == "test"
test = human.select(sequences=folds)  # boolean Series aligned by row label
view.isel(sequences=[0])      # the first row of this view: seq_9
```

- `select` applies `species=` first, then narrows the current tracks/sequences; a
  selection never widens its source. IDs are `track_id` / sequence `id` values, kept in
  the requested order; unknown, out-of-view or repeated IDs fail.
- A boolean Series must be built from the current `tracks`/`sequences` table: its row
  labels (stored positions, kept through selection) must match exactly, in any order.
  Missing or extra labels, duplicate labels, missing values and non-boolean dtypes fail.
- `isel` selects by zero-based position within the current view, in the requested order:
  after the selection above, `isel(sequences=[0])` is `seq_9`, although its row label is 9.
  Positions must be unique integers in range; `select` never accepts positions.
- `seq` returns canonical integer DNA with any stored `shift_pad` flanks removed, so L
  equals `input_length`. Stored integer and one-hot DNA decode the same way, including
  N and padding. No crop, shift, reverse complement or augmentation is applied.
- `target` reads a stored array named `target` or `target__*`, which must have shape
  `(N, output_bins, C)` aligned with the annotations; axes are never remapped. A `target__*`
  array with a materialization record is checked against it, track order included, before
  reading; an array without a record is a named target and reads as stored.
- Empty selections keep the array rank with a zero-length axis. Returned arrays and
  tables belong to the caller.
- Before materializing values, `seq` and `target` compare their estimated array allocation
  with available memory, including detected cgroup limits. Sequence estimates include
  conversion temporaries and avoid double-counting native `int64` storage. If the estimate
  exceeds available memory, they raise `MemoryError` with guidance to select fewer rows or
  read in batches. This best-effort snapshot does not guarantee that a read will fit:
  concurrent allocations and additional library overhead can still exhaust memory.

Opening and species selection read no values. Sequence selection needs the verified
`sequences` table, so its first use scans stored DNA as above; track selection reads
only the tracks table. `seq` and `target` read only the selected rows and tracks.
`describe`, `load` and `to_xarray` raise `NotImplementedError`. `Data(path)` with `config_dirs`
or config parameters raises `TypeError`;
use [`Data(config=...)`](#configured-data-split-views-and-replay) instead.

#### Stored scientific metadata

Target kind and strand are declared by the data owner and never inferred from values,
names, filenames or `track_strand_pair`:

```python
from regrex.data.storage.annotation_access import add_annotation_variable
from regrex.data.storage.target_storage import publish_target_metadata

publish_target_metadata("dataset.zarr", "human", {"target": {"kind": "continuous"}})
add_annotation_variable("dataset.zarr", "human", "tracks", "strand", [".", "+", "-"],
                        description="Signal strand (. = unstranded)", role="strand")

human = Data("dataset.zarr").select(species="human", tracks=["liver"])
human.target_metadata  # {"target": {"kind": "continuous", "output_bins": ..., "num_tracks": 1}}
human.stranded         # False: the selected track is "."
human.has_target_mask  # True only when the sequences declare the four geometry variables
Data("dataset.zarr").preview()["species"]["mouse"]["undeclared"]  # e.g. ("stranded",)
```

- `publish_target_metadata(store, species, entries, *, replace=False)` validates entries
  with the in-memory `TargetMetadata` rules and writes them into the species-group attr
  `regrex_target_metadata` in one metadata write. Changing an existing declaration needs
  `replace=True`; a refused call leaves the store unchanged. Each derived `target__*`
  array needs its own entry, because a transform can change the kind. Counts and bins
  come from array shapes; `processing` comes only from the materialization registry and
  is omitted for the source `target`.
- Strand is a per-track tracks variable with role `strand` and values `+`, `-` or `.`; at
  most one such variable is allowed, and only on tracks.
- `has_target_mask` is true when the sequence annotation has `left_pad`, `right_pad`,
  `tgt_n_left_invalid` and `tgt_n_right_invalid`, so the loader emits `target_mask`. When
  false, no explicit geometric mask is provided. Incomplete sets fail at open with the
  loader's rules.
- Training supervises a stored value only when two facts agree: the assay validity
  `target_mask`, when the loader emits one, and the input support reduced from
  `content_mask` by the model's declared output geometry. A scalar model pools its
  input, so any content in the scored region (the whole window, or the measured interval when
  `target_coordinates` record one) supports its one prediction wherever the fill lies; a profile bin
  needs essentially all of its bases, including the single bin of a one-bin profile; a
  one-bin output without `ModelConstraints.output_geometry` is refused. An all-fill row
  stays out of the loss even when its value is marked valid, so an invalid (NaN) value there
  never reaches the target checks, while a NaN in a supervised bin stops the run. The logged
  `train__loss` and `val__loss` epoch means weight each batch by its supervised values (or
  windows, for a structure-aware loss), not by its row count. `DilatedCNN` refuses a row
  whose content lies only in the receptive-field margin it crops before pooling: the data
  rule would supervise it, but its prediction could not depend on the content. Training-time
  metrics apply the same mask: row-level metrics (scalar correlation, CCC, zero penalty,
  classification) drop rows with no supervised value, and per-sequence correlation ignores
  excluded bins, including invalid values stored there.
- Undeclared metadata still opens and previews: `preview()` reports `kind: None` or
  `stranded: None` and lists the field in `undeclared`. `target_metadata` and `stranded` raise
  `ValueError` naming the species, arrays and the declaring call. Invalid declarations
  (malformed attr, unknown key or kind, missing `class_order`, stale array name, misplaced
  or repeated strand role) fail at open; invalid strand values fail when the tracks
  annotation is verified.
- `preview()` spans every species in the view. It reads attrs, shapes and annotation
  variable names only, plus the verified tracks annotation when a strand role is
  declared; it never reads `seq`, `target`, `id` or sequence annotation values.
- Publishing requires one writer and no concurrent readers. There is no automatic
  backfill; existing stores stay undeclared until declared.

### Configured Data, split views and replay

`Data(config=name, **config_params)` composes the `data/<name>` preset under the captured
`config_dirs` and opens its store from metadata only. It takes the existing data-group keys:

| Key | Meaning |
| --- | --- |
| `zarr_root` | Store, or a directory containing exactly one; local paths resolve against the working directory when declared |
| `mode` | `single-species` or `multi-species` |
| `species` | One species name for `single-species`, or a list for `multi-species`; required |
| `split_config` | `{method: annotation, column: ...}`, `{method: chromosome, train_chroms/val_chroms/test_chroms: ...}`, or `null` for none |
| `selection` | Stored row positions recorded by `Data.config`; not written by hand |

Explicit parameters replace the preset's values as Python values, never as override
strings; omit one to keep the preset's value. `None` is accepted only for `split_config`
(no split). Any other key, in the preset or as a parameter, fails: batch size, workers,
augmentation and trainer settings belong to operations, and table datamodule presets are
not stored datasets. Missing `???` values, unknown species and invalid modes fail with the
parameter to pass. This includes `split_config: ???` and `selection: ???`: omitting these
fields is allowed, but mandatory placeholders require explicit replacements. Passing
`split_config=None` satisfies a mandatory split placeholder by declaring no split.

```python
from regrex import Data

data = Data(
    config="single_species",
    zarr_root="dataset.zarr",
    species="human",
    split_config={
        "method": "chromosome",
        "train_chroms": "auto",  # every chromosome not listed for val/test
        "val_chroms": ["chr8"],
        "test_chroms": ["chr9"],
    },
)
data.preview()["species"]["human"]["split"]
# {"method": "chromosome", "train_chroms": "auto", "val_chroms": ["chr8"], "test_chroms": ["chr9"]}
subset = data.isel(sequences=[9, 2]).select(tracks=["heart"])  # new view; data is unchanged
subset.config
# {"zarr_root": "/abs/dataset.zarr", "mode": "single-species", "species": "human",
#  "split_config": {"method": "chromosome", "train_chroms": "auto",
#                   "val_chroms": ["chr8"], "test_chroms": ["chr9"]},
#  "selection": {"zarr_root": "/abs/dataset.zarr", "species": "human",
#                "tracks": [4], "sequences": [9, 2]}}
```

??? note "Split by a sequences column instead"

    A store can also encode partitions as sequences columns with role `split`, such as
    `fold_0`, `fold_1`, each holding `train`/`val`/`test`/`unassigned` per row. Choose one
    by name on a single-species view:

    ```python
    from regrex import Data

    human = Data("dataset.zarr").select(species="human")
    human.split_options  # ("chromosome", "fold_0")
    fold = human.split("fold_0")  # new view; human is unchanged
    fold.preview()["species"]["human"]["split"]
    # {"method": "annotation", "column": "fold_0"}
    ```

    The config form is `split_config={"method": "annotation", "column": "fold_0"}`.
    Add a split column with `regrex.data.storage.annotation_access.add_split`.

- `split(column)` requires one selected species and a sequences column with role `split`
  (in `split_options`). A column's name never implies the role. It keeps every row with its
  `train`/`val`/`test`/`unassigned` assignment and generates nothing. Calling it on a view
  with a split chooses the new column in the new view. Later selections keep the split;
  selecting another species does not carry it. `split("chromosome")` fails: a chromosome
  partition needs explicit lists through `split_config`, and no lists are invented.
- `split`, `config` and `Data(config=...)` read metadata only: no `seq`, `target`, `id`
  chunks or annotation values. `preview` reads the same metadata plus, when a strand role is
  declared, the verified tracks annotation; it never reads sequences annotation values.
  Membership is read and checked where values
  are read: explicit `sequences` access keeps its verification, and the loader must verify
  split values and chromosome names before execution.
- `config` returns a new plain mapping in the data-group vocabulary. `selection` records the
  view's stored row positions in view order, so ID, boolean, reordered `isel` and chained
  selections replay exactly. An omitted axis selects all rows; `[]` selects none.
  `selection` repeats `zarr_root` and `species`, and replay fails if either no longer
  matches, so positions never bind to another store or species.
- Saved as `data/<name>.yaml` in a config directory, the mapping replays with
  `Data(config=name, config_dirs=[directory])` from any working directory. Local paths are
  absolute; URIs keep their scheme. Exported strings escape OmegaConf interpolation syntax,
  including in nested selections and splits, so literal `${...}` text and preceding
  backslashes survive YAML replay. Python parameters remain literal; use `preview()['path']`
  for the opened path rather than the escaped export. Replay does not detect a store rebuilt
  in place with different rows beyond range checks.
- In-memory Data supports `split` and `preview`, but `config` raises `ValueError` naming
  the persistence requirement; nothing is saved implicitly.

`ZarrDataModule`, `Training` and the training CLI honour `selection`. Selected target columns
are read directly from Zarr, not loaded in full and sliced afterwards. Track labels, model
output size and per-track transform parameters follow the view's track order.
For sequences, the loader computes the split, intersects it with the selected rows in view
order, then applies any specificity filter. Training rejects empty selections or a selection
with no training rows; an empty validation/test intersection is skipped by the loader.
With reverse-complement augmentation enabled, a selected stranded track must include its
partner; pairing indices are remapped to the selected track order. Published derived target
arrays must match the full source track order before selection is applied.

### In-memory Data

`Data.from_arrays(...)` writes caller-supplied arrays and tables to a dataset store held
in this process's memory, then reads it exactly like stored Data:

```python
data = Data.from_arrays(
    seq,                    # int (N, L): A=0, C=1, G=2, T=3, N=4, padding=-1
    {"target": activity, "target__class": labels},  # each (N, output_bins, C)
    tracks=track_table,     # C rows with track_id
    sequences=sequence_table,  # N rows with id; optional chromosome/start/end
    species="human",
    target_metadata={
        "target": {"kind": "continuous"},
        "target__class": {"kind": "categorical", "class_order": ["low", "high"]},
    },
)
view = data.select(tracks=["K562"], sequences=["enh_7", "enh_2"])
view.seq(as_str=True)         # the two supplied rows, in requested order
view.target(array="target__class")  # (2, output_bins, 1), values as supplied
view.target_metadata          # kind, class_order, output_bins, num_tracks = 1

folds = Data.from_arrays(
    seq, activity, tracks=track_table, sequences=sequence_table, species="human",
    target_metadata={"target": {"kind": "continuous"}},
    sequence_roles={"fold": "split"},   # values train/val/test/unassigned
    track_roles={"strand": "strand"},   # values +, - or .
)
folds.split_options           # ("chromosome", "fold") with coordinates, else ("fold",)
folds.stranded                # any selected track is + or -
```

- Every rule of the stored format applies, checked by the same code: canonical integer
  DNA `(N, L)`; a required `target` array plus optional `target__*` arrays, integer or
  float `(N, output_bins, C)` with a shared C; `track_id` / `id` IDs; int, float, bool or
  str table columns; complete, valid coordinates; and `duplicate_sequence_policy`.
  Nothing is reshaped, transposed or broadcast. `sequences` includes the per-row
  `seq_sha256` hash that publication adds.
- Inputs are copied into the store, so later changes to the caller's arrays, tables or
  metadata do not affect the Data. The DataFrame index is ignored; rows keep the supplied
  order. Supplied columns are described only as supplied.
- `sequence_roles` and `track_roles` are keyword-only `{column: role}` mappings, published
  as annotation roles with the stored role rules. Omitted means no roles; `None` raises
  `TypeError`. The ID column, coordinates and unknown columns cannot take a role. A column
  named `split` or `fold` stays a plain annotation unless declared. `split_options` and
  `stranded` then behave exactly as for stored Data.
- The loader-reserved geometry names `left_pad`, `right_pad`, `wide_left_pad`, `wide_right_pad`,
  `tgt_n_left_invalid` and `tgt_n_right_invalid` are rejected in `sequences`, so
  `has_target_mask` is `False`.
  `preview()` reports `source: "memory"` and `path: None`.
- `target_metadata` must describe exactly the supplied arrays. `class_order` is required
  for, and only accepted on, categorical targets. No one-hot or class-index meaning is
  attached to the values.
- Before writing, the input size is compared with available memory, as for reads.
- The store lives while any view of it exists. It is per process: pickling the Data, or
  sending it to a DataLoader worker started with `spawn`, raises `TypeError`.

Construction writes nothing to disk, generates no split and does not normalize targets.

### Model declarations

Model exposes `config`, `training_config`, `provenance`, `module`, `target_names`, `input_length`,
`input_length_fixed`, `bin_size`, `output_bins`, `output_geometry` (`scalar` or
`profile`) and `supported_heads`. Track names retain BaseModel's list or
species-to-list representation. There are three ways to get a Model:

| Call | Live module | `config` |
|---|---|---|
| `Model(config, ...)` | none until an experiment first uses it; then built once | the declaration |
| `Model.from_checkpoint(path)` | loaded now | `{"model": None, "checkpoint": {...}, "head": None, "output_tracks": None}` |
| `Model.from_module(module)` | the caller's module, borrowed | raises `ValueError` |

```python
data = Data("peaks_1024bp.zarr")                  # one species, 1024 bp, 19 tracks
model = Model("crested", data=data)
model.input_length, model.bin_size, model.output_bins   # (1024, 1, 1)
model.supported_heads                             # ("dilated_cnn", "dilated_cnn_logits")
Model("crested", data=data, input_length=2114)    # ValueError: conflicts with Data.input_length=1024
Model("crested").target_names                     # ValueError: filled from Data; pass data=
```

- **Declaring is offline.** A declaration composes the model and head configs under its
  captured `config_dirs` and checks explicit local paths. It never instantiates a
  model factory, loads weights or uses the network, and no property does either.
- **Data decides the length.** Single-species Data fills `input_length` and
  `target_names`; an explicit value that differs raises. `output_bins` stays the
  configured value. Multi-species Data raises: select one species first
  (`data.select(species="human")`); the CLI keeps multi-species training. Without
  Data, the configured values are defaults and Data-filled values raise with guidance.
- **Geometry rules are checked before anything is built,** in one `ValueError` listing
  every problem: the architecture's constraints (for example Enformer's
  `output_bins <= input_length // bin_size`, or DilatedCNN's receptive field, 1,021 bp
  with the packaged layers, from `BaseModel.geometry_constraints`), or, for a head at a
  cut point, the cut point's and the head's rules. A model whose factory declares no BaseModel return
  class gets no pre-build checks, only the checks after building, and cannot take a
  checkpoint (its architecture could not be checked). Data fills only parameters the
  config's target accepts; a config that loads saved weights raises `TypeError` with
  Data and takes its weights as `checkpoint=` on the architecture config instead.
- **Heads** name a `conf/head/` config or give one inline; they are sized from the
  Data, and `auto` bin counts resolve from its length and are recorded in
  `config["head"]`. `supported_heads` lists the head configs whose class accepts the
  architecture; an unsupported pairing raises with that list.
- **Checkpoints** are classified locally at declaration: zoo name, `checkpoint/`
  config, `s3://`, existing local file, or an unprobed Hugging Face repo ID (which
  may also name a local file; loading decides). A `Path` is always a local file and a
  mapping is an inline `conf/checkpoint/` loader descriptor needing `_target_`. Only
  geometry parameters are accepted with a checkpoint. A checkpoint's own length and
  saved tracks are known after loading; those properties raise until then.
  `input_length_fixed` is `True` when the checkpoint's length is kept or a live module
  fixes it, and `False` when Data supplies it.
- **`checkpoint_source`** chooses how a checkpoint string is read, with the same values
  as `load_model`: `"auto"` (the default order above), `"zoo"`, `"config"`, `"s3"`,
  `"huggingface"` or `"local"`. An explicit value reads the string as that source only
  and raises if it does not fit; `"local"` never contacts the Hub, so
  `Model("dilated_cnn", checkpoint="best.ckpt", checkpoint_source="local")` works
  offline. A `Path` accepts only `"auto"` or `"local"`, a mapping only `"auto"`, and
  `checkpoint_source` without a checkpoint raises `TypeError`.
- **A declaration is built once.** The first experiment that uses it builds the
  module under its seed: a config is instantiated, or a checkpoint is resolved and
  loaded, replaying the captured context and `checkpoint_source`, before a new head is
  attached. After attachment the module must match the Data: a kept checkpoint length
  must equal the Data length (adapting a checkpoint to a new length is not supported
  yet), a checkpoint used without a head must carry the Data tracks in order, and a
  checkpoint made for another architecture raises. A failed build leaves the
  declaration unbuilt. Hugging Face lookup failures keep their exception type and
  carry a note naming the reference, likely causes (wrong name, gated/private access,
  missing `HF_TOKEN`/`hf auth login`) and the `./` spelling for local files.
- **The Model owns its live module.** Once built, loaded or borrowed, every later use
  returns that same object with its exact current weights, whatever the seed: it is
  never rebuilt, reloaded, reseeded, copied or moved. Training updates that module, so
  independent folds or replicates need separate Models; separate declarations with the
  same seed build separate, equal modules. Properties then read the live module.
- `config` is `{"model", "checkpoint", "head", "output_tracks"}` with filled and resolved values:
  `model` records Data-filled values (with a checkpoint, the architecture config and
  explicit geometry only; `None` after `from_checkpoint`), `checkpoint` is
  `{"reference", "kind", "checkpoint_source"}` or `None`, and `head` is the head config
  or `None`, and `output_tracks` the requested output list or `None`. It describes the declaration or checkpoint, not later edits to the live
  module, so reading it does not prove the Model can be exported.
- **Output adaptation of a DilatedCNN checkpoint.** Two explicit, exclusive operations:

  ```python
  Model("dilated_cnn", checkpoint="best.ckpt", output_tracks=["C", "A"])  # keep learned outputs C then A
  Model("dilated_cnn", checkpoint="best.ckpt", head="dilated_cnn_logits", data=data)  # new raw-logit head
  ```

  `output_tracks` keeps learned outputs. It needs a checkpoint, takes an ordered list of distinct names,
  excludes `head`, and with `data=` must equal the Data's tracks (a selection is never inferred from Data).
  It copies the readout rows saved under those names (by name, not position or size), with their biases or
  none, and keeps the backbone and output activation. The activation must act on each output on its own
  (for example `Softplus`, `Sigmoid` or none); `Softmax`-like or per-output-parameter activations are
  rejected because selecting would change the kept outputs.

  `head=` creates new outputs for the Data's tracks under the build seed and keeps the backbone, including
  over an already-headed DilatedCNN checkpoint, whose saved readout is discarded. `dilated_cnn_logits`
  removes the output activation; another DilatedCNN head keeps the activation the checkpoint loaded with.

  Both apply once, when the Model is built: declaring reads no weights, and names are checked against the
  checkpoint then. Supported checkpoints are a `DilatedCNN` or a `DilatedCNNAdapter` over one, with a plain
  linear readout and saved, distinct track names; anything else fails. The result is a `DilatedCNNAdapter`.
  In a finetuning checkpoint or CLI config, a selection is recorded as `finetuning.output_tracks` next to
  `pretrained_model` (instead of `adapter`). Building from that config selects the same learned rows from the
  source checkpoint; reloading then replaces them with the saved weights, so `Model.from_checkpoint` returns
  the trained outputs, never the selection reapplied.
- `training_config` and `provenance` return the run config and provenance saved with a
  checkpoint, and are `None` when none was saved. Every checkpoint the training runner writes
  carries them (see `regrex.training.run_metadata`).

`Model.from_checkpoint(path, checkpoint_source="auto")` loads now, without another
training run, using the same resolver and loaders; each call loads another module,
returned in eval mode whichever loader built it. Resolution and loader errors
propagate without trying another source.

**Pretrained models.** `regrex.list_models()` returns `{name: description}` for every
published model the package knows, and `Model.from_checkpoint(name)` loads one by that
name. Each name selects a `conf/checkpoint/` config that knows the weights' format and
loader; a bare Hugging Face repo ID loads a Lightning `.ckpt` only, so third-party
weights such as Enformer's are reached by name, never by their repo ID.

```python
import regrex as rr

rr.list_models()                                   # {"enformer-pretrained": "...", ...}
model = rr.Model.from_checkpoint("enformer-pretrained")
outputs = model.module(sequences)                  # Enformer and Borzoi: {species: (B, output_bins, C)}
predictions = outputs["human"]                     # single-species models return the tensor directly
```

<!-- pretrained-models-table: tests/models/test_model_zoo.py checks these names against list_models() -->

| Name | Model | Weights | Access |
|---|---|---|---|
| `enformer-pretrained` | Enformer, official DeepMind weights | `EleutherAI/enformer-official-rough` | public |
| `borzoi-pretrained`, `borzoi-pretrained-1`, `borzoi-pretrained-2`, `borzoi-pretrained-3` | Borzoi replicates 0 to 3 (Calico) | `johahi/borzoi-replicate-{0,1,2,3}` | public |
| `alphagenome-pretrained` | AlphaGenome, all-folds weights | `gtca/alphagenome_pytorch` | public |
| `BG-human-enformer` | Enformer retrained on human basal ganglia | `AllenInstitute/BG-human-enformer` | `HF_TOKEN` with Allen Institute access |
| `BG-human-dilatedCNN`, `BG-macaque-dilatedCNN` | Dilated CNN, human and macaque basal ganglia | `AllenInstitute/BG-{human,macaque}-dilatedCNN` | public |
| `DeepBICCN`, `DeepBICCN2` | CREsted DeepBICCN ports, mouse cortex | `AllenInstitute/DeepBICCN{,2}` | `HF_TOKEN` until the public release |

<!-- end pretrained-models-table -->

Enformer carries human and mouse heads. A pretrained Borzoi carries only the heads
whose saved tensors its artifact holds, each verified on load: the `borzoi-pretrained*`
replicates are human-only (no trained mouse head), and `johahi/borzoi-replicate-0-mouse`
is mouse-only. Their `module(x)` returns a species dict keyed by those heads,
`forward_onehot(x, species=...)` selects one head, and consumers such as
`contributions` take `species=`; a species without a head raises. A load that cannot reach its weights raises the
Hub's or the wrapper's own `OSError` with a note naming the source and the likely
causes. An operating-system failure during a download, such as a full disk or an
unwritable cache directory, and any error from a config whose loader reads a local
file, propagate unchanged.
`Model.from_module(module)` **borrows** a live `BaseModel`: construction and preview
do not mutate, move, copy, detach or adapt it, or change its mode, gradients or
frozen parameters, but execution may train that same instance. The experiment seed
does not retroactively seed a caller's initialization. There is no Model `build`,
`fit`, `train`, checkpoint switching or generic attribute forwarding.

**Replay.** A Model can be exported only while a recipe reproduces its current
weights: an unbuilt declaration (its config; the run supplies the seed), a built
declaration (its config and the seed that built it) or a `from_checkpoint` Model (its
checkpoint reference), each while every parameter and persistent buffer still matches
what was built or loaded. Editing weights in place, replacing a parameter or changing a
buffer such as batch-norm statistics breaks replay until the weights are saved as a
checkpoint and loaded with `from_checkpoint`; a borrowed module never replays. The
check compares content digests taken at build/load time, so it does not depend on how
the edit was made; it never resets or saves the model. A `Training` whose Model cannot
replay lists the reason among its export blockers.

### Task declarations

Task exposes `loss`, `metrics`, `target_array`, `requires`, `preview()`,
`from_yaml(path) -> Task` and `to_yaml(path) -> Path`. A declaration stores composed
configuration and never imports or instantiates loss, metric or callback recipes;
lazy interpolations such as `${seed}` stay unresolved.
A component or `task` value may reference other config, as in `requires: ${requirements}`;
it must resolve within the task config and is type-checked through that reference.

```python
task = Task("peak_regression")                    # task/peak_regression.yaml
inline = Task(loss="mse", metrics="scalar_regression", target_array="target")
custom = Task("peak_regression", loss="poisson", callbacks={"visualize_tracks": None})
task.preview()  # {"config": {...}, "requires": {...}, "exportable": True}
```

A named task composes its `task/` config with the task-owned `loss`, `metrics` and
`callbacks` at the config root. `loss` and `metrics` take a config name from their
group or a recipe mapping that replaces the whole component; `loss` may also borrow
a live `torch.nn.Module`, kept by identity. `callbacks` maps names to a `callbacks`
config name, a recipe mapping, or `None` to disable that callback; unnamed task
callbacks are kept in order. `name`, `target_array` and `requires` set the `task`
node, as do extra keys declared by an external task config. Omitted parameters keep
the composed config. Explicit `None` for these parameters fails, and unknown
parameters fail with suggestions. Inline tasks must declare a loss and metrics.

Metrics accept only a config name or recipe mapping, never live metric objects,
collections or live objects nested in a mapping. Every run builds fresh metrics for
each phase and species so running totals cannot leak across train/validation phases,
species or experiments. Custom metric classes remain configurable through recipes.

`preview()` returns fresh copies of `config`, `requires` and `exportable`, and the
configuration properties return copies; mutating those copies or the caller's inputs
does not change the declaration. A borrowed live loss is the one exception: `task.loss`
and `preview()["config"]["loss"]` are that same module by identity, so changing it in
place changes the declared loss. Task never clones or detaches a live loss.
A task without `requires`, such as an inline task that does not pass it, raises
`LookupError` from `.requires` and reports `preview()["requires"]` as `None`: absence,
not an empty, permissive requirement set.

`to_yaml` writes the composed config plus the captured `hydra.searchpath`; it does
not create parent directories and fails before writing for a borrowed live loss.
`Task.from_yaml` restores that config and uses only the recorded search path, parsed
exactly as captured, never the current global defaults or working directory.

`Task.list()` returns a declaration for every `task/` config on its captured search
path, including nested configs such as `task/lab/custom.yaml` as `lab/custom`, and
raises rather than skipping a config that cannot be declared. `Task.list` is the sole
discovery/filter interface: no `compatible`, `describe`, `registry` or `register`.

#### Task requirements

Every bundled task declares `task.requires` in a closed grammar. All three sections
are required; a key omitted inside a section is unconstrained, and an unknown
section, key or value fails at declaration.

```yaml
# conf/task/sequence_classification.yaml (task node excerpt)
requires:
  data:                               # targets[task.target_array], per selected species
    target_kind: [categorical]        # any of: counts | continuous | binary | categorical
    output_bins: 1                    # exact, or {min: 2}
    num_tracks: {min: 2}              # lower bound on selected tracks
    class_axis: tracks                # class_order equals the selected track IDs, in order
  model:
    output: scalar                    # scalar | profile
  augment:
    reverse_complement:               # false forbids it; a mapping allows it for the listed
      stranded: false                 # strandedness, e.g. {stranded: [false, true]}
```

`class_axis` is valid only with `target_kind: [categorical]`.

| Task | `target_kind` | `output_bins` | Other data rules | Model | Reverse complement |
|---|---|---|---|---|---|
| `peak_regression` | continuous, counts | 1 | | scalar | unstranded only |
| `peak_regression_poisson` | counts, continuous | 1 | | scalar | unstranded only |
| `profile_regression`, `profile_regression_multinomial` | counts, continuous | ≥ 2 | | profile | unstranded or stranded |
| `mpra_regression` | continuous | 1 | | scalar | forbidden |
| `sequence_classification` | categorical | 1 | ≥ 2 tracks; class tracks in `class_order` | scalar | unstranded only |

`class_axis: tracks` means each class is one track holding one-hot targets, so a
class subset or reordering fails rather than silently remapping classes.

`Task.list(model=..., data=...)` keeps a task only if every rule on the supplied sides
passes. Each rule is `PASS`, `FAIL` (a known mismatch) or `UNKNOWN`, and both `FAIL`
and `UNKNOWN` exclude the task; each exclusion is logged with its reasons and fixes.
`UNKNOWN` distinguishes an undeclared fact (for example a target kind never declared
with `publish_target_metadata`) from one known only after loading a checkpoint.
Facts come from `Model` and `Data.preview()` metadata and the selected track IDs:
nothing is built, no weights are loaded and no sequence or target values are read.
A model-only query checks only model rules, a data-only query only data rules.
Model↔Data binding, augmentation and callbacks are checked when an operation binds
them, so a listed task is feasible, not proof that a run is executable.

Checks that need values run during execution, never at discovery: Poisson-family
losses need finite, non-negative targets. `PoissonNLLLoss(log_input=False)` and
`PoissonMultinomial` also need non-negative predictions; `PoissonNLLLoss` with
`log_input=True` (the PyTorch default) accepts negative log-rates. These obligations
follow the configured or borrowed loss, including subclasses of a borrowed loss; the bundled `poisson` preset uses
`log_input: false`. `counts` targets are integers. Classification targets are one-hot
rows containing only 0 or 1 with exactly one entry equal to 1, not soft-label
distributions. Before the first batch, the declared `class_order` must equal the
loaded training dataset's track axis, in order; this checks the declared order, not
whether classes were relabelled consistently before the store was written. A row whose
scalar bin is invalid in `target_mask` or, without one, in the content mask (an all-fill
window) is excluded: it reaches neither the loss nor the classification metrics, and its
target is not checked.

#### Typed recipes

`regrex.experiments` holds the typed recipes. `TrainingTask` is the same declaration
as `Task`, from `task/` presets or inline pieces. `InferenceTask` declares an
inference recipe from a `method/` preset whose bundled runner declares
`recipe.family: inference`; interpretation and other CLI methods in that group are
not inference recipes. Task-specific options belong on the recipe.

```python
import regrex.experiments as rexp

training_task = rexp.TrainingTask("peak_regression")
prediction_task = rexp.InferenceTask("predict")
embedding_task = rexp.InferenceTask("dilated_cnn_embeddings", pooling="mean")
rexp.InferenceTask.list()  # [InferenceTask('dilated_cnn_embeddings'), InferenceTask('predict')]
```

| Recipe | Output | Requirements |
|---|---|---|
| `predict` | the model's predictions per input sequence | none; measured targets are never read |
| `dilated_cnn_embeddings` | one embedding row per input sequence | a DilatedCNN: a config whose `_target_` is `create_dilated_cnn` or `DilatedCNN`, or a live module that is a `DilatedCNN` or subclass |

The `dilated_cnn_embeddings` representation is the DilatedCNN backbone output
immediately before its output head, not the output logits. `pooling="mean"` averages
it once over each sequence's biological content positions, as marked by the content
mask; other pooling values fail. Options of another recipe and the preset's `recipe`
metadata are rejected. An external preset may reuse a bundled runner (`name:
dilated_cnn_embeddings`) with other values; the bundled preset supplies omitted keys
and fixes the capability metadata, which no external preset may declare or change.
`InferenceTask.list`, `preview`, `requires`, `to_yaml` and `from_yaml` follow `Task`;
loading YAML of the other recipe family fails and names the right class.

Declaring an inference recipe runs nothing. These recipes have no CLI entry point:
`regrex-inference` and `regrex-interpret` reject `method=predict` and
`method=dilated_cnn_embeddings` before loading a model, and `regrex.experiments` has no
operation that binds them to a Model and Data.

## Training declaration and preview

`regrex.experiments.Training` runs single-stage training. It binds a `Model`,
`Data` and a `Task` into one run on the CLI's training configuration. It composes,
previews, exports YAML and runs on the same core path as `python -m regrex.train`
([Running](#running)).

```text
Training(
    *, model: Model, data: Data, task: Task | str,
    config=<omitted>, config_dirs=<omitted>, max_epochs=<omitted>, batch_size=<omitted>,
    learning_rate=<omitted>, num_workers=<omitted>, augment=<omitted>, seed=<omitted>,
    output_dir=<omitted>, freezing=<omitted>, overrides=(),
)
Training.from_yaml(path) -> Training
training.preview() -> Mapping[str, object]
training.to_yaml(path) -> Path
training.run() -> TrainingResult
```

`task` is a `Task`, a `TrainingTask` (the same declaration) or a `task/` preset name; all
compose the same run. `config`
names a `training/` setup. Omitted, it is `finetune` for a Model that starts from a
checkpoint (`Model(..., checkpoint=...)` or `Model.from_checkpoint`) and `default` for a
declaration without weights; preview records which. A borrowed `Model.from_module` gives no
weight origin, so it needs `config=` explicitly. These rules apply to the final config, after
overrides and when reading YAML: finetuning settings fail for a Model without weights, and
`two_stage.enabled` fails because staged execution is not implemented. `two_stage=` and `resume=` raise
`NotImplementedError`.

### Composition and precedence

Training composes the CLI's own primary config (`config_train` without weights,
`config_finetune` with them) under the captured `config_dirs`, so the run uses the same
defaults as `python -m regrex.train`. Values apply in increasing precedence:

| Source | Sets |
| --- | --- |
| Primary config and setup | `trainer`, `optimizer`, `scheduler`, setup callbacks, `learning_rate`, `finetuning.freezing`, `logger`, loading defaults (`datamodule`), default `seed` |
| Task | `loss`, `metrics`, `task`, task callbacks (a task callback replaces, or with `None` disables, a setup callback of the same name) |
| Model and Data | `model` and `finetuning.pretrained_model`/`adapter`/`output_tracks`; the Data view (`zarr_root`, `mode`, `species`, `split_config`, `selection`) and the task's `target_array` under `data` |
| Named arguments | `trainer.max_epochs`, `data.batch_size`, `learning_rate`, `data.num_workers`, `data.augmentations`, `seed`, `finetuning.freezing`; `output_dir` becomes `hydra.run.dir` |
| `overrides` | Hydra override strings: group overrides (`optimizer=adam`, `datamodule=scalar`) select presets; value overrides (`trainer.precision=32`) apply last |

An override of a value that a named argument also sets fails, as does an override of a value
the Model, Data or task owns (`model`, the Model's `finetuning` keys, the Data view, `task`,
`hydra`); change that input instead. The run trains with `optimizer.lr`, and Training reports
`learning_rate`, so `optimizer.lr` must be set and equal to it (normally `${learning_rate}`): an
`optimizer.lr` override fails, as does a config or YAML whose `optimizer.lr` is absent or differs
from `learning_rate`. Omitted arguments keep the configured value. `None` is a supplied null, valid only
for `max_epochs` (Lightning's default limit), `augment` (no augmentation) and `freezing`
(no freezing); elsewhere it fails. `augment` takes registered names or `{name: params}`
mappings; live `Augmentation` objects are not supported yet. `freezing` takes
`freeze_groups` or `unfreeze_groups` and applies only to a Model that starts from weights.
Without a split, the Data view records `split_config: null` instead of the loading preset's
split. An unset `name` becomes `<model>_<task>_<config hash>`, and an omitted `output_dir`
is `hydraruns/<name>` under the working directory at construction.

### Binding the Model to the Data

Training supports one species. Values an unbuilt declaration leaves to the Data, such as
`input_length` and `target_names` of `Model("dilated_cnn")`, are filled by the existing
Model declaration rules; explicit or fixed values must agree. Training never builds,
loads, copies, moves or changes the Model: it stays the object a run trains, and the bound
declaration is held separately for the runner. Every Model must then agree with the Data:

- `input_length` equals `Data.input_length`, and is at least the architecture's minimum: for
  `Model("dilated_cnn")` its receptive field, 1,021 bp with the packaged layers, derived from
  the configured layers (`BaseModel.geometry_constraints`) or the live module;
- `target_names` equal the selected track IDs **in order**; the same names in another order
  fail, because output channels are matched by position;
- `output_bins` equals the selected target array's bins.

A checkpoint declaration's saved values are known only after loading, so those checks are
`deferred`, not passed. The task's metadata requirements (target kind, geometry, class order
against the selected tracks, model output and reverse-complement augmentation) use the
same evaluator as `TrainingTask.list`, applied to the final config after overrides; a loss
override changes the execution checks too. Training also fails when the Data chooses no split, when the selected
rows have no train or no validation rows under that split, when it selects no sequences or
tracks, and when the task's `target_array` is a `target__*` array
without a materialization record: `Data.target` reads such arrays, but the training loader
needs the record for their track order. With a live module, `freezing` groups are
checked against its `freezing_structure`.

### Preview

`preview()` reads metadata only: no model is built, no weights are loaded, no sequence or
target values are read, nothing is seeded or created, and Hydra's global state is untouched.
The Data's track annotation is read for track IDs, and for a stored Data view its sequences
annotation's split column (or `chromosome`) for the selected rows' partitions, without the
sequence-hash verification. Its keys are:

| Key | Meaning |
| --- | --- |
| `config` | Composed config, resolved as the run resolves it (`${hydra:runtime.output_dir}` is `output_dir`); `???` is kept |
| `origins` | Where set values came from: setup choice, primary config, task, model, data, argument or override |
| `compatibility` | `status` and the checks, kept apart (below) |
| `components` | Model origin, liveness and bound values with sources; Data source, path, split, target array and metadata; task name |
| `exportable`, `export_blockers` | Whether `to_yaml` can replay the run, and every reason it cannot; reads a built or loaded Model's weights once to detect edits |
| `setup`, `seed`, `output_dir`, `stages` | Setup name, integer seed, absolute output path, and the single stage's epochs, learning rate and freezing |

`compatibility` lists `failures` (known incompatibilities), `missing` (undeclared metadata
or mandatory `???` config values), `deferred` (facts a checkpoint fixes when it loads),
`pending` (checks that need values or execution, such as count or one-hot targets, loader
support for selections, partitions of in-memory Data and freezing groups of an unbuilt Model) and
`passed`. `status` is `incompatible`, `incomplete` or `pending`; no status means training is
safe to start. A preview with deferred and pending checks is usable; it is not a run.

### Running

`run()` trains and validates the supplied Model in place with `regrex.train.fit`, the function
behind the CLI, and returns a `TrainingResult` with one stage, `train`:

1. A preview failure or missing declaration stops the run before anything is built.
2. An unbuilt declaration is built once from its Data-bound values under the run `seed`; a
   checkpoint, loaded or borrowed Model starts from its current weights. The built model is
   bound to the Data again, so checks deferred until loading run now.
3. Lightning fits with validation and writes checkpoints where the `model_checkpoint` callback
   points (`output_dir/checkpoints` unless overridden), which must hold none yet; nothing
   auto-resumes. Each run applies its own `freezing` to every parameter, on the API and the
   CLI alike, so a Model or checkpoint frozen by an earlier run trains fully under
   `freezing=None`. Frozen modules stay in eval mode, so their BatchNorm statistics stay fixed,
   while trainable modules train. A task's live loss is the object the run calls; its
   parameters and buffers are not saved in checkpoints, which reload without it.
4. Training draws its random stream from the run `seed` after the model exists, as the CLI
   does, so `to_yaml` replayed with `python -m regrex.train` repeats the same experiment.
5. The selected best checkpoint is restored into the Model, whose modules return to the
   train/eval modes and device they had. A run with no best checkpoint fails.

Every unmasked target must be finite (`targets.finite`), for any task. Execution checks from
preview's `pending` list are enforced too: target requirements (`targets.finite_nonnegative`,
`targets.integer_counts` for counts targets, `targets.one_hot`) on the supervised targets of
every training and validation batch, before it reaches the loss, an optimizer step or a
metric; `predictions.nonnegative` on every
forward pass; the declared `class_order` against the loaded training dataset's track axis
(`targets.class_order_labels`, re-read from the store at datamodule setup), train and
validation rows on the split whose track axis is the built model's `target_names` in order
(`binding.target_names`, re-evaluated on each loaded split), before the first batch; and
`freezing` groups when they are applied. A requirement the runner cannot check yet stops the run before it starts: a Data
`selection` and in-memory Data (`Data.from_arrays`).
So does a Model that attaches a `head=` to an untrained architecture, before the Model is
built or anything is written: train an architecture whose config emits the task's outputs
itself, or attach the head to a checkpoint. The caller's random generators, Lightning seed
variables and matmul precision are restored afterwards.

`result.model` is the supplied Model, holding the best checkpoint's weights and described by
that checkpoint from then on (its `config` names the file, as after `Model.from_checkpoint`),
so a later Training continuing from it exports and replays from the file; a borrowed
`Model.from_module` stays borrowed. `metrics` are the trainer's final logged values;
`artifacts` maps each written checkpoint, by its path within the checkpoint directory, to its path; `config` is
the resolved run config; `provenance` records package and git versions, seed, accelerator,
devices, precision, the Model, the Data path, species and digest, and the selected checkpoint;
every written checkpoint carries the same config and provenance
([Results, ownership and replay](#results-ownership-and-replay)). `load_model("best")`,
`load_model("last")` or `load_model(path)` loads a checkpoint as a new Model with
`Model.from_checkpoint`; for a borrowed `Model.from_module` it fails, since its checkpoints
record no architecture, while `result.model` still holds the best weights. A second run needs a
fresh Model, or this one deliberately continued, and a new `output_dir`; nothing auto-resumes,
including the W&B run. The composed setup's `logger` (W&B by default) and
trainer settings apply unchanged; pass `overrides` such as `"~logger"` or
`"trainer.accelerator=cpu"` to change them. The `visualize_tracks` and `correlation_heatmap`
callbacks log images to W&B; set them to `null` when running without it. `"~scheduler"` trains
at a constant learning rate on both the API and the CLI.

### Export and replay

`to_yaml(path)` writes the CLI's primary config: the composed config, `hydra.searchpath`
(the captured `config_dirs`), `hydra.run.dir` (the output directory) and `defaults` naming
the model config and any `checkpoint/` config reference. Those names must resolve on the
Training's `config_dirs` as they did on the Model's: a `checkpoint/` config that resolves
differently is written inline as the loader the Model resolved, and a model config that
does makes the Training unexportable. `python -m regrex.train
--config-dir <dir> --config-name <name>` composes it; that shows the CLI reads the same
configuration, not that execution matches. Strings from Python values, such as paths
containing `${...}`, are escaped and stay literal; interpolations from configs stay live.

| Model or Data | Exportable |
| --- | --- |
| Unbuilt declaration | Yes: model config and run `seed` |
| Built declaration, weights unchanged | Only when built under the run `seed` |
| Checkpoint declaration or `Model.from_checkpoint`, weights unchanged | Yes: the checkpoint reference (`model_zoo.load_model`, or the `checkpoint/` config) |
| Checkpoint declaration with `output_tracks` | Yes: the reference plus `finetuning.output_tracks`, which every build and reload reapplies to keep those learned outputs |
| Weights edited since they were built or loaded | No |
| `Model.from_module`, a task with a live loss, `Data.from_arrays` | No; preview still works |

Exportability compares the current weights with those built or loaded, so editing them after
construction makes `to_yaml` fail rather than describe weights the YAML cannot reproduce.
Training snapshots its composed config and input facts at construction: later changes to the
caller's mappings, Model or Data do not change it. `run()` fixes the export blockers before it
trains, so `to_yaml` afterwards still describes the run's inputs, not the trained weights.

`Training.from_yaml(path)` uses only the file's search path. It reopens the written Data
view from metadata, which must match, and declares the Model again, unbuilt; a checkpoint
loads at the run. Exporting it again writes the same file. Unsupported data loading for
`selection` and in-memory stores remains a `pending` runtime check.

The example below composes, exports and runs a small model on a temporary synthetic store,
on the CPU without W&B:

```python
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import zarr

import regrex as rr
import regrex.experiments as rexp
from regrex.data.storage.annotation_access import add_split, publish_frame
from regrex.data.storage.dataset_store import stamp_schema_version
from regrex.data.storage.target_storage import publish_target_metadata

# A stored dataset: 4 human sequences of 1,024 bp, 2 tracks with one scalar bin each.
root = Path(tempfile.mkdtemp())
store = root / "toy.zarr"
group = zarr.open_group(store, mode="w")
stamp_schema_version(group)
human = group.create_group("human")
rng = np.random.default_rng(0)
ids = [f"seq{i}" for i in range(4)]
human.create_array("seq", data=rng.integers(0, 4, size=(4, 1024), dtype=np.int8))
human.create_array("target", data=rng.random((4, 1, 2), dtype=np.float32))
human.create_array("id", shape=(4,), dtype=str)[:] = np.asarray(ids, dtype=object)
publish_frame(store, "human", "sequences", pd.DataFrame({"id": ids}), description="Toy rows.", produced_by="docs")
publish_frame(
    store, "human", "tracks", pd.DataFrame({"track_id": ["t0", "t1"]}), description="Toy tracks.", produced_by="docs"
)
publish_target_metadata(store, "human", {"target": {"kind": "continuous"}})
add_split(store, "human", "fold_0", ["train", "train", "val", "test"], description="Toy fold.")

data = rr.Data(store).select(species="human").split("fold_0")
training = rexp.Training(
    # A narrow DilatedCNN; input_length and target_names come from the Data.
    model=rr.Model("dilated_cnn", first_conv_filters=8, n_dil_layers=2, num_filters=8),
    data=data,
    task="peak_regression",
    max_epochs=5,
    batch_size=2,
    learning_rate=1e-4,
    seed=42,
    augment=[],
    output_dir=root / "run",
    # The plotting callbacks log images to W&B, so they are off with the logger.
    overrides=["~logger", "trainer.accelerator=cpu", "trainer.precision=32",
               "callbacks.visualize_tracks=null", "callbacks.correlation_heatmap=null"],
)
preview = training.preview()
preview["compatibility"]["status"]  # 'pending': execution checks remain
preview["components"]["model"]["values"]["input_length"]  # {'value': 1024, 'source': 'data', 'reason': None}
path = training.to_yaml(root / "toy_training.yaml")
assert rexp.Training.from_yaml(path).preview()["config"] == preview["config"]
result = training.run()  # trains, validates, and restores the best checkpoint into the Model
result.best_checkpoint.name  # e.g. 'epoch=00-val__loss=0.69.ckpt'
result.model.module.target_names  # ['t0', 't1']
```

## Results, ownership and replay

`TrainingResult` and `TrainingStageResult` are frozen, keyword-only records. Both require
`metrics`, `config`, `provenance`, `artifacts`. `TrainingStageResult.best_checkpoint`
and `TrainingStageResult.last_checkpoint` are nullable and default to `None`.
`TrainingResult` additionally requires `model`, a nonempty `stages` mapping from
stage names to `TrainingStageResult` in execution order, and a non-null `best_checkpoint`.
Its `last_checkpoint` is nullable and defaults to `None`. The overall metrics,
best checkpoint and last checkpoint must match the final named stage; inconsistent
records are rejected. Stage order is insertion order, not sorted name order.

`result.model` is the usable best `Model` selected from the **final stage**.
Run finalization captures terminal training state before restoring that selected
checkpoint. If no best checkpoint exists, selection fails clearly rather than
silently substituting final weights. Metrics are captured trainer values
(`float` or tensor), not implicit best-model re-evaluation or test results.
Overall config, provenance and artifacts describe the **whole execution** and
are not replaced by final-stage-only values. Config is complete/resolved;
provenance records actual execution, including versions, devices, data digests, live-object
identity and the checkpoint selected for the returned model. Artifacts map names
to actually written paths, not merely configured destinations or stale files.
Record construction performs no I/O and does not itself claim that an execution
occurred.

Records take shallow read-only copies of mappings, not deep immutable snapshots:
nested config values, metric tensors and models remain mutable.
Records compare by identity, not contents: a record equals itself, but a separate
record or deep copy compares unequal even when its contents match. This does not
change validation that overall metrics and checkpoint paths match the final stage.
Records are explicitly unhashable. Pickle, deepcopy and `dataclasses.asdict`
are supported for otherwise serializable payloads; the latter follows standard
dataclass behavior, deep-copying non-dict mapping objects rather than converting
them into plain dictionaries.
`load_model(checkpoint="best") -> Model` on either result explicitly selects
`"best"` or `"last"`, also accepting their recorded paths. Overall results resolve
these selections within the final stage, while a stage result resolves them
within its own stage. Unavailable selections must fail clearly. Eligibility of
other explicit paths is not specified by this contract. Loading materializes a model
without resuming optimizer/trainer state or mutating `result.model` or prior
loaded candidates. Loading delegates to the same checkpoint construction machinery as
`Model.from_checkpoint` (local files); a run of a borrowed `Model.from_module` fails here,
since its checkpoints record no architecture.

`result.model` is the supplied live Model, backed by the selected checkpoint and exportable
while its weights stay unchanged. A continuation `Training(model=result.model, ...)` replays
from that checkpoint, and running it trains that same Model further, so the earlier result's
`model` changes with it; use `result.load_model("best")` for an independent Model. A borrowed
module stays borrowed and non-exportable.
Config/checkpoint/store-backed components are exportable; unsaved array data and
borrowed live components are not, and YAML export
must name the blocking component. Provenance is not a promise of replayability.
Full-state training resume is separate from explicit model loading.

Every checkpoint the runner writes, on the API and the CLI alike, embeds under the
`regrex` key the **complete resolved run config** (the same configuration as
`result.config`) and a provenance block: package versions (regrex, torch, lightning), the
git commit and whether the tree was dirty, the seed, the accelerator, device count and
precision, and the data identity (store path, species and a `digest`). The digest is the
SHA-256 of the canonical JSON of the `data` node's identity keys (`zarr_root`, `mode`,
`species`, `split_config`, `selection`, `target_array`), so loader settings such as batch
size do not change it while a different split or selection does. API-written checkpoints
add what the run started from (`model` origin and description, `task`, compatibility
`results`). `Model.from_checkpoint` reads the block when it loads, and `result.model`
holds its best checkpoint's; both expose it through read-only properties
`Model.training_config -> Mapping[str, object] | None` and
`Model.provenance -> Mapping[str, object] | None`.
`Model.config` remains the model declaration, not the saved run configuration.
Each property is `None` for a declaration, a borrowed module and a checkpoint written
without the block; such checkpoints remain loadable, and experiments must receive any
missing configuration or provenance inputs explicitly. The block holds plain values only,
so checkpoints still load with `weights_only=True`.

## Contribution scores

### Ownership of shared contracts

Attribution owns input-type dispatch, explicit track selection, and output-bin reduction,
not storage or model capabilities. `Data` exposes sequence values, content masks, and row
IDs through `Data.sequence_inputs()`. Its reader and shared padding validation live in
`regrex.data.storage.sequence_inputs`, used by both the API and training loaders in
`regrex.data.loading`. The model layer adapts integer and differentiable one-hot forward calls to a
uniform mask-aware entry point, so consumers need not branch on model capabilities.
`BaseModel` owns species selection and generic track mapping/validation; configuration
utilities reuse the same mapping while retaining their fuzzy-matching policy.

This avoids duplicating storage rules in attribution or imposing new forward arguments
on every external model implementation. The attribution API still requires an explicit
choice for multi-track models; the core still supports summing tracks when requested.

`regrex.contributions(model, sequences, tracks=..., method=...)` explains a live `Model`
on a single-species `Data` view, an existing sequence container (`SequenceData`,
`GenomicData`, `VariantData`, used as is), DNA strings or integer-encoded
`(N, input_length)` sequences, and returns a frozen `ContributionScores` record. It only converts inputs; the
methods live in `regrex.interpretation.gradient.attribution`, which the
`method=contributions` CLI preset also uses.

```python
import regrex as rr

model = rr.Model.from_checkpoint("runs/bg/best.ckpt")
model.module.cuda()  # contributions run on the module's current device
peaks = rr.Data("bg.zarr").select(species="Homo_sapiens", sequences=["chr1_819607_821721"])

scores = rr.contributions(model, peaks, tracks=["Microglia", "Astrocyte"])  # expected IG
scores.scores.shape            # (1, 2, 2114, 4): hypothetical score per base
scores.observed                # the observed base's score, as a logo shows it
scores.completeness_residual   # (1, 2): integration error; raise num_steps if large
scores.plot("chr1_819607_821721", "Microglia", start=900, end=1100)

ism = rr.contributions(model, peaks, tracks="Microglia", method="ism", positions=(800, 1300))
```

| `method` | Scores | Options |
|---|---|---|
| `"integrated_gradients"` | `g_c - sum_d r_d g_d` averaged over baselines *r*; observed scores sum to `f(x) - mean f(r)` | `baseline_type` (`"dinucleotide_shuffle"`, `"shuffle"`, `"zeros"`), `gap_handling` (`"segment"`, `"join"`), `num_baselines`, `num_steps`, `seed` |
| `"saliency"` | input gradient; observed = gradient × input | none |
| `"ism"` | prediction change per substitution, mean-centred over the four bases | `positions` window |

All methods also take `batch_size`, `reduce_bins` and `bins` (an output-bin window); an
option of another method raises.
Attribution explains the same calculation as the prediction. A model that declares
`consumes_content_mask` (DilatedCNN) receives the input's content mask on every forward
pass: saliency, every integrated-gradients path point and endpoint, and every ISM reference
and mutant, so a baseline or mutation never turns content into fill. `Data` input takes the
values, mask, and row IDs from `Data.sequence_inputs()`, which shares the training loader's
padding contract (every base is content without padding metadata in an unflanked store);
a sequence container keeps its own `content_mask`.
Only A/C/G/T content positions are scored: N and fill are never mutated or moved along an
integrated-gradients path, and score zero. `tracks` takes names or indices and is required
unless the model has one track, so tracks are never summed silently.
Integrated gradients logs a warning naming each track whose median completeness residual
exceeds 10% of `f(x) - mean f(r)`. The default 25 steps suits DilatedCNN; long-input models
such as Enformer need 64 or more, depending on the track and sequence, so check the residual.
Each extra track costs integrated gradients one more backward pass per path point; extra
tracks are nearly free only for ISM.

Expected integrated gradients compares against dinucleotide-shuffled baselines by default:
they keep the sequence's dinucleotide composition, so CpG and other dinucleotide content does
not itself score as signal. A plain `"shuffle"` keeps only base composition. Both shuffles
move only scored positions; N, padding and fill are copied unchanged. A dinucleotide shuffle
samples uniformly among the strings with the same adjacent-pair counts and end bases.

`gap_handling` sets how N, padding and fill split the scored bases:

| `gap_handling` | Shuffled unit | Kept |
|---|---|---|
| `"segment"` (default) | each contiguous run of scored bases on its own | per run: base composition; for `"dinucleotide_shuffle"` also the run's end bases and pair counts, so every adjacent pair of the sequence, including pairs that touch a gap, keeps its count |
| `"join"` | the scored bases read in order as one sequence, written back to their positions | composition (and for `"dinucleotide_shuffle"` pair counts) of that joined sequence only; a base can move across a gap, so pairs next to a gap may change |

Under `"segment"`, a dinucleotide shuffle cannot change a run of three or fewer bases, so
references for sequences with many N or fill gaps move fewer positions. Baselines are a
function of the seed, the sequence and its scored positions; repeated valid references are accepted, including references
identical to the input for homopolymers and short runs. When more than half the scored
positions equal the input in every shuffled baseline, a warning reports the observed
fraction. That fraction describes the drawn references; it does not prove a position
cannot move.

### Migrating from earlier contribution scores

Contribution scores computed before this contract are not comparable with new ones;
recompute them.

| Before | Now |
|---|---|
| Integrated-gradients scores whose observed bases did not sum to the prediction change | Projected hypothetical scores; observed scores sum to `f(x) - mean f(r)` up to `completeness_residual` |
| `saliency_map` returned gradient × input | It returns the gradient; `observed_scores` gives gradient × input |
| `baseline_type="random"`, shuffling every position including padding | `"shuffle"` or `"dinucleotide_shuffle"` (default), holding N and padding fixed |
| Shuffles joined the A/C/G/T bases across interior N and fill | `gap_handling="segment"` (default) shuffles each run separately; `gap_handling="join"` keeps joining, with different draws for the same seed |
| `in_silico_mutagenesis` mutated N | N and padding are never mutated and score zero |
| CLI `mutagenesis` returned raw deltas, so logos were empty | Mean-centred deltas (`center_ism`) |

## Usage

A single-stage run end to end (see [Running](#running) for what `run()` checks and
restores):

```python
import regrex as rr
import regrex.experiments as rexp

data = rr.Data("crested.zarr").split("fold_0")
model = rr.Model("dilated_cnn", data=data)
training = rexp.Training(
    model=model, data=data, task="peak_regression", max_epochs=5,
    batch_size=32, learning_rate=1e-4, seed=7, output_dir="runs/crested_example",
)
description = training.preview()
yaml_path = training.to_yaml("configs/crested_example.yaml")  # replay: python -m regrex.train --config-dir configs --config-name crested_example
result = training.run()
best = result.model                       # the same Model, now holding and described by result.best_checkpoint
last_saved = result.load_model("last")    # a new Model from a written checkpoint
continued = rexp.Training(model=result.model, data=data, task="peak_regression", output_dir="runs/continued")
# continued.run() trains the same Model further (result.model changes with it); last_saved stays independent
from_file = rexp.Training(
    model=rr.Model.from_checkpoint(result.best_checkpoint), data=data, task="peak_regression", output_dir="runs/from_file",
)
```

`result.stages` holds the one `train` stage, because `Training` runs a single stage;
`result.stages["train"].load_model()` selects that stage's best checkpoint.

For small MPRA/classification inputs, build the Data in memory with
`Data.from_arrays(seq, targets, tracks=track_table, sequences=sequence_table,
species="human", target_metadata={"target": {"kind": "continuous"}})`.
Keep the new object returned by `.to_zarr(path)` for exportable use; the original
in-memory Data is unchanged.
