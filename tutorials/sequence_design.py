# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: regrex
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Designing a sequence for one cell type
#
# You bring a piece of DNA and a cell type you want it to be active in. RegRex edits a
# bounded part of that sequence until a trained model predicts more signal in your cell
# type, under a budget you set.
#
# Two optimizers do that work, and choosing between them is one argument:
#
# ```python
# Generation(..., method="ledidi")     # fits a distribution over substitutions by gradient descent
# Generation(..., method="gradabeam")  # beam search over gradient-proposed mutations
# ```
#
# | | |
# |---|---|
# | **Needs** | a CPU, about three minutes, and one 25 MB public checkpoint download |
# | **Does not need** | a GPU, credentials, or any local data |
# | **You get** | ranked candidates, how many bases each changed, predictions before and after, and a run you can reopen |
#
# !!! warning "These are model predictions, not validated biology"
#     A designed sequence here is a hypothesis for the bench. Nothing on this page
#     measures activity, and a model that scores a sequence highly can still be wrong.

# %% [markdown]
# ## Setup
#
# The oracle is a public DilatedCNN trained on human basal-ganglia accessibility. It
# reads a 2,114 bp window and predicts 59 cell types, and both optimizers support it.
# The first call downloads the checkpoint into the RegRex model cache; later calls and
# later notebooks read the cache instead of the network.

# %%
import logging
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import regrex
from regrex.data.inputs.sequence_data import SequenceData
from regrex.experiments import Generation
from regrex.generating.evaluation import predict_designs
from regrex.plotting import plot_grouped_bars

logging.disable(logging.INFO)  # keep the output to the tables; warnings and errors stay visible

oracle = regrex.Model.from_checkpoint("AllenInstitute/BG-human-dilatedCNN")

print("weights:     ", oracle.config["checkpoint"]["reference"])
print("input window:", oracle.module.input_length, "bp")
print("cell types:  ", len(oracle.module.target_names))

# %% [markdown]
# ## 1. State the design problem
#
# A design starts from a **sequence container**, the same `SequenceData` the rest of
# RegRex takes, so designs have no separate input path. Substitute your own DNA for
# `SEQUENCE`. This one is an arbitrary 200 bp string with no biological history, which
# is the honest starting point for a sequence designed from scratch.

# %%
SEQUENCE = (
    "TTTCCTCATGCAATTCAAAACCATGTCCGTAATGTAGGCGAAATAGTAAACCATTTTACG"
    "GAGGATACCAAATTCCTCCTTATTCAGGACCTAACCTGAGGTAAACCAGGTCTCTCCGCC"
    "CCCTTATAAAAGCTGTTGCACCTAGCCAAGTTCAACGGCAGCTGCAATGGAAATAGGCAA"
    "TGACGGATATATATTAAAAA"
)
start = SequenceData.from_model([SEQUENCE], model=oracle.module)
start  # noqa: B018 - notebook display

# %% [markdown]
# Your 200 bp sits in the middle of the oracle's 2,114 bp window, and the rest of the
# window is **fill**, not your sequence. Fill is never editable: a design changes
# biological content only. Positions are stated in the oracle's window, so read where
# your insert landed rather than counting from the start of your string.

# %%
insert_start = int(start.content_mask[0].nonzero()[0])
EDITABLE = (insert_start + 40, insert_start + 159)  # inclusive; a 120 bp core of your sequence
print(f"insert at {insert_start}-{insert_start + len(SEQUENCE) - 1}, editable {EDITABLE[0]}-{EDITABLE[1]}")

# %% [markdown]
# Three things have to be said rather than inherited from a preset:
#
# - **`on_target`** — the cell types the design is *for*.
# - **`off_target`** — what competes with it. There is no default: with an objective
#   set, omitting it is an error, because a design silently scored against every other
#   cell type is a scientific choice nobody made. Name the competitors, or pass `"all"`
#   for every remaining cell type and `"none"` to keep them out of the objective.
# - **`max_edits`** — substitutions allowed against the sequence you handed in. Changing
#   one position repeatedly still counts once, and reverting it gives the edit back.
#   Both optimizers search inside this cap, so a strict budget returns candidates within
#   it rather than filtering a search that ignored it. Ledidi's returned samples are not
#   guaranteed to be the best candidates seen during optimization.
#
# Everything here is shared by both methods, so the comparison that follows changes the
# optimizer and nothing else.

# %%
TARGET = "STRd_D1_Matrix_MSN"  # dorsal-striatum D1 matrix medium spiny neurons
COMPETITORS = ["Astrocyte", "Microglia", "SN_SOX6_Dopa"]
MAX_EDITS = 40

workdir = Path(tempfile.mkdtemp(prefix="regrex-design-"))
design = {
    "model": oracle,
    "sequences": start,
    "on_target": [TARGET],
    "off_target": COMPETITORS,
    "objective": "composite_specificity",
    "design_window": EDITABLE,
    "max_edits": MAX_EDITS,
    "n_candidates": 4,
    "seed": 7,
    "device": "cpu",
    "record_fill_context": True,  # write the drawn flanks down, so predictions replay exactly
}

# %% [markdown]
# ## 2. Design it with Ledidi
#
# `max_iter` bounds the optimizer's own steps; `method_params` holds the settings that
# belong to this optimizer alone. Nothing has run yet — `Generation(...)` composes and
# validates the run, and `run()` executes it.
#
# Each run warns that your sequence is padded over most of the oracle's window. That is
# the warning working: the container pads to the model's geometry, and the run then
# replaces those padded flanks with its own seeded fill before predicting.

# %%
ledidi = Generation(
    **design,
    output_dir=workdir / "ledidi",
    method="ledidi",
    max_iter=20,
    method_params={"batch_size": 4, "early_stopping_iter": 20, "verbose": False},
).run()
ledidi.candidates[["candidate_id", "rank", "objective_loss", "edit_count", f"opt_{TARGET}"]]

# %% [markdown]
# Candidates come back ranked best first because an objective scored them, and each
# `opt_` column holds what the oracle predicted for that candidate during the run.
# `candidate_id` is built from the **draw**, not the rank, so re-ranking under a
# different comparison keeps every candidate's name.

# %% [markdown]
# ## 3. The same design with GrAdaBeam
#
# Keep the sequence, oracle, objective, window and budget fixed and change the method.
# GrAdaBeam searches over discrete mutations instead of fitting a distribution, so its
# settings are its own and `n_candidates` cannot exceed `beam_size`. One Ledidi step and
# one GrAdaBeam round are different units of work, so matching `max_iter` values would
# not be matching compute budgets and neither number ranks the two methods.

# %%
gradabeam = Generation(
    **design,
    output_dir=workdir / "gradabeam",
    method="gradabeam",
    max_iter=6,
    method_params={"beam_size": 4, "n_rollouts_per_root": 1, "max_rollout_len": 6},
).run()
gradabeam.candidates[["candidate_id", "rank", "objective_loss", "edit_count", f"opt_{TARGET}"]]

# %% [markdown]
# ## 4. Did the designs change anything?
#
# `predictions` is what the oracle said during the run; `predict()` runs it again now,
# which is the same thing only when the model and the context are. Because both runs
# recorded their fill, re-predicting replays the exact window the optimizer saw.
#
# The starting sequence is not a candidate of either run, so it is scored with
# `predict_designs`, the call `predict()` makes underneath, handed the same recorded
# window. That is what makes the three columns below comparable.

# %%
before = predict_designs(
    oracle.module,
    [SEQUENCE],
    fill_template=ledidi.fill_context()["oracle0"],
    target_names=ledidi.track_names,
)
comparison = pd.DataFrame(
    {
        "start": dict(zip(ledidi.track_names, before.reshape(-1).tolist(), strict=True)),
        "Ledidi": ledidi.predict(oracle).iloc[0],
        "GrAdaBeam": gradabeam.predict(oracle).iloc[0],
    }
).loc[[TARGET, *COMPETITORS]]
comparison  # noqa: B018 - notebook display

# %%
fig = plot_grouped_bars(
    comparison,
    ylabel="predicted accessibility",
    legend_title="sequence",
    title=f"{MAX_EDITS} substitutions at most, designed for {TARGET}",
    figsize=(6.5, 2.8),
)
plt.show()

# %% [markdown]
# Read it as a change, not as a verdict. Within the 40-substitution budget, both methods
# take the target cell type from essentially silent to clearly predicted. The competitors
# are a different story: they started high on this arbitrary sequence and neither method
# made them quiet, so what came out is an *active* sequence rather than a *specific* one. Specificity comes from weighting the objective towards suppression and
# giving the search more room, which the
# [generation guide](../../../guides/generation/) works through.
#
# The edits themselves are local, inside the window you opened:

# %%
window = slice(insert_start, insert_start + len(SEQUENCE))
print("start: ", ledidi.original[window][:60])
print("Ledidi:", ledidi.sequences[0][window][:60])

# %% [markdown]
# The contracts behind those tables, written as checks rather than as a promise. Each
# one fails loudly if the budget, the protected positions, the ranking, the predictions
# or the sequence you handed in stops holding:

# %%
for result in (ledidi, gradabeam):
    reference = result.original
    assert result.candidates["edit_count"].le(MAX_EDITS).all(), "a candidate spent more than the budget"
    assert result.candidates["ranking_loss"].is_monotonic_increasing, "candidates are not ranked best first"
    assert np.isfinite(result.predict(oracle).to_numpy()).all(), "a prediction is not finite"
    assert list(result.predict(oracle).columns) == list(result.track_names), "tracks are out of order"
    for candidate in result.sequences:
        assert len(candidate) == len(reference), "a candidate changed length"
        assert candidate[: EDITABLE[0]] == reference[: EDITABLE[0]], "a protected position changed"
        assert candidate[EDITABLE[1] + 1 :] == reference[EDITABLE[1] + 1 :], "a protected position changed"
        assert sum(a != b for a, b in zip(candidate, reference, strict=True)) <= MAX_EDITS
assert start.raw_sequences[0] == SEQUENCE, "designing mutated the container that was handed in"
assert ledidi.original[window] == SEQUENCE, "the run recorded a different starting sequence"

# %% [markdown]
# ## 5. Reopen a saved run
#
# Each run wrote its configuration beside its candidates, so reopening takes the path
# and nothing else: no model, no network, no notebook. This is what replaces
# reconstructing a design's settings from a directory name months later.

# %%
reopened = regrex.GenerationResult.open(workdir / "gradabeam")
print("same candidates:", reopened.candidates.equals(gradabeam.candidates))
print("designed for:   ", reopened.on_target)
print("against:        ", reopened.off_target)
print("edit budget:    ", reopened.config["max_edits"])
print("files:          ", sorted(p.name for p in (workdir / "gradabeam").iterdir()))

# %% [markdown]
# `sequences.fasta` and the per-rank `designed_sequence_*.txt` files are the ones to
# hand to a synthesis order; `candidates.csv` holds that run's candidate table at full
# precision, and `generation.yaml` holds every setting it ran under.
#
# `GenerationCollection` reads every run under one root and joins each run's settings
# onto its candidates, so two methods — or a whole afternoon of sweeps — are one table.

# %%
runs = regrex.GenerationCollection.open(workdir)
runs.candidates.sort_values("objective_loss")[
    ["method", "objective_loss", "edit_count", f"opt_{TARGET}", "config.seed"]
].head(6)

# %% [markdown]
# Comparing those losses is fair here because both runs used one oracle, one objective,
# one competitor set and one budget. Change any of those and the column stops being a
# ranking.

# %% [markdown]
# ## What to change for a real design
#
# - **Your sequence and your cell type.** Substitute `SEQUENCE`, `TARGET` and
#   `COMPETITORS`; `oracle.module.target_names` lists what this checkpoint predicts.
# - **A longer search.** `max_iter`, `n_candidates` and the budget are small here to keep
#   the page quick. The [generation guide](../../../guides/generation/) records runs of
#   several hundred Ledidi steps against all 58 competing cell types on a GPU.
# - **More than one seed.** Designing is stochastic. `seed=` is recorded in the run, and
#   separate `output_dir`s keep the records apart for `GenerationCollection` to collect.
# - **Interpretation.** `result.select(ids, model=oracle)` returns a `SequenceData` that
#   [contribution scores](../gradient_attribution/) take directly, which is how to ask
#   which edits the model is reacting to.
# - **The command line.** `regrex/generate.py` runs the same engine and writes the same
#   record, so `GenerationResult.open` reads runs launched either way.

# %%
logging.disable(logging.NOTSET)
