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
# # Designing sequences from Python
#
# This tutorial runs one complete design journey with `regrex.experiments.Generation`:
#
# 1. **State the design problem** — which tracks the design is *for*, and what competes with it
# 2. **Run it** and look at the candidates
# 3. **Reopen** the run from disk, without the notebook that launched it
# 4. **Pick** candidates and hand them to the existing contribution-score tooling
# 5. **Read a whole sweep** back as one table
#
# The oracle here is a small, randomly initialised `DilatedCNN` defined inline, so the
# tutorial needs no checkpoint, no download and no GPU. **Its designs carry no
# biological meaning**: it exercises the real pipeline, not real enhancer design. Swap
# in `regrex.Model.from_checkpoint(...)` and the same calls design against a trained
# oracle.

# %% [markdown]
# ## Setup

# %%
import logging
import tempfile
from pathlib import Path

import torch

import regrex
from regrex.data.inputs.sequence_data import SequenceData
from regrex.experiments import Generation
from regrex.models.dilated_cnn import create_dilated_cnn

# Keep the worked example focused on its tables; warnings and errors remain visible.
logging.disable(logging.INFO)

TRACKS = ["cellA", "cellB", "cellC"]
LENGTH = 128

torch.manual_seed(0)
oracle = create_dilated_cnn(
    TRACKS,
    input_length=LENGTH,
    output_bins=1,
    first_conv_filters=16,
    first_conv_filter_size=7,
    first_conv_activation={"_target_": "torch.nn.GELU"},
    first_conv_normalization=None,
    first_conv_pool=None,
    first_conv_dropout=None,
    n_dil_layers=2,
    num_filters=16,
    filter_size=3,
    activation={"_target_": "torch.nn.ReLU"},
    normalization=None,
    dropout=None,
    output_activation={"_target_": "torch.nn.Softplus"},
    dense_bias=True,
)
workdir = Path(tempfile.mkdtemp(prefix="regrex-design-"))
print(f"Oracle predicts {TRACKS} over {LENGTH} bp; writing runs under {workdir}")

# %% [markdown]
# ## 1. State the design problem
#
# Generation starts from a **sequence container** — the same `SequenceData` the rest of
# RegRex takes — so there is no second input path for designs. The container owns
# encoding, padding and cropping to the oracle's geometry.

# %%
start = SequenceData.from_model(["ACGT" * (LENGTH // 4)], model=oracle)
start  # noqa: B018 - notebook display

# %% [markdown]
# Two things have to be said rather than inherited from a preset:
#
# - **`on_target`** — the tracks the design is *for*.
# - **`off_target`** — what competes with it. There is no default: with an objective
#   set, omitting it is an error, because a design silently scored against every other
#   track the oracle predicts is a scientific choice nobody made. `"all"` means every
#   other track competes; `"none"` keeps them out of the objective entirely. You may
#   also write the competing tracks out in full, and the value is checked against what
#   the oracle actually predicts rather than trusted.
#
# A preset would otherwise decide this silently, and "which tracks did this design
# trade against?" is not a question to answer by reading a YAML file months later.

# %%
design = Generation(
    model=oracle,
    sequences=start,
    on_target=["cellA"],
    off_target="all",
    objective="composite_specificity",
    design_window=(32, 95),  # inclusive; everything outside is frozen
    max_edit_fraction=0.5,  # at most half the design may change
    n_candidates=8,
    seed=0,
    output_dir=workdir / "design-a",
    method="ledidi",
    device="cpu",
    max_iter=200,
    overrides=[
        "generator.method_params.early_stopping_iter=25",
        "generator.method_params.batch_size=4",
        "generator.method_params.lr=0.5",
        "generator.method_params.input_loss=l1",
        "generator.method_params.output_loss=poisson",
        "generator.method_params.verbose=false",
    ],
)

# %% [markdown]
# `preview()` composes and validates the run and builds nothing: no optimization
# starts, no directory is created. An unknown track name, an unknown preset, a window
# outside the sequence or an edit fraction outside `[0, 1]` fails *here*, not an hour
# into an optimization.

# %%
preview = design.preview()
print("on target: ", preview["generation"]["on_target"])
print("sparsity:  ", preview["target_configs"][0]["sparsity_mode"])
print("frozen:    ", len(preview["method_params"]["input_mask"]), "of", LENGTH, "positions")

# %% [markdown]
# ## 2. Run it
#
# `run()` calls the same core the command line calls (`SequenceGenerator.generate()`),
# so there is one execution path and one set of artifacts.

# %%
result = design.run()
print(f"run {result.run_id}: {len(result)} candidates")

# %% [markdown]
# `candidates` is one row per candidate at full precision, in the order the run stored
# them. Here an objective scored them, so they are ranked best first — `candidate_order`
# says so. Without an objective nothing scores them and they come back in draw order.

# %%
result.candidates[["candidate_id", "draw_index", "rank", "objective_loss", "edit_count", "opt_cellA"]]

# %% [markdown]
# Note what `candidate_id` is built from: the **draw**, not the rank. Ranking reorders
# rows whenever the scoring or the comparison set changes; the draw does not. So
# `a3f91c2e8b74-d003` keeps naming the same candidate after a re-rank.
#
# Two different prediction questions have two different names:
#
# - `predictions` — what the oracle predicted *during the run*, as recorded.
# - `predict(model)` — a fresh forward pass *now*, which is only the same thing if the
#   model and the settings are the same.
#
# They agree here because this design fills the oracle's window exactly. A *shorter*
# design has its flanks filled, and the default `fill="random"` draws them, so
# re-predicting draws new ones and the numbers move slightly. Pass
# `record_fill_context=True` to write the drawn flanks into the record, and
# `predict` replays the oracle's exact input instead.

# %%
print(result.predictions)
print(result.predict(oracle))

# %% [markdown]
# The per-iteration losses survive the run too, so a design that went nowhere can be
# told apart from one that converged.

# %%
result.loss_history.head()

# %% [markdown]
# ### Compare GrAdaBeam through the same API
#
# Keep the oracle, starting sequence and objective fixed, then select another
# method. GrAdaBeam returns retained beam members, so `n_candidates` cannot exceed
# `beam_size`. The integer budget counts substitutions from the original sequence,
# including after a position changes repeatedly. A reversion removes an edit.
#
# This is a small CPU demonstration on an untrained CNN, with no biological claim.
# The initial supported workload uses float32 DilatedCNN oracles, fixed seeded fill
# and built-in objectives. Upstream currently rolls out one parent at a time;
# `batch_size` chunks scoring and does not make the search a batched GPU algorithm.

# %%
beam_result = Generation(
    model=oracle,
    sequences=start,
    on_target=["cellA"],
    off_target="all",
    objective="composite_specificity",
    method="gradabeam",
    device="cpu",
    max_iter=4,
    overrides=[
        "generator.method_params.beam_size=8",
        "generator.method_params.n_rollouts_per_root=1",
        "generator.method_params.max_rollout_len=4",
    ],
    design_window=(32, 95),
    max_edits=6,
    n_candidates=8,
    seed=0,
    output_dir=workdir / "design-gradabeam",
    record_fill_context=True,
).run()
beam_result.candidates[["rank", "objective_loss", "edit_count", "edit_allowance", "method"]]

# %% [markdown]
# Both methods expose `candidates`, `predictions` and `loss_history`. Compare
# objective losses only when their oracle, fill, tracks and objective agree.
# GrAdaBeam's history includes beam initialization (`beam_iteration=0`) followed by
# the requested beam updates. Its input-loss column reports the edit fraction;
# its total loss is the objective loss because this method has no soft edit penalty.
# The hard edit budget is enforced while proposing candidates.

# %%
beam_result.loss_history[["beam_iteration", "output_loss", "mean_edits"]]

# %%
assert beam_result.candidates["edit_count"].le(6).all()
assert beam_result.candidates["ranking_loss"].is_monotonic_increasing
assert beam_result.candidates["draw_index"].isna().all()  # beam selection has no draw index
beam_reopened = regrex.GenerationResult.open(workdir / "design-gradabeam")
assert beam_reopened.candidates.equals(beam_result.candidates)

# %% [markdown]
# ## 3. Reopen the run
#
# This is the part that replaces recovering run settings from a directory name. The
# run wrote its own configuration beside its candidates, so reopening needs nothing
# but the path — no model, no network, no notebook.

# %%
reopened = regrex.GenerationResult.open(workdir / "design-a")
print("same run:       ", reopened.run_id == result.run_id)
print("same candidates:", reopened.candidates.equals(result.candidates))
print("designed for:   ", reopened.on_target)
print("edit budget:    ", reopened.config["hard_edit_budget_fraction"])
print("artifacts:      ", sorted(reopened.artifacts))

# %% [markdown]
# Run identity is the digest of the run's *scientific* configuration, so two runs of
# one configuration share an id — and so do their candidates, which is the point: the
# same settings and the same draw are the same candidate. Where the output landed is
# kept as provenance but is deliberately not part of the identity.

# %% [markdown]
# ## 4. Pick candidates and interpret them
#
# Ranking across runs is yours, not the API's: two runs' objective losses are only
# comparable if they were scored the same way, which the API cannot assume. So it hands
# back a `DataFrame` and gets out of the way.

# %%
picked = result.candidates.sort_values("opt_cellA", ascending=False).head(2)
chosen = result.select(picked["candidate_id"], model=oracle)
chosen  # noqa: B018 - notebook display

# %% [markdown]
# `select` returns a `SequenceData`, which is what `regrex.interpretation` already
# takes — no new interpretation code, and no re-encoding by hand.

# %%
from regrex.interpretation import contribution_scores  # noqa: E402

scores, one_hot = contribution_scores(
    oracle,
    chosen,
    target_idx=TRACKS.index("cellA"),
    method="saliency",
)
print(f"contribution scores: {tuple(scores.shape)}  (candidates, targets, length, bases)")

# %% [markdown]
# ## 5. Read a whole sweep back
#
# Designs usually come in batches. `GenerationCollection` finds every run under a root
# and joins each run's settings onto its candidates, so a sweep is one table.

# %%
for seed in (1, 2):
    Generation(
        model=oracle,
        sequences=start,
        on_target=["cellA"],
        off_target="all",
        objective="composite_specificity",
        design_window=(32, 95),
        n_candidates=8,
        seed=seed,
        output_dir=workdir / f"design-seed{seed}",
        max_iter=200,
        overrides=[
            "generator.method_params.early_stopping_iter=25",
            "generator.method_params.batch_size=4",
            "generator.method_params.input_loss=l1",
            "generator.method_params.output_loss=poisson",
            "generator.method_params.verbose=false",
        ],
    ).run()

runs = regrex.GenerationCollection.open(workdir)
runs.summary()[["run_id", "n_candidates", "on_target", "config.seed"]]

# %% [markdown]
# Every candidate now carries the settings of the run it came from, so selecting across
# a sweep never needs a regex over a directory name.

# %%
across = runs.candidates
best = across.sort_values("opt_cellA", ascending=False).head(5)
best[["run_id", "candidate_id", "config.seed", "opt_cellA", "edit_count"]]

# %% [markdown]
# And the selection becomes one container, ready for the same interpretation tooling.

# %%
selected = runs.select(best["candidate_id"], model=oracle)
print(f"{len(selected)} candidates from {len(set(best['run_id']))} runs, in one container")

# %% [markdown]
# ## What to change for a real design
#
# - Replace the inline oracle with `regrex.Model.from_checkpoint("...")` and pass it as
#   `model=`; a trained oracle is what makes a design mean anything.
# - Raise `max_iter` and `n_candidates`; the values here keep the tutorial fast.
# - Set `trajectory=` to an interval if you want the per-position optimization path;
#   it is off by default because it writes one array per capture.
# - The same run is available from the command line
#   (`python regrex/generate.py generator=demo/ledidi ...`); both write the same record,
#   so `GenerationResult.open` reads CLI runs too.

# %%
logging.disable(logging.NOTSET)
