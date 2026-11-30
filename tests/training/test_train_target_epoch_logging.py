"""Per-target training metrics are reduced once per epoch, with the established weighting.

The reference for every epoch value is the statistic the per-step logging produced:
``sum(value_b * rows_b) / sum(rows_b)`` over every batch ``b`` on every rank, where
``value_b`` is the batch's (rank-synchronised) per-target metric and ``rows_b`` the rank's
supervised rows. A batch without a supervised row has weight 0, and a non-finite value
there is zeroed first.
"""

import json
import warnings
from datetime import timedelta
from pathlib import Path

import lightning as L
import pytest
import torch
import torch.distributed as dist
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import Logger
from lightning.pytorch.strategies import DDPStrategy
from lightning.pytorch.utilities.warnings import PossibleUserWarning
from torch.utils.data import DataLoader, Dataset, Sampler

from regrex.models.base import ModelConstraints
from regrex.models.lightning_module import BaseLightningModule
from regrex.training.batch_utils import process_multi_batch, process_single_batch, supervised_rows
from regrex.training.metrics import PearsonCorrAcrossBatchPerTarget
from regrex.training.target_epoch_metrics import TargetEpochSums, state_dtype
from tests.models.lightning_helpers import end_train_epoch

INPUT_LENGTH = 16
METRIC = {"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"}


class _LinearHeads(torch.nn.Module):
    """A deterministic one-bin model: one linear head on the one-hot sequence per species."""

    constraints = ModelConstraints("scalar", bin_size=1)
    input_length = INPUT_LENGTH
    bin_size = 1
    output_bins = 1

    def __init__(self, target_names: list[str] | dict[str, list[str]]) -> None:
        super().__init__()
        self.target_names = target_names
        groups = target_names if isinstance(target_names, dict) else {"": target_names}
        self.heads = torch.nn.ModuleDict(
            {sp or "single": torch.nn.Linear(4 * INPUT_LENGTH, len(n)) for sp, n in groups.items()}
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        x = torch.nn.functional.one_hot(seq, 4).float().flatten(1)
        if isinstance(self.target_names, dict):
            return {sp: head(x).unsqueeze(1) for sp, head in self.heads.items()}
        return self.heads["single"](x).unsqueeze(1)


def _module(target_names, species) -> BaseLightningModule:
    torch.manual_seed(0)
    return BaseLightningModule(
        mode="multi-species" if isinstance(target_names, dict) else "single-species",
        species=species,
        target_names=target_names,
        model_config={},
        optimizer_config={"_target_": "torch.optim.AdamW"},
        scheduler_config=None,
        loss_fn_config=None,
        learning_rate=0.0,  # weights stay fixed, so offline per-batch values apply to every step
        train_metrics_config=[METRIC],
        val_metrics_config=[],
        network=_LinearHeads(target_names),  # type: ignore[arg-type]
        loss_fn=torch.nn.MSELoss(),
    )


def _batch(n: int, num_targets: int, supervised: list[bool], seed: int) -> dict[str, torch.Tensor]:
    """``n`` rows; row ``i`` is supervised for every target iff ``supervised[i]``."""
    generator = torch.Generator().manual_seed(seed)
    mask = torch.tensor(supervised).view(n, 1)  # (B, output_bins)
    return {
        "seq": torch.randint(0, 4, (n, INPUT_LENGTH), generator=generator),
        "target": torch.randn(n, 1, num_targets, generator=generator),
        "target_mask": mask,
    }


def _per_batch(output, target, mask) -> tuple[torch.Tensor, int]:
    """One batch's per-target metric and supervised rows, as the training step derives them."""
    metric = PearsonCorrAcrossBatchPerTarget()
    metric.update(output, target, mask)
    value = torch.atleast_1d(metric.compute())
    rows = int(supervised_rows(mask).sum())
    if rows == 0:
        value = torch.where(torch.isfinite(value), value, torch.zeros_like(value))
    return value, rows


def _weighted(steps: list[tuple[torch.Tensor, int]]) -> torch.Tensor:
    return sum(value * rows for value, rows in steps) / sum(rows for _, rows in steps)


class _Recorder(Logger):
    """Keeps every ``log_metrics`` call, so each epoch's logged columns can be checked."""

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[dict[str, float]] = []

    @property
    def name(self) -> str:
        return "recorder"

    @property
    def version(self) -> int:
        return 0

    def log_hyperparams(self, params, *args, **kwargs) -> None:
        pass

    def log_metrics(self, metrics, step=None) -> None:
        self.rows.append(dict(metrics))

    def epochs(self) -> list[dict[str, float]]:
        return [row for row in self.rows if "train__corr_epoch" in row or "train__corr__human_epoch" in row]


class _Batches(Dataset):
    """Items are whole batches (``batch_size=None``)."""

    def __init__(self, batches: list) -> None:
        self.batches = batches

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, i: int):
        return self.batches[i]


class _EpochBatches(Sampler):
    """Yields a different list of batch indices each epoch, through Lightning's ``set_epoch``."""

    def __init__(self, per_epoch: list[list[int]]) -> None:
        self.per_epoch, self.epoch = per_epoch, 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self):
        return iter(self.per_epoch[self.epoch])

    def __len__(self) -> int:
        return len(self.per_epoch[self.epoch])


def _trainer(logger: Logger, epochs: int, **kwargs) -> L.Trainer:
    return L.Trainer(
        accelerator="cpu",
        max_epochs=epochs,
        logger=logger,
        log_every_n_steps=1,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        **kwargs,
    )


# --------------------------------------------------------------------------------------------
# Accumulator
# --------------------------------------------------------------------------------------------


def test_sums_give_the_rank_and_row_weighted_mean_and_reset_between_epochs():
    ranks = [TargetEpochSums([("train__corr", ["a", "b"])]) for _ in range(2)]
    steps = [(0, torch.tensor([0.5, -1.0]), 3), (1, torch.tensor([0.1, 0.4]), 1), (0, torch.tensor([7.0, 7.0]), 0)]
    for rank, value, rows in steps:
        ranks[rank].add("train__corr", value, rows)
    epoch = ranks[0].compute(lambda state: state + ranks[1]._state)
    expected = (torch.tensor([0.5, -1.0]) * 3 + torch.tensor([0.1, 0.4])) / 4
    assert list(epoch) == ["train__corr__a_epoch", "train__corr__b_epoch"]
    torch.testing.assert_close(torch.stack(list(epoch.values())), expected)

    ranks[0].reset()
    ranks[0].add("train__corr", torch.tensor([0.2, 0.3]), 2)
    torch.testing.assert_close(
        torch.stack(list(ranks[0].compute(lambda state: state).values())), torch.tensor([0.2, 0.3])
    )


def test_unreached_slot_is_absent_and_unsupervised_slot_is_nan():
    sums = TargetEpochSums([("train__corr__human", ["h"]), ("train__corr__mouse", ["m"])])
    sums.add("train__corr__mouse", torch.tensor([0.0]), 0)
    epoch = sums.compute(lambda state: state)
    assert list(epoch) == ["train__corr__mouse__m_epoch"]
    assert torch.isnan(epoch["train__corr__mouse__m_epoch"])


def test_sums_refuse_a_repeated_key_and_a_value_per_wrong_target_count():
    with pytest.raises(ValueError, match="registered twice"):
        TargetEpochSums([("train__corr", ["a"]), ("train__corr", ["b"])])
    with pytest.raises(ValueError, match="returned 3 values for 2 targets"):
        TargetEpochSums([("train__corr", ["a", "b"])]).add("train__corr", torch.zeros(3), 1)


# --------------------------------------------------------------------------------------------
# One process, real Trainer
# --------------------------------------------------------------------------------------------


@pytest.mark.parametrize("num_targets", [1, 3])
def test_epoch_values_match_the_weighted_per_batch_reference_over_two_epochs(num_targets):
    """Unequal batch sizes and supervised counts, a fully unsupervised batch, a different batch list
    in the second epoch, one target and several."""
    names = [f"t{i}" for i in range(num_targets)]
    batches = [
        _batch(6, num_targets, [True] * 6, seed=1),
        _batch(4, num_targets, [True, False, True, True], seed=2),
        _batch(4, num_targets, [False] * 4, seed=3),
        _batch(3, num_targets, [True, True, True], seed=4),
        _batch(5, num_targets, [False, True, True, True, False], seed=5),
    ]
    per_epoch = [[0, 1, 2], [3, 4, 2]]
    module = _module(names, "test")
    with torch.no_grad():
        values = [
            _per_batch(*process_single_batch(b, module.model, module.loss_fn, torch.device("cpu"))[1:]) for b in batches
        ]
    expected = [_weighted([values[i] for i in indices]) for indices in per_epoch]
    assert not torch.allclose(expected[0], expected[1]), "the epochs must differ, or a missing reset would pass"

    logger = _Recorder()
    loader = DataLoader(_Batches(batches), batch_size=None, sampler=_EpochBatches(per_epoch))
    _trainer(logger, epochs=2).fit(module, train_dataloaders=loader)

    epochs = logger.epochs()
    assert len(epochs) == 2
    for logged, reference in zip(epochs, expected, strict=True):
        observed = torch.tensor([logged[f"train__corr__{name}_epoch"] for name in names])
        torch.testing.assert_close(observed, reference.float())
        # The aggregate keeps Lightning's own epoch weighting of the per-batch target mean.
        torch.testing.assert_close(torch.tensor(logged["train__corr_epoch"]), observed.mean())
    columns = {key for row in logger.rows for key in row}
    assert {"train__corr_step", "train__loss_step", "train__loss_epoch"} <= columns
    assert not any(key.startswith("train__corr__") and key.endswith("_step") for key in columns)


def test_epoch_without_supervision_logs_nan_like_the_aggregate():
    batches = [_batch(4, 2, [False] * 4, seed=1), _batch(3, 2, [False] * 3, seed=2)]
    module = _module(["a", "b"], "test")
    logger = _Recorder()
    _trainer(logger, epochs=1).fit(module, train_dataloaders=DataLoader(_Batches(batches), batch_size=None))
    (logged,) = logger.epochs()
    assert torch.isnan(torch.tensor(logged["train__corr_epoch"]))  # Lightning's 0 / 0
    assert torch.isnan(torch.tensor([logged["train__corr__a_epoch"], logged["train__corr__b_epoch"]])).all()


def test_paired_species_epoch_values_skip_absent_species_and_keep_target_order():
    names = {"human": ["h2", "h0", "h1"], "mouse": ["m1", "m0"], "dog": ["d0"]}
    human = [_batch(5, 3, [True] * 5, seed=1), _batch(3, 3, [True, False, True], seed=2)]
    mouse = [_batch(4, 2, [True] * 4, seed=3), _batch(2, 2, [False, True], seed=4)]
    batches = [{"human": h, "mouse": m} for h, m in zip(human, mouse, strict=True)]  # dog never appears
    module = _module(names, ["human", "mouse", "dog"])
    with torch.no_grad():
        values = {
            sp: [
                _per_batch(o[sp], t[sp], m[sp])
                for _, o, t, m in [
                    process_multi_batch(b, module.model, module.loss_fn, torch.device("cpu"), module.species)
                    for b in batches
                ]
                if sp in o
            ]
            for sp in ("human", "mouse")
        }
    logger = _Recorder()
    _trainer(logger, epochs=1).fit(module, train_dataloaders=DataLoader(_Batches(batches), batch_size=None))
    (logged,) = logger.epochs()
    for sp in ("human", "mouse"):
        keys = [f"train__corr__{sp}__{name}_epoch" for name in names[sp]]
        torch.testing.assert_close(torch.tensor([logged[k] for k in keys]), _weighted(values[sp]).float())
    assert not any(key.startswith("train__corr__dog") for key in logged)
    per_target = [key for key in logged if key.count("__") == 3]
    assert per_target == [f"train__corr__{sp}__{n}_epoch" for sp in ("human", "mouse") for n in names[sp]]


@pytest.mark.parametrize("paired", [False, True])
def test_train_step_log_calls_do_not_grow_with_target_count(paired):
    def calls(num_targets: int) -> list[str]:
        names = [f"t{i}" for i in range(num_targets)]
        if paired:
            module = _module({"human": names, "mouse": names}, ["human", "mouse"])
            batch = {sp: _batch(4, num_targets, [True] * 4, seed=1) for sp in ("human", "mouse")}
        else:
            module = _module(names, "test")
            batch = _batch(4, num_targets, [True] * 4, seed=1)
        logged: list[str] = []
        module.log = lambda name, value, **kw: logged.append(name)
        module.training_step(batch, 0)
        return logged

    assert calls(1) == calls(9)
    assert "train__corr" in calls(1) or "train__corr__human" in calls(1)


def test_direct_training_steps_log_targets_once_at_epoch_end():
    module = _module(["a", "b"], "test")
    logged: dict = {}
    module.log = lambda name, value, **kw: logged.update({name: kw})
    module.training_step(_batch(4, 2, [True] * 4, seed=1), 0)
    assert "train__corr__a_epoch" not in logged
    end_train_epoch(module)
    assert logged["train__corr__a_epoch"] == {"prog_bar": False, "on_step": False, "on_epoch": True, "sync_dist": False}


# --------------------------------------------------------------------------------------------
# Two CPU ranks
# --------------------------------------------------------------------------------------------

# Global steps of the distributed runs, as (rows' supervision per rank) per species. Both ranks see
# the same species in a step, as the paired loader and single-species batching (one global batch,
# sliced over ranks) both provide; per-step losses and metric states are synchronised per species.
# Supervision and row counts differ by rank; the summed supervised rows are odd per species.
T, F = True, False
DDP_PLANS = {
    "paired": [
        {"human": [[T, T, T], [F, T]], "mouse": [[T, T, T], [F, F]]},  # rank 1 has no mouse supervision
        {"human": [[T, T, T], [T, F, T]], "mouse": [[F, F], [F]]},  # no rank has mouse supervision
    ],
    "single": [
        {"human": [[T, T, T], [F, T]]},
        {"mouse": [[T, T, T], [F, F]]},  # rank 1 has no supervision
        {"human": [[T, T, T], [T, F, T]]},  # unequal final batch
        {"mouse": [[F, F], [F]]},  # no rank has supervision
    ],
}
DDP_SPECIES = ["human", "mouse", "dog"]  # dog never appears


def _ddp_names(num_human: int) -> dict[str, list[str]]:
    return {"human": [f"h{i}" for i in range(num_human)], "mouse": ["m0", "m1"], "dog": ["d0"]}


def _ddp_batch(plan: str, step: int, rank: int, names: dict[str, list[str]]) -> dict:
    return {
        sp: _batch(len(per_rank[rank]), len(names[sp]), per_rank[rank], seed=100 * step + 10 * rank + i)
        for i, (sp, per_rank) in enumerate(DDP_PLANS[plan][step].items())
    }


class _RankBatches(Dataset):
    """Item ``i`` is global step ``i``'s batch for the rank that loads it."""

    def __init__(self, plan: str, names: dict[str, list[str]]) -> None:
        self.plan, self.names = plan, names

    def __len__(self) -> int:
        return len(DDP_PLANS[self.plan])

    def __getitem__(self, i: int):
        return _ddp_batch(self.plan, i, dist.get_rank(), self.names)


class _CollectiveTrace(Callback):
    """Records each rank's sequence of Python-level collectives, per training batch and after the last one."""

    OPS = ("all_reduce", "all_gather", "all_gather_into_tensor", "broadcast", "reduce", "gather")

    def __init__(self, out: Path) -> None:
        self.out = out

    def setup(self, trainer, pl_module, stage) -> None:
        self.trace: list[str] = []
        self.steps: list[list[str]] = []
        self.originals = {op: getattr(dist, op) for op in self.OPS}
        for op, original in self.originals.items():

            def traced(*args, _op=op, _original=original, **kwargs):
                tensor = next((a for a in args if isinstance(a, torch.Tensor)), None)
                self.trace.append(f"{_op}{tuple(tensor.shape) if tensor is not None else ''}")
                return _original(*args, **kwargs)

            setattr(dist, op, traced)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:
        self.mark = len(self.trace)

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        self.steps.append(self.trace[self.mark :])
        self.mark = len(self.trace)

    def on_train_end(self, trainer, pl_module) -> None:
        rank = trainer.global_rank
        record = {"steps": self.steps, "epoch_end": self.trace[self.mark :]}
        record["logged"] = {k: float(v) for k, v in trainer.callback_metrics.items()}
        (self.out / f"rank{rank}.json").write_text(json.dumps(record))

    def teardown(self, trainer, pl_module, stage) -> None:
        for op, original in self.originals.items():
            setattr(dist, op, original)


def _ddp_run(tmp_path: Path, plan: str, num_human: int) -> tuple[dict, dict, dict[str, list[str]]]:
    names = _ddp_names(num_human)
    module = _module(names, DDP_SPECIES)
    out = tmp_path / f"{plan}{num_human}"
    out.mkdir()
    trainer = L.Trainer(
        accelerator="cpu",
        devices=2,
        strategy=DDPStrategy(start_method="spawn", timeout=timedelta(seconds=120), find_unused_parameters=True),
        max_epochs=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        use_distributed_sampler=False,
        callbacks=[_CollectiveTrace(out)],
    )
    trainer.fit(module, train_dataloaders=DataLoader(_RankBatches(plan, names), batch_size=None))
    rank0, rank1 = (json.loads((out / f"rank{r}.json").read_text()) for r in (0, 1))
    return rank0, rank1, names


def _ddp_reference(plan: str, names: dict[str, list[str]]) -> dict[str, torch.Tensor]:
    """Each step's per-target value from both ranks' rows (the synced metric state), weighted by each rank's rows."""
    module = _module(names, DDP_SPECIES)
    steps: dict[str, list[tuple[torch.Tensor, int]]] = {"human": [], "mouse": []}
    with torch.no_grad():
        for step, species in enumerate(DDP_PLANS[plan]):
            processed = [
                process_multi_batch(
                    _ddp_batch(plan, step, rank, names), module.model, module.loss_fn, torch.device("cpu"), DDP_SPECIES
                )
                for rank in (0, 1)
            ]
            for sp in species:
                output, target, mask = (torch.cat([p[k][sp] for p in processed]) for k in (1, 2, 3))
                value, _ = _per_batch(output, target, mask)
                for _, _, _, masks in processed:
                    rows = int(supervised_rows(masks[sp]).sum())
                    steps[sp].append((value, rows))
    return {sp: _weighted(values).float() for sp, values in steps.items()}


@pytest.mark.slow
@pytest.mark.parametrize("plan", ["paired", "single"])
def test_ddp_epoch_values_and_collectives_with_absent_species_and_empty_rank_supervision(tmp_path, plan):
    """Default paired steps and one-species steps (T82's single-species batching shape)."""
    rank0, rank1, names = _ddp_run(tmp_path, plan, num_human=3)
    wider0, wider1, _ = _ddp_run(tmp_path, plan, num_human=7)

    # Identical collective order on both ranks, and no step or epoch-end collective per target.
    assert rank0["steps"] == rank1["steps"] and rank0["epoch_end"] == rank1["epoch_end"]
    assert len(rank0["steps"]) == len(DDP_PLANS[plan])
    assert wider0["steps"] == wider1["steps"] and wider0["epoch_end"] == wider1["epoch_end"]
    assert [len(step) for step in wider0["steps"]] == [len(step) for step in rank0["steps"]]
    assert len(wider0["epoch_end"]) == len(rank0["epoch_end"])
    # The per-target state is one all-reduce: human, mouse and dog slots, each C sums + rows + batches.
    assert f"all_reduce({3 + 2 + 2 + 2 + 1 + 2},)" in rank0["epoch_end"]
    assert f"all_reduce({7 + 2 + 2 + 2 + 1 + 2},)" in wider0["epoch_end"]

    expected = _ddp_reference(plan, names)
    for logged in (rank0["logged"], rank1["logged"]):
        for sp in ("human", "mouse"):
            observed = torch.tensor([logged[f"train__corr__{sp}__{name}_epoch"] for name in names[sp]])
            torch.testing.assert_close(observed, expected[sp])
            # Lightning's own epoch mean (the unchanged aggregate key) divides by the mean over ranks of
            # the integer batch-size sums, which gloo truncates (lightning_fabric ``_sync_ddp`` copies
            # ``int / world_size`` back into the int tensor). The per-target values are the exact mean,
            # so the two agree only when the summed supervised rows divide by the world size.
            total = sum(sum(step[sp][r]) for step in DDP_PLANS[plan] if sp in step for r in (0, 1))
            truncation = (total / 2) / (total // 2)
            assert truncation != 1, "the rows must expose the truncation"
            # A per-species key logged per epoch only (one-species steps, #664) carries no ``_epoch`` suffix.
            aggregate = logged.get(f"train__corr__{sp}_epoch", logged.get(f"train__corr__{sp}"))
            torch.testing.assert_close(torch.tensor(aggregate), observed.mean() * truncation)
        assert not any(key.startswith("train__corr__dog") for key in logged)
        assert not any(key.count("__") == 3 and key.endswith("_step") for key in logged)


def _advice(key: str) -> str:
    return (
        f"It is recommended to use `self.log({key!r}, ..., sync_dist=True)` when logging on epoch level in "
        "distributed setting to accumulate the metric across devices."
    )


def _warned(key: str) -> bool:
    with warnings.catch_warnings(record=True) as caught:  # keeps the current filters
        warnings.warn(_advice(key), PossibleUserWarning, stacklevel=1)
    return bool(caught)


def test_only_the_logged_target_keys_skip_lightnings_sync_advice_until_restored():
    """Lightning advises ``sync_dist=True`` once per unsynced epoch key; only the already-reduced target keys skip it."""
    module = _module(["h0"], "test")
    with warnings.catch_warnings():
        warnings.simplefilter("always")  # every advice shows unless the module's filter, inserted ahead, hides it
        module._silence_target_sync_advice(["train__corr__h0_epoch"])
        assert not _warned("train__corr__h0_epoch")
        assert _warned("train__loss_epoch")  # an unrelated train key keeps the advice
        assert _warned("train__corr__h1_epoch")  # so does a per-target key that was not logged
        assert _warned("val__corr__h0")
        module._restore_warning_filters()
        assert _warned("train__corr__h0_epoch")


def test_fit_leaves_the_global_warning_filters_unchanged():
    module = _module(["a", "b"], "test")
    before = list(warnings.filters)
    _trainer(_Recorder(), epochs=2).fit(
        module, train_dataloaders=DataLoader(_Batches([_batch(4, 2, [True] * 4, seed=1)]), batch_size=None)
    )
    assert warnings.filters == before
    assert module._target_sync_advice is None


def test_state_dtype_avoids_float64_where_the_device_lacks_it():
    assert state_dtype(torch.device("cpu")) == torch.float64
    assert state_dtype(torch.device("cuda", 0)) == torch.float64
    assert state_dtype(torch.device("mps")) == torch.float32  # Apple MPS has no float64


def test_float32_state_updates_and_reduces_an_empty_epoch(monkeypatch):
    """The MPS path (float32 state), forced on CPU: an update, then an epoch where the second slot got nothing."""
    monkeypatch.setattr("regrex.training.target_epoch_metrics.state_dtype", lambda device: torch.float32)
    sums = TargetEpochSums([("train__corr__human", ["h0", "h1"]), ("train__corr__mouse", ["m0"])])
    assert sums._state.dtype == torch.float32
    sums.add("train__corr__human", torch.tensor([0.5, 0.25]), 2)
    assert sums._state.dtype == torch.float32
    epoch = sums.compute(lambda state: state, device=torch.device("cpu"))
    torch.testing.assert_close(torch.stack(list(epoch.values())), torch.tensor([0.5, 0.25]))
    assert list(epoch) == ["train__corr__human__h0_epoch", "train__corr__human__h1_epoch"]

    sums.reset()
    assert sums.compute(lambda state: state, device=torch.device("cpu")) == {}
