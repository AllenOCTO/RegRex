"""Tests for CorrelationScatterCallback, focused on where grouping comes from."""

import torch

from regrex.training.callbacks import CorrelationScatterCallback


class _FakeExperiment:
    def __init__(self) -> None:
        self.logged: dict = {}

    def log(self, payload: dict) -> None:
        self.logged.update(payload)


class _FakeLogger:
    def __init__(self) -> None:
        self.experiment = _FakeExperiment()


class _FakeTrainer:
    def __init__(self, epoch: int = 0) -> None:
        self.current_epoch = epoch
        self.logger = _FakeLogger()


class _FakeModel:
    def __init__(self, target_names: list[str]) -> None:
        self.target_names = target_names


class _FakeModule:
    """Minimal stand-in exposing the attributes the callback reads."""

    def __init__(self, names: list[str], groups: dict[str, list[int]] | None) -> None:
        self.mode = "single-species"
        self.species = ["human"]
        self.model = _FakeModel(names)
        self._latest_val_per_target = {"human": {"corr": torch.linspace(0.1, 0.9, len(names))}}
        self._latest_train_per_target: dict = {}
        self._groups = groups
        self.calls: list[tuple[int, str]] = []
        # Mirror BaseLightningModule: the callback only trusts module grouping when
        # this flag says the user explicitly configured a regex or label table.
        self.has_assay_grouping = groups is not None
        if groups is None:
            # Emulate a module predating assay_groups so the callback must fall back.
            self.assay_groups = None

    def assay_groups(self, names: list[str], cache_key: str = "") -> dict[str, list[int]]:
        self.calls.append((len(names), cache_key))
        return self._groups


_NAMES = ["ENC000", "ENC001", "ENC002", "ENC003"]


def _run(module) -> dict:
    trainer = _FakeTrainer()
    CorrelationScatterCallback(log_every_n_epochs=1, min_group_size=2).on_train_epoch_end(trainer, module)
    return trainer.logger.experiment.logged


def test_uses_module_grouping_for_opaque_names() -> None:
    """Groups come from the module, so plots match the per-assay scalar keys."""
    module = _FakeModule(_NAMES, {"DNASE": [0, 2], "CAGE": [1, 3]})
    logged = _run(module)

    assert "val__corr_scatter__DNASE" in logged
    assert "val__corr_scatter__CAGE" in logged
    assert module.calls == [(len(_NAMES), "")]


def test_skips_groups_below_min_size() -> None:
    module = _FakeModule(_NAMES, {"DNASE": [0, 1, 2], "ATAC": [3]})
    logged = _run(module)

    assert "val__corr_scatter__DNASE" in logged
    assert "val__corr_scatter__ATAC" not in logged


def test_falls_back_to_single_all_bucket_without_grouping() -> None:
    """Without module grouping and no callback regex, plot one figure over all tracks."""
    names = ["CHIP_a__i0", "CHIP_b__i1", "DNase_a__i2", "DNase_b__i3"]
    module = _FakeModule(names, None)
    logged = _run(module)

    assert "val__corr_scatter__all" in logged
    assert "val__corr_scatter__CHIP" not in logged
    assert "val__corr_scatter__DNase" not in logged


def test_callback_group_re_applied_when_module_lacks_grouping() -> None:
    """An explicit ``group_re`` on the callback still groups even when the module doesn't."""
    names = ["CHIP_a__i0", "CHIP_b__i1", "DNase_a__i2", "DNase_b__i3"]
    module = _FakeModule(names, None)
    trainer = _FakeTrainer()
    CorrelationScatterCallback(log_every_n_epochs=1, min_group_size=2, group_re="^(CHIP|DNase)").on_train_epoch_end(
        trainer, module
    )
    logged = trainer.logger.experiment.logged

    assert "val__corr_scatter__CHIP" in logged
    assert "val__corr_scatter__DNase" in logged


def test_module_grouping_wins_over_callback_group_re() -> None:
    """When the module has explicit grouping, callback ``group_re`` is ignored."""
    module = _FakeModule(_NAMES, {"DNASE": [0, 2], "CAGE": [1, 3]})
    trainer = _FakeTrainer()
    CorrelationScatterCallback(log_every_n_epochs=1, min_group_size=2, group_re="^(ENC0)").on_train_epoch_end(
        trainer, module
    )
    logged = trainer.logger.experiment.logged

    assert "val__corr_scatter__DNASE" in logged
    assert "val__corr_scatter__CAGE" in logged
    # regex-derived group must NOT appear
    assert "val__corr_scatter__ENC0" not in logged


def test_no_plots_off_interval() -> None:
    module = _FakeModule(_NAMES, {"DNASE": [0, 2], "CAGE": [1, 3]})
    trainer = _FakeTrainer(epoch=3)
    CorrelationScatterCallback(log_every_n_epochs=5).on_train_epoch_end(trainer, module)

    assert trainer.logger.experiment.logged == {}
    assert module.calls == []


def test_setup_opts_module_in_to_history_collection() -> None:
    """The callback must flip the module's collection flag so per-target vectors are stored."""

    class _Recorder:
        def __init__(self) -> None:
            self.enabled = False

        def enable_per_target_history(self) -> None:
            self.enabled = True

    module = _Recorder()
    CorrelationScatterCallback().setup(_FakeTrainer(), module, stage="fit")

    assert module.enabled is True
