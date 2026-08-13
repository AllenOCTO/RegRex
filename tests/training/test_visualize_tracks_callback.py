"""Tests for VisualizeTracksCallback track selection / skip logic."""

from unittest.mock import MagicMock

import numpy as np

from regrex.training.callbacks import VisualizeTracksCallback


class _FakeExperiment:
    def __init__(self) -> None:
        self.logged: list[dict] = []

    def log(self, payload: dict) -> None:
        self.logged.append(payload)


class _FakeLogger:
    def __init__(self) -> None:
        self.experiment = _FakeExperiment()


class _FakeTrainer:
    def __init__(self, epoch: int = 0) -> None:
        self.current_epoch = epoch
        self.logger = _FakeLogger()


class _FakeModel:
    def __init__(self, names: list[str]) -> None:
        self.target_names = names


def _single_species_module(names: list[str]) -> MagicMock:
    module = MagicMock()
    module.mode = "single-species"
    module.species = ["human"]
    module.model = _FakeModel(names)
    module.target_names = None
    return module


def _fake_sample(n_bins: int, n_tracks: int) -> dict:
    return {
        "output": np.random.rand(n_bins, n_tracks).astype(np.float32),
        "target": np.random.rand(n_bins, n_tracks).astype(np.float32),
    }


def test_plots_all_tracks_below_max() -> None:
    """Small heads: default max_tracks=8 lets every track through."""
    names = [f"t{i}" for i in range(4)]
    module = _single_species_module(names)
    trainer = _FakeTrainer()
    cb = VisualizeTracksCallback(n_samples=1)
    cb.sample_data = [_fake_sample(16, 4)]
    cb.batches_seen = 1

    cb.on_validation_epoch_end(trainer, module)

    assert len(trainer.logger.experiment.logged) == 1


def test_skips_when_head_exceeds_max_tracks() -> None:
    """Large heads without explicit track_names: skip the plot silently."""
    names = [f"t{i}" for i in range(100)]
    module = _single_species_module(names)
    trainer = _FakeTrainer()
    cb = VisualizeTracksCallback(n_samples=1, max_tracks=8)
    cb.sample_data = [_fake_sample(16, 100)]
    cb.batches_seen = 1

    cb.on_validation_epoch_end(trainer, module)

    assert trainer.logger.experiment.logged == []


def test_track_names_opt_in_slices_large_head() -> None:
    """Named tracks are the primary opt-in for large heads."""
    names = [f"t{i}" for i in range(100)]
    module = _single_species_module(names)
    trainer = _FakeTrainer()
    cb = VisualizeTracksCallback(n_samples=1, max_tracks=8, track_names=["t3", "t42"])
    cb.sample_data = [_fake_sample(16, 100)]
    cb.batches_seen = 1

    cb.on_validation_epoch_end(trainer, module)

    assert len(trainer.logger.experiment.logged) == 1


def test_unknown_track_names_skip_gracefully() -> None:
    """Names not present in the head → no plot, no crash."""
    names = [f"t{i}" for i in range(10)]
    module = _single_species_module(names)
    trainer = _FakeTrainer()
    cb = VisualizeTracksCallback(n_samples=1, track_names=["missing_a", "missing_b"])
    cb.sample_data = [_fake_sample(16, 10)]
    cb.batches_seen = 1

    cb.on_validation_epoch_end(trainer, module)

    assert trainer.logger.experiment.logged == []


def test_select_tracks_multi_species_uses_species_names() -> None:
    """Multi-species: track_names is intersected against each species' names independently."""
    cb = VisualizeTracksCallback(track_names=["human_only", "shared"])
    assert cb._select_tracks(["human_only", "shared", "other"], "human") == [0, 1]
    assert cb._select_tracks(["shared", "mouse_only"], "mouse") == [0]
