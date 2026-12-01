"""``training=borzoi_reference`` reproduces baskerville's best and stop epochs.

Baskerville (calico/baskerville ``3ecb8f6c6a`` ``trainer.py``) runs epoch ``ei`` unless
``ei >= train_epochs_min and unimproved > patience``, saves the best model when the statistic
strictly improves (always at the first epoch), and counts any other epoch, NaN included, as
unimproved. Each scenario scripts the logged ``val__weighted_r_r2`` and drives a real Lightning
``Trainer`` with the preset's callbacks and epoch limits.
"""

import math
import os
import re
from pathlib import Path

import hydra
import lightning as L
import pytest
import torch
from hydra import compose, initialize_config_dir
from lightning.pytorch.callbacks import EarlyStopping
from omegaconf import DictConfig, OmegaConf

from regrex._config import _config_path

# calico/borzoi examples/params.json
TRAIN_EPOCHS_MIN, TRAIN_EPOCHS_MAX, PATIENCE = 130, 180, 30
NAN = float("nan")


def _baskerville(stats: list[float]) -> tuple[int, int]:
    """Transcription of baskerville's loop: returns (best epoch, epochs run)."""
    best, best_ei, unimproved, ran = -math.inf, -1, 0, 0
    for ei in range(TRAIN_EPOCHS_MAX):
        if ei >= TRAIN_EPOCHS_MIN and unimproved > PATIENCE:
            break
        ran = ei + 1
        stat = stats[ei]
        if stat > best or best_ei < 0:
            best, best_ei, unimproved = stat, ei, 0
        else:
            unimproved += 1
    return best_ei, ran


def _rise_then_flat(peaks: dict[int, float]) -> list[float]:
    """0.1 at every epoch, with the statistic stepping up to ``peaks[e]`` at epoch ``e`` and holding."""
    stats, level = [], 0.1
    for e in range(TRAIN_EPOCHS_MAX):
        level = peaks.get(e, level)
        stats.append(level)
    return stats


def _with(stats: list[float], **values: float) -> list[float]:
    out = list(stats)
    for key, value in values.items():
        out[int(key.lstrip("e"))] = value
    return out


SCENARIOS = {
    # Plateau long before min_epochs: stop exactly at train_epochs_min.
    "plateau_stops_at_min": _rise_then_flat({e: 0.1 + 0.01 * e for e in range(11)}),
    # Patience exhausted before min_epochs, then a new best at 120: run until it is exhausted again.
    "late_best_after_patience": _rise_then_flat({5: 0.5, 120: 0.6}),
    # Best at 98: 31 unimproved epochs at epoch 129, stop at the min boundary.
    "boundary_stops": _rise_then_flat({98: 0.7}),
    # Best at 99: only 30 unimproved at epoch 129, so epoch 130 runs.
    "boundary_continues": _rise_then_flat({99: 0.7}),
    # The best at 120 keeps the run alive past min_epochs; the best at 140 is followed by NaN,
    # a tie and NaN, which count as unimproved.
    "nan_and_ties_after_min": _with(_rise_then_flat({120: 0.5, 140: 0.9}), e150=NAN, e160=0.9, e165=NAN),
    # Always improving: run to train_epochs_max.
    "never_plateaus": [0.001 * e for e in range(TRAIN_EPOCHS_MAX)],
}


def _preset() -> DictConfig:
    with initialize_config_dir(config_dir=os.path.abspath(_config_path()), version_base=None):
        return compose("config_train", overrides=["name=selection_test", "model=borzoi", "training=borzoi_reference"])


class _ScriptedStatistic(L.LightningModule):
    def __init__(self, stats: list[float]) -> None:
        super().__init__()
        self.stats = stats
        self.layer = torch.nn.Linear(1, 1)

    def training_step(self, batch, batch_idx):
        return self.layer(batch[0]).square().mean()

    def validation_step(self, batch, batch_idx):
        return None

    def on_validation_epoch_end(self) -> None:
        self.log("val__weighted_r_r2", torch.tensor(self.stats[self.current_epoch]))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.0)

    def train_dataloader(self):
        return torch.utils.data.DataLoader(torch.utils.data.TensorDataset(torch.ones(1, 1)), batch_size=1)

    def val_dataloader(self):
        return self.train_dataloader()


def _run(
    stats: list[float],
    cfg: DictConfig,
    tmp_path: Path,
    early_stopping: L.Callback | None = None,
    *,
    min_epochs: int | None = None,
    max_epochs: int | None = None,
):
    checkpoint_cfg = OmegaConf.to_container(cfg.callbacks.model_checkpoint, resolve=False)
    assert isinstance(checkpoint_cfg, dict)
    checkpoint_cfg["dirpath"] = str(tmp_path / "checkpoints")
    checkpoint = hydra.utils.instantiate(checkpoint_cfg)
    trainer = L.Trainer(
        max_epochs=max_epochs or cfg.trainer.max_epochs,
        min_epochs=min_epochs or cfg.trainer.min_epochs,
        callbacks=[early_stopping or hydra.utils.instantiate(cfg.callbacks.early_stopping), checkpoint],
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        default_root_dir=tmp_path,
    )
    trainer.fit(_ScriptedStatistic(stats))
    return checkpoint, trainer


def _fit(stats: list[float], cfg: DictConfig, tmp_path: Path, early_stopping: L.Callback | None = None):
    """Run the scripted statistic and return (best epoch, epochs run)."""
    checkpoint, trainer = _run(stats, cfg, tmp_path, early_stopping)
    match = re.search(r"epoch=(\d+)", Path(checkpoint.best_model_path).name)
    assert match, checkpoint.best_model_path
    return int(match.group(1)), trainer.current_epoch


@pytest.fixture(scope="module")
def preset() -> DictConfig:
    return _preset()


def test_preset_values(preset):
    assert preset.trainer.min_epochs == TRAIN_EPOCHS_MIN
    assert preset.trainer.max_epochs == TRAIN_EPOCHS_MAX
    assert preset.trainer.sync_batchnorm is True
    assert preset.trainer.precision == "bf16-mixed"  # the default precision is unchanged
    for name in ("model_checkpoint", "early_stopping"):
        assert preset.callbacks[name].monitor == "val__weighted_r_r2"
        assert preset.callbacks[name].mode == "max"
    assert preset.callbacks.early_stopping.min_delta == 0.0
    assert preset.callbacks.early_stopping.patience == PATIENCE + 1
    assert preset.metrics.val_metrics[-1]["_target_"] == "regrex.training.metrics.PooledTrackPearsonR2"


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_lightning_preset_matches_baskerville(scenario, preset, tmp_path):
    stats = SCENARIOS[scenario]
    assert _fit(stats, preset, tmp_path) == _baskerville(stats)


def test_scenarios_cover_both_boundaries():
    assert _baskerville(SCENARIOS["boundary_stops"]) == (98, TRAIN_EPOCHS_MIN)
    assert _baskerville(SCENARIOS["boundary_continues"]) == (99, TRAIN_EPOCHS_MIN + 1)
    assert _baskerville(SCENARIOS["late_best_after_patience"]) == (120, 120 + PATIENCE + 2)
    assert _baskerville(SCENARIOS["nan_and_ties_after_min"]) == (140, 140 + PATIENCE + 2)
    assert _baskerville(SCENARIOS["never_plateaus"])[1] == TRAIN_EPOCHS_MAX


def test_stock_early_stopping_latches_before_min_epochs(preset, tmp_path):
    """Why the preset swaps the callback: stock EarlyStopping stops at min_epochs despite the epoch-120 best."""
    stock = EarlyStopping(monitor="val__weighted_r_r2", mode="max", min_delta=0.0, patience=PATIENCE + 1)
    best, ran = _fit(SCENARIOS["late_best_after_patience"], preset, tmp_path, early_stopping=stock)
    assert (best, ran) == (120, TRAIN_EPOCHS_MIN)
    assert _baskerville(SCENARIOS["late_best_after_patience"])[1] != ran


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        ([NAN, *(float(e) for e in range(1, TRAIN_EPOCHS_MAX))], (TRAIN_EPOCHS_MAX - 1, TRAIN_EPOCHS_MAX)),
        ([NAN] + [0.5] * (TRAIN_EPOCHS_MAX - 1), (1, TRAIN_EPOCHS_MIN)),
    ],
    ids=["nan_then_rising", "nan_then_flat"],
)
def test_first_epoch_nan_recovers_on_the_first_finite_score(stats, expected, preset, tmp_path):
    """Deliberate deviation (Kasia, 2026-11-21; review T81-R2): a NaN epoch is never the best.

    Baskerville keeps a NaN first epoch as best forever (nothing compares greater than NaN) and
    stops at train_epochs_min; the preset's checkpoint and early stopping both treat NaN as no
    score, so the first finite statistic becomes the best and patience counts from there.
    """
    assert _baskerville(stats) == (0, TRAIN_EPOCHS_MIN)
    assert _fit(stats, preset, tmp_path) == expected


def test_all_nan_run_has_no_best_checkpoint(preset, tmp_path):
    """Review T81-R4: before any finite score there is no best, but last.ckpt and stopping still work."""
    early_stopping = hydra.utils.instantiate(preset.callbacks.early_stopping, patience=2)
    checkpoint, trainer = _run([NAN] * 4, preset, tmp_path, early_stopping, min_epochs=2, max_epochs=4)
    assert trainer.current_epoch == 2  # two NaN epochs exhaust patience 2: stopped before the cap of 4
    assert checkpoint.best_model_path == ""
    assert checkpoint.best_k_models == {}
    ckpts = sorted(p.name for p in (tmp_path / "checkpoints").iterdir())
    assert ckpts == ["last.ckpt"]
    state = torch.load(tmp_path / "checkpoints" / "last.ckpt", weights_only=False)
    (saved,) = (v for k, v in state["callbacks"].items() if k.startswith("FiniteScoreModelCheckpoint"))
    assert saved["best_model_path"] == ""
    assert saved["best_model_score"] is None
