"""Manifest evaluation must apply the datamodule's runtime target pipeline.

Model-space predictions may never be scored against raw stored targets, so the pipeline the
datamodule resolved for training is the single source for both the forward application here
and the optional reporting inverse.
"""

from __future__ import annotations

from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from regrex.data.target_processing import TargetPipeline
from regrex.data.target_transforms import BorzoiSquashedScale, SoftClipParams
from regrex.evaluation.prediction_cache import _cache_path
from regrex.evaluation.predictor import predict_and_cache, resolve_inverse_transform
from regrex.models.base import BaseModel
from regrex.training.batch_utils import process_single_batch

SHARED_PARAMS = {"sum_stat": "mean", "clip_soft": 32, "scale": 2.0, "clip": 128}
_TRACKS = ("a", "b")


def make_pipeline(clip_soft: float = 32, track_names: tuple[str, ...] = _TRACKS) -> TargetPipeline:
    params = SoftClipParams.from_targets_df(
        pd.DataFrame([{**SHARED_PARAMS, "clip_soft": clip_soft, "identifier": track} for track in track_names])
    )
    return TargetPipeline([BorzoiSquashedScale(params)])


class _RawTargetDataset(Dataset):
    """Two rows of raw coverage targets, deliberately far from the squashed space."""

    def __init__(self, n_tracks: int = 2) -> None:
        self.sequences = torch.zeros((2, 4), dtype=torch.long)
        self.targets = torch.tensor([[[10.0, 20.0]], [[30.0, 40.0]]])[:, :, :n_tracks]
        self.indices = [0, 1]
        self.celltype_names = list(_TRACKS[:n_tracks])

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            "seq": self.sequences[index],
            "target": self.targets[index],
            "content_mask": torch.ones(4, dtype=torch.bool),
        }


class _DataModule(L.LightningDataModule):
    def __init__(self, pipelines: dict[str, TargetPipeline] | None = None, species: list[str] | None = None) -> None:
        super().__init__()
        self.test_dataset = _RawTargetDataset()
        self.target_pipelines = pipelines or {}
        self.species = species or ["human"]

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=2)


class _MultiSpeciesDataset(Dataset):
    def __init__(self) -> None:
        self.sequences = torch.zeros((2, 4), dtype=torch.long)
        self.indices = [0, 1]
        self.datasets = {"human": _RawTargetDataset(), "mouse": _RawTargetDataset()}

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, dict[str, torch.Tensor]]:
        return {species: dataset[index] for species, dataset in self.datasets.items()}


class _MultiSpeciesDataModule(L.LightningDataModule):
    def __init__(self, pipelines: dict[str, TargetPipeline]) -> None:
        super().__init__()
        self.test_dataset = _MultiSpeciesDataset()
        self.target_pipelines = pipelines
        self.species = ["human", "mouse"]

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=2)


class _ConstantModel(BaseModel):
    def __init__(self, target_names: list[str] | dict[str, list[str]]) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))
        self.names = target_names
        self.n_tracks = len(next(iter(target_names.values())) if isinstance(target_names, dict) else target_names)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weight.expand(x.shape[0], 1, self.n_tracks)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        return self.forward(x)

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        return self.names

    @property
    def input_length(self) -> int:
        return 4

    @property
    def bin_size(self) -> int:
        return 4

    @property
    def output_bins(self) -> int:
        return 1


def _predict(datamodule: L.LightningDataModule, tmp_path: Path, model: BaseModel, **kwargs) -> dict:
    return predict_and_cache(
        model=model,
        datamodule=datamodule,
        entry_name="entry",
        splits=["test"],
        device=torch.device("cpu"),
        cache_dir=tmp_path / "cache",
        **{"use_cache": False, **kwargs},
    )


class TestForwardPipelineIsApplied:
    def test_targets_are_processed_before_model_space_metrics(self, tmp_path: Path) -> None:
        """Cached targets must be in the model's space, i.e. transformed like training's."""
        pipeline = make_pipeline()
        raw = _RawTargetDataset().targets
        expected = pipeline.forward(raw).numpy()

        bundles = _predict(_DataModule({"human": pipeline}), tmp_path, _ConstantModel(list(_TRACKS)))

        np.testing.assert_allclose(bundles["test"].targets, expected, rtol=1e-6)

    def test_matches_the_training_step_for_the_same_pipeline(self, tmp_path: Path) -> None:
        """Train/eval parity: the same batch and pipeline give the same targets in both paths."""
        pipeline = make_pipeline()
        model = _ConstantModel(list(_TRACKS))
        batch = next(iter(_DataModule().test_dataloader()))
        _, _, train_target, _ = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"), pipeline)

        bundles = _predict(_DataModule({"human": pipeline}), tmp_path, model)

        np.testing.assert_allclose(bundles["test"].targets, train_target.numpy(), rtol=1e-6)

    def test_no_pipeline_leaves_targets_raw(self, tmp_path: Path) -> None:
        """The no-op default is unchanged: raw stored targets reach the metrics."""
        bundles = _predict(_DataModule(), tmp_path, _ConstantModel(list(_TRACKS)))
        np.testing.assert_allclose(bundles["test"].targets, _RawTargetDataset().targets.numpy(), rtol=1e-6)

    def test_per_species_pipelines_are_applied_per_head(self, tmp_path: Path) -> None:
        """Each head is processed with its own species' pipeline, not a shared one."""
        human, mouse = make_pipeline(clip_soft=32), make_pipeline(clip_soft=8)
        datamodule = _MultiSpeciesDataModule({"human": human, "mouse": mouse})
        model = _ConstantModel({"human": list(_TRACKS), "mouse": list(_TRACKS)})
        raw = _RawTargetDataset().targets

        bundles = _predict(datamodule, tmp_path, model, species_list=["human", "mouse"])

        np.testing.assert_allclose(bundles[("test", "human")].targets, human.forward(raw).numpy(), rtol=1e-6)
        np.testing.assert_allclose(bundles[("test", "mouse")].targets, mouse.forward(raw).numpy(), rtol=1e-6)
        assert not np.allclose(bundles[("test", "human")].targets, bundles[("test", "mouse")].targets)

    def test_track_order_mismatch_is_rejected(self, tmp_path: Path) -> None:
        """A pipeline built for a different track order must not silently mislabel tracks."""
        datamodule = _DataModule({"human": make_pipeline(track_names=("b", "a"))})
        with pytest.raises(ValueError, match="misaligned"):
            _predict(datamodule, tmp_path, _ConstantModel(list(_TRACKS)))

    def test_ambiguous_flat_route_is_rejected(self, tmp_path: Path) -> None:
        """Without eval_species, a multi-species pipeline map cannot be attributed to a head."""
        datamodule = _MultiSpeciesDataModule({"human": make_pipeline(), "mouse": make_pipeline()})
        with pytest.raises(ValueError, match="name the species"):
            _predict(datamodule, tmp_path, _ConstantModel(list(_TRACKS)))


class TestCacheIdentityTracksTheRuntimePipeline:
    def test_a_different_pipeline_does_not_reuse_the_previous_cache(self, tmp_path: Path) -> None:
        """The cache key includes the runtime pipeline, so a changed pipeline re-predicts."""
        model = _ConstantModel(list(_TRACKS))
        first_pipeline, second_pipeline = make_pipeline(clip_soft=32), make_pipeline(clip_soft=8)
        raw = _RawTargetDataset().targets

        _predict(_DataModule({"human": first_pipeline}), tmp_path, model, data_config={}, use_cache=True)
        second = _predict(_DataModule({"human": second_pipeline}), tmp_path, model, data_config={}, use_cache=True)

        np.testing.assert_allclose(second["test"].targets, second_pipeline.forward(raw).numpy(), rtol=1e-6)

    def test_the_same_pipeline_reuses_the_cache(self, tmp_path: Path) -> None:
        model = _ConstantModel(list(_TRACKS))
        cache_file = tmp_path / "cache" / _cache_path(Path(), "entry", "test", None).name

        _predict(_DataModule({"human": make_pipeline()}), tmp_path, model, data_config={}, use_cache=True)
        written_at = cache_file.stat().st_mtime_ns
        _predict(_DataModule({"human": make_pipeline()}), tmp_path, model, data_config={}, use_cache=True)

        assert cache_file.stat().st_mtime_ns == written_at


class TestInverseComesFromTheSamePipeline:
    def test_auto_prefers_the_runtime_pipeline(self) -> None:
        pipeline = make_pipeline()
        datamodule = _DataModule({"human": pipeline})

        resolved = resolve_inverse_transform("auto", datamodule, "test", list(_TRACKS), species="human")

        assert resolved is pipeline

    def test_forward_then_inverse_round_trips_the_raw_targets(self) -> None:
        """Forward and inverse share one specification, so reporting undoes exactly what ran."""
        pipeline = make_pipeline()
        datamodule = _DataModule({"human": pipeline})
        raw = _RawTargetDataset().targets

        resolved = resolve_inverse_transform("auto", datamodule, "test", list(_TRACKS), species="human")

        torch.testing.assert_close(resolved.inverse(pipeline.forward(raw)), raw, rtol=1e-4, atol=1e-4)

    def test_legacy_stored_attrs_are_only_a_fallback(self) -> None:
        """With no runtime pipeline, the stored-attrs path (#387) still resolves."""

        class _LegacyDataset(_RawTargetDataset):
            def target_transform_params(self) -> SoftClipParams:
                return SoftClipParams.from_targets_df(
                    pd.DataFrame([{**SHARED_PARAMS, "identifier": track} for track in _TRACKS])
                )

        datamodule = _DataModule()
        datamodule.test_dataset = _LegacyDataset()

        resolved = resolve_inverse_transform("auto", datamodule, "test", list(_TRACKS))

        assert resolved.track_names == _TRACKS
        assert resolved.output_space == make_pipeline().output_space
