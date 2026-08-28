"""Preflight wiring at the train and evaluation entry points.

The checker itself is covered in ``test_compatibility.py``; these tests assert only that
each entry point runs it before spending compute and honours its severities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.target_view import TargetGeometry, TargetView, target_views_to_records
from regrex.evaluation.predictor import _PredictionRoute, _preflight_compatibility
from regrex.train import _preflight_compatibility as train_preflight

_CFG = OmegaConf.create({})


@dataclass
class _FakeModel:
    target_names: list[str]
    input_length: int = 128
    bin_size: int = 32
    output_bins: int = 2
    # Legacy model: it carries no record of the views it was trained on.
    trained_target_views: dict[str, TargetView] | None = None


@dataclass
class _FakeModule:
    model: _FakeModel
    # Legacy module: it carries no record of the views it was trained on.
    trained_target_views: dict[str, TargetView] | None = None


@dataclass
class _FakeDataModule:
    views: dict[str, TargetView]
    target_pipelines: dict[str, object] = field(default_factory=dict)

    def species_datasets(self) -> dict[str, object]:  # pragma: no cover - patched below
        return {}


def _view(
    track_names: tuple[str, ...] = ("t0", "t1"),
    input_length: int = 128,
    effective_space: str = "coverage",
) -> TargetView:
    return TargetView(
        species="human",
        target_array="target",
        track_names=track_names,
        geometry=TargetGeometry(
            input_length=input_length,
            stored_target_bins=2,
            num_tracks=len(track_names),
            bin_size=32,
        ),
        stored_space="coverage",
        effective_space=effective_space,
    )


@pytest.fixture()
def patched_views(monkeypatch: pytest.MonkeyPatch):
    """Patch view resolution and hand the same views back for the train preflight.

    The training preflight resolves views once in ``main`` and receives them directly, so
    tests pass them in; the evaluation preflight still resolves them from its datamodule.
    """

    def _apply(views: dict[str, TargetView] | None) -> dict[str, TargetView] | None:
        for module in ("regrex.train", "regrex.evaluation.predictor"):
            monkeypatch.setattr(f"{module}.resolve_target_views", lambda _dm, _v=views: _v)
        return views

    return _apply


class TestTrainPreflight:
    def test_scratch_training_accepts_a_head_derived_from_the_data(self, patched_views) -> None:
        views = patched_views({"human": _view()})
        train_preflight(_CFG, views, _FakeModule(_FakeModel(["t0", "t1"])), is_finetuning=False, ckpt_path=None)

    def test_geometry_mismatch_fails_before_training(self, patched_views) -> None:
        views = patched_views({"human": _view(input_length=64)})
        with pytest.raises(ValueError, match="input_length_mismatch"):
            train_preflight(_CFG, views, _FakeModule(_FakeModel(["t0", "t1"])), is_finetuning=False, ckpt_path=None)

    def test_finetuning_with_an_adapter_may_adapt_tracks(self, patched_views) -> None:
        views = patched_views({"human": _view()})
        cfg = OmegaConf.create({"finetuning": {"adapter": {"model_type": "generic"}}})
        train_preflight(cfg, views, _FakeModule(_FakeModel(["pre0"])), is_finetuning=True, ckpt_path=None)

    def test_non_zarr_datamodule_only_warns(self, patched_views) -> None:
        views = patched_views(None)
        train_preflight(_CFG, views, _FakeModule(_FakeModel(["t0", "t1"])), is_finetuning=False, ckpt_path=None)


class TestResumePreflight:
    """Resume compares the checkpoint's recorded head, not the freshly built one."""

    @staticmethod
    def _write_ckpt(tmp_path, target_names, species=("human",)) -> str:
        path = tmp_path / "last.ckpt"
        torch.save(
            {"hyper_parameters": {"target_names": list(target_names), "species": list(species)}},
            path,
        )
        return str(path)

    def test_checkpoint_head_mismatch_fails_before_resuming(self, patched_views, tmp_path) -> None:
        views = patched_views({"human": _view()})
        ckpt = self._write_ckpt(tmp_path, ["t1", "t0"])
        with pytest.raises(ValueError, match="track_order_mismatch"):
            train_preflight(
                _CFG,
                views,
                _FakeModule(_FakeModel(["t0", "t1"])),
                is_finetuning=False,
                ckpt_path=ckpt,
            )

    def test_matching_checkpoint_head_resumes(self, patched_views, tmp_path) -> None:
        views = patched_views({"human": _view()})
        ckpt = self._write_ckpt(tmp_path, ["t0", "t1"])
        train_preflight(_CFG, views, _FakeModule(_FakeModel(["a", "b"])), is_finetuning=False, ckpt_path=ckpt)

    def test_resume_takes_precedence_over_finetuning_config(self, patched_views, tmp_path) -> None:
        views = patched_views({"human": _view()})
        ckpt = self._write_ckpt(tmp_path, ["t1", "t0"])
        cfg = OmegaConf.create({"finetuning": {"adapter": {"model_type": "generic"}}})
        with pytest.raises(ValueError, match="track_order_mismatch"):
            train_preflight(cfg, views, _FakeModule(_FakeModel(["t0", "t1"])), is_finetuning=True, ckpt_path=ckpt)

    def test_checkpoint_without_recorded_names_only_checks_geometry(self, patched_views, tmp_path) -> None:
        views = patched_views({"human": _view()})
        path = tmp_path / "legacy.ckpt"
        torch.save({"hyper_parameters": {}}, path)
        train_preflight(_CFG, views, _FakeModule(_FakeModel(["t0", "t1"])), is_finetuning=False, ckpt_path=str(path))


class TestEvaluationPreflight:
    def test_track_order_mismatch_fails_before_prediction(self, patched_views) -> None:
        patched_views({"human": _view()})
        routes = [_PredictionRoute(species="human", model_head="human", target_names=("t1", "t0"))]
        with pytest.raises(ValueError, match="track_order_mismatch"):
            _preflight_compatibility(_FakeModel(["t1", "t0"]), object(), routes, "entry")

    def test_matching_head_passes(self, patched_views) -> None:
        patched_views({"human": _view()})
        routes = [_PredictionRoute(species="human", model_head="human", target_names=("t0", "t1"))]
        _preflight_compatibility(_FakeModel(["t0", "t1"]), object(), routes, "entry")


class TestTrainedViewWiring:
    """The checkpoint's own trained views reach the checker at both entry points."""

    @staticmethod
    def _write_ckpt(tmp_path, view: TargetView, target_names=("t0", "t1")) -> str:
        path = tmp_path / "trained.ckpt"
        torch.save(
            {
                "hyper_parameters": {
                    "target_names": list(target_names),
                    "species": ["human"],
                    "trained_target_views": target_views_to_records({view.species: view}),
                }
            },
            path,
        )
        return str(path)

    def test_resume_reads_the_checkpoints_full_trained_view(self, patched_views, tmp_path) -> None:
        """Not just target_names: a target-space change must stop the resume too."""
        views = patched_views({"human": _view()})
        ckpt = self._write_ckpt(tmp_path, _view(effective_space="squashed_scale"))
        with pytest.raises(ValueError, match="trained_target_space_mismatch"):
            train_preflight(_CFG, views, _FakeModule(_FakeModel(["t0", "t1"])), is_finetuning=False, ckpt_path=ckpt)

    def test_resume_against_the_same_trained_view_passes(self, patched_views, tmp_path) -> None:
        views = patched_views({"human": _view()})
        ckpt = self._write_ckpt(tmp_path, _view())
        train_preflight(_CFG, views, _FakeModule(_FakeModel(["t0", "t1"])), is_finetuning=False, ckpt_path=ckpt)

    def test_evaluation_rejects_a_trained_view_mismatch_before_prediction(self, patched_views) -> None:
        patched_views({"human": _view()})
        model = _FakeModel(["t0", "t1"], trained_target_views={"human": _view(effective_space="squashed_scale")})
        routes = [_PredictionRoute(species="human", model_head="human", target_names=("t0", "t1"))]
        with pytest.raises(ValueError, match="trained_target_space_mismatch"):
            _preflight_compatibility(model, object(), routes, "entry")
