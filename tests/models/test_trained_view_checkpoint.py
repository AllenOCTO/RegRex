"""Persistence of trained target views in Lightning checkpoints.

Covers the portable-metadata contract: views round-trip as plain primitives that survive
``torch.load(weights_only=True)``, legacy checkpoints that record none still load and
report *unknown*, and the loaded model is the single carrier of the trained views.
"""

from __future__ import annotations

import torch

from regrex.data.target_view import (
    TargetGeometry,
    TargetView,
    target_views_from_records,
    target_views_to_records,
)
from regrex.models.base import BaseModel
from regrex.models.checkpoint_utils import attach_trained_target_views, read_trained_target_views
from regrex.models.head_adapters import BaseAdapter
from regrex.models.lightning_module import BaseLightningModule

_INPUT_LENGTH = 64
_BIN_SIZE = 8
_OUTPUT_BINS = 8


def _view(species: str = "human", track_names: tuple[str, ...] = ("t0", "t1")) -> TargetView:
    return TargetView(
        species=species,
        target_array="targets_squashed",
        track_names=track_names,
        geometry=TargetGeometry(
            input_length=_INPUT_LENGTH,
            stored_target_bins=_OUTPUT_BINS,
            num_tracks=len(track_names),
            bin_size=_BIN_SIZE,
            shift_pad=4,
        ),
        stored_space="squashed_scale",
        effective_space="squashed_scale",
        pipeline_fingerprint="recipe-1",
        materialization_fingerprint="materialized-1",
        inverse_fidelity="approximate",
    )


class TinyModel(BaseModel):
    """Smallest possible BaseModel: enough geometry to be constructed and checkpointed."""

    def __init__(self, target_names: list[str] | dict[str, list[str]]):
        super().__init__()
        self._target_names = target_names
        self.linear = torch.nn.Linear(1, 1)

    @property
    def target_names(self) -> list[str] | dict[str, list[str]]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return _INPUT_LENGTH

    @property
    def bin_size(self) -> int:
        return _BIN_SIZE

    @property
    def output_bins(self) -> int:
        return _OUTPUT_BINS

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tracks = len(self._target_names) if isinstance(self._target_names, list) else 1
        return torch.zeros(x.shape[0], _OUTPUT_BINS, tracks)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        return self.forward(x[..., 0])


def make_tiny_model(target_names, species_list=None, **_kwargs) -> TinyModel:
    """Hydra ``_target_`` factory used by the module config in these tests."""
    return TinyModel(target_names=target_names)


def _module_config() -> dict:
    return {
        "mode": "single-species",
        "species": "human",
        "target_names": ["t0", "t1"],
        "model_config": {"_target_": f"{__name__}.make_tiny_model"},
        "optimizer_config": {"_target_": "torch.optim.Adam", "lr": 1e-4},
        "scheduler_config": {"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 1},
        "loss_fn_config": {"_target_": "torch.nn.MSELoss"},
        "learning_rate": 1e-4,
        "train_metrics_config": [],
        "val_metrics_config": [],
    }


def _save_checkpoint(module: BaseLightningModule, path) -> None:
    """Write the parts of a Lightning checkpoint these tests read back."""
    torch.save({"state_dict": module.state_dict(), "hyper_parameters": dict(module.hparams)}, path)


class TestRecordRoundTrip:
    def test_views_round_trip_through_plain_records(self) -> None:
        views = {"human": _view(), "mouse": _view("mouse", ("m0",))}
        assert target_views_from_records(target_views_to_records(views)) == views

    def test_records_are_json_primitives_only(self) -> None:
        records = target_views_to_records({"human": _view()})

        def assert_primitive(value: object) -> None:
            if isinstance(value, dict):
                for key, item in value.items():
                    assert isinstance(key, str)
                    assert_primitive(item)
            elif isinstance(value, list):
                for item in value:
                    assert_primitive(item)
            else:
                assert value is None or isinstance(value, str | int | bool)

        assert_primitive(records)

    def test_unreadable_records_are_unknown_not_an_error(self) -> None:
        assert target_views_from_records(None) is None
        assert target_views_from_records({}) is None
        assert target_views_from_records({"human": "not-a-record"}) is None
        assert target_views_from_records({"human": {"schema_version": 999}}) is None


class TestCheckpointPersistence:
    def test_new_checkpoint_survives_weights_only_load(self, tmp_path) -> None:
        views = {"human": _view()}
        module = BaseLightningModule(**_module_config())
        module.set_trained_target_views(views)
        path = tmp_path / "model.ckpt"
        _save_checkpoint(module, path)

        checkpoint = torch.load(path, map_location="cpu", weights_only=True)

        assert checkpoint["hyper_parameters"]["trained_target_views"] == target_views_to_records(views)
        assert read_trained_target_views(path) == views

    def test_checkpoint_hyperparameters_rebuild_the_module_and_its_views(self, tmp_path) -> None:
        views = {"human": _view()}
        module = BaseLightningModule(**_module_config())
        module.set_trained_target_views(views)
        path = tmp_path / "model.ckpt"
        _save_checkpoint(module, path)

        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        restored = BaseLightningModule(**checkpoint["hyper_parameters"])

        assert restored.trained_target_views == views
        assert restored.model.trained_target_views == views

    def test_a_legacy_checkpoint_still_loads_and_reports_unknown(self, tmp_path) -> None:
        """Checkpoints written before this field must keep loading unchanged."""
        module = BaseLightningModule(**_module_config())
        hparams = dict(module.hparams)
        del hparams["trained_target_views"]
        path = tmp_path / "legacy.ckpt"
        torch.save({"state_dict": module.state_dict(), "hyper_parameters": hparams}, path)

        restored = BaseLightningModule(**torch.load(path, map_location="cpu", weights_only=False)["hyper_parameters"])

        assert restored.trained_target_views is None
        assert restored.model.trained_target_views is None
        assert read_trained_target_views(path) is None

    def test_missing_checkpoint_file_is_unknown_not_a_crash(self, tmp_path) -> None:
        assert read_trained_target_views(tmp_path / "absent.ckpt") is None


class TestModelCarrier:
    def test_a_model_reports_unknown_views_by_default(self) -> None:
        assert TinyModel(target_names=["t0"]).trained_target_views is None

    def test_attaching_from_a_checkpoint_populates_the_carrier(self, tmp_path) -> None:
        views = {"human": _view()}
        module = BaseLightningModule(**_module_config())
        module.set_trained_target_views(views)
        path = tmp_path / "model.ckpt"
        _save_checkpoint(module, path)

        model = attach_trained_target_views(TinyModel(target_names=["t0", "t1"]), path)

        assert model.trained_target_views == views

    def test_attaching_from_a_legacy_checkpoint_leaves_views_unknown(self, tmp_path) -> None:
        module = BaseLightningModule(**_module_config())
        hparams = dict(module.hparams)
        del hparams["trained_target_views"]
        path = tmp_path / "legacy.ckpt"
        torch.save({"state_dict": module.state_dict(), "hyper_parameters": hparams}, path)

        model = attach_trained_target_views(TinyModel(target_names=["t0", "t1"]), path)

        assert model.trained_target_views is None

    def test_legacy_checkpoint_preserves_existing_model_views(self, tmp_path) -> None:
        views = {"human": _view()}
        module = BaseLightningModule(**_module_config())
        hparams = dict(module.hparams)
        del hparams["trained_target_views"]
        path = tmp_path / "legacy.ckpt"
        torch.save({"state_dict": module.state_dict(), "hyper_parameters": hparams}, path)
        model = TinyModel(target_names=["t0", "t1"])
        model.set_trained_target_views(views)

        attached = attach_trained_target_views(model, path)

        assert attached.trained_target_views == views


class _PassThroughAdapter(BaseAdapter):
    """Smallest adapter: replaces the head width, delegates everything else."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.zeros(x.shape[0], _OUTPUT_BINS, self.new_num_tracks)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        return self.forward(x[..., 0])


class TestPretrainedProvenanceSurvivesFinetuning:
    """A fresh finetuning run has no recorded views of its own, but its model does."""

    def test_module_falls_back_to_the_loaded_models_carrier(self) -> None:
        views = {"human": _view()}
        module = BaseLightningModule(**_module_config())
        module.model.set_trained_target_views(views)

        assert module.hparams["trained_target_views"] is None
        assert module.trained_target_views == views

    def test_binding_the_runs_views_takes_precedence(self) -> None:
        pretrained = {"human": _view(track_names=("t0", "t1"))}
        current = {"human": _view(track_names=("u0", "u1"))}
        module = BaseLightningModule(**_module_config())
        module.model.set_trained_target_views(pretrained)

        module.set_trained_target_views(current)

        assert module.trained_target_views == current

    def test_an_adapter_delegates_the_wrapped_models_views(self) -> None:
        """adapter=null and a replacement head alike keep the pretrained provenance."""
        views = {"human": _view()}
        pretrained = TinyModel(target_names=["t0", "t1"])
        pretrained.set_trained_target_views(views)

        assert _PassThroughAdapter(pretrained, num_tracks=3).trained_target_views == views

    def test_views_bound_on_the_adapter_win_over_the_wrapped_model(self) -> None:
        pretrained = TinyModel(target_names=["t0", "t1"])
        pretrained.set_trained_target_views({"human": _view(track_names=("t0", "t1"))})
        adapter = _PassThroughAdapter(pretrained, num_tracks=2)
        current = {"human": _view(track_names=("u0", "u1"))}

        adapter.set_trained_target_views(current)

        assert adapter.trained_target_views == current

    def test_an_adapter_over_unknown_provenance_stays_unknown(self) -> None:
        assert _PassThroughAdapter(TinyModel(target_names=["t0"]), num_tracks=2).trained_target_views is None
