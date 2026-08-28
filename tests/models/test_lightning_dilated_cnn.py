"""Tests for BaseLightningModule with a DilatedCNN _target_ config."""

from collections.abc import Mapping
from types import SimpleNamespace

import pytest
import torch
from omegaconf import DictConfig, ListConfig
from torch import Tensor

from regrex.data.target_processing import TargetPipeline
from regrex.data.target_transforms import BorzoiSquashedScale, SoftClipParams
from regrex.models.lightning_module import BaseLightningModule
from regrex.utils.sequence_encoding import NUM_BASES

# ---------------------------------------------------------------------------
# Mock model – replaces DilatedCNN during tests to avoid slow computation
# ---------------------------------------------------------------------------


class MockDilatedCNN(torch.nn.Module):
    """
    Mock DilatedCNN for testing.
    Mimics the real model's interface without heavy computation.
    """

    def __init__(self, *, target_names, num_classes, **_kwargs):
        super().__init__()
        self._target_names = target_names
        self.dummy_param = torch.nn.Parameter(torch.randn(1))
        self._num_classes = num_classes

        if isinstance(target_names, Mapping):
            self._num_tracks = {sp: len(names) for sp, names in target_names.items()}
        else:
            self._num_tracks = num_classes

    @property
    def target_names(self):
        return self._target_names

    @target_names.setter
    def target_names(self, v):
        self._target_names = v

    @property
    def input_length(self):
        return 1024

    @property
    def bin_size(self):
        return 1

    @property
    def output_bins(self):
        return 1

    def forward(self, seq):
        B = seq.size(0)
        if isinstance(self._num_tracks, Mapping):
            return {sp: torch.randn(B, 1, n) for sp, n in self._num_tracks.items()}
        return torch.randn(B, 1, self._num_tracks)


def _mock_create_dilated_cnn(target_names, *, species_list=None, **model_config):
    """Drop-in replacement for create_dilated_cnn used by BaseLightningModule."""
    if isinstance(target_names, dict):
        nc = sum(len(v) for v in target_names.values())
    else:
        nc = len(target_names)
    return MockDilatedCNN(target_names=target_names, num_classes=nc, **model_config)


@pytest.fixture(autouse=True)
def patch_create(monkeypatch):
    """Patch create_dilated_cnn so tests don't build the real model."""
    monkeypatch.setattr(
        "regrex.models.dilated_cnn.create_dilated_cnn",
        _mock_create_dilated_cnn,
    )


# ---------------------------------------------------------------------------
# Config fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def single_species_config():
    return {
        "mode": "single-species",
        "species": "human",
        "target_names": [f"track_{i}" for i in range(10)],
        "model_config": {
            "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
            "seq_len": 1024,
            "output_length": 1,
        },
        "optimizer_config": {"_target_": "torch.optim.Adam", "lr": 1e-4},
        "scheduler_config": {
            "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
            "mode": "min",
            "patience": 5,
        },
        "loss_fn_config": {"_target_": "torch.nn.MSELoss"},
        "learning_rate": 1e-4,
        "train_metrics_config": [{"_target_": "regrex.training.metrics.PearsonCorrMeanAcrossBatchPerTarget"}],
        "val_metrics_config": [
            {"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"},
            {"_target_": "regrex.training.metrics.MaskedMeanSquaredError"},
            {"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"},
        ],
    }


@pytest.fixture
def multi_species_config():
    return {
        "mode": "multi-species",
        "species": ["human", "mouse"],
        "target_names": {
            "human": [f"human_track_{i}" for i in range(10)],
            "mouse": [f"mouse_track_{i}" for i in range(8)],
        },
        "model_config": {
            "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
            "seq_len": 1024,
            "output_length": 1,
        },
        "optimizer_config": {"_target_": "torch.optim.Adam", "lr": 1e-4},
        "scheduler_config": {
            "_target_": "torch.optim.lr_scheduler.StepLR",
            "step_size": 10,
            "gamma": 0.1,
        },
        "loss_fn_config": {"_target_": "torch.nn.MSELoss"},
        "learning_rate": 1e-4,
        "train_metrics_config": [{"_target_": "regrex.training.metrics.PearsonCorrMeanAcrossBatchPerTarget"}],
        "val_metrics_config": [
            {"_target_": "regrex.training.metrics.MaskedMeanAbsoluteError"},
            {"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"},
        ],
    }


@pytest.fixture
def sample_single_batch():
    return {
        "seq": torch.randint(0, NUM_BASES, (4, 1024)),
        "target": torch.randn(4, 1, 10),
        "mask": torch.ones(4, 1, 10, dtype=torch.bool),
    }


@pytest.fixture
def sample_multi_batch():
    return {
        "human": {
            "seq": torch.randint(0, NUM_BASES, (4, 1024)),
            "target": torch.randn(4, 1, 10),
            "mask": torch.ones(4, 1, 10, dtype=torch.bool),
        },
        "mouse": {
            "seq": torch.randint(0, NUM_BASES, (4, 1024)),
            "target": torch.randn(4, 1, 8),
            "mask": torch.ones(4, 1, 8, dtype=torch.bool),
        },
    }


# ---------------------------------------------------------------------------
# Tests against BaseLightningModule with DilatedCNN _target_ config
# ---------------------------------------------------------------------------


class TestInitialization:
    def test_single_species_init(self, single_species_config):
        module = BaseLightningModule(**single_species_config)
        assert module.mode == "single-species"
        assert module.species == ["human"]
        assert module.learning_rate == 1e-4
        assert module.model is not None

    def test_multi_species_init(self, multi_species_config):
        module = BaseLightningModule(**multi_species_config)
        assert module.mode == "multi-species"
        assert set(module.species) == {"human", "mouse"}

    def test_hyperparameters_saved(self, single_species_config):
        module = BaseLightningModule(**single_species_config)
        assert hasattr(module, "hparams")
        assert module.hparams.learning_rate == 1e-4

    def test_species_list_conversion(self, single_species_config):
        module = BaseLightningModule(**single_species_config)
        assert isinstance(module.species, list)
        assert len(module.species) == 1

    def test_with_omegaconf_listconfig(self, multi_species_config):
        multi_species_config["species"] = ListConfig(["human", "mouse"])
        module = BaseLightningModule(**multi_species_config)
        assert set(module.species) == {"human", "mouse"}


class TestForward:
    def test_single_species_forward(self, single_species_config):
        module = BaseLightningModule(**single_species_config)
        seq = torch.randint(0, NUM_BASES, (4, 1024))
        output = module(seq)
        assert isinstance(output, Tensor)
        assert output.shape == (4, 1, 10)

    def test_multi_species_forward(self, multi_species_config):
        module = BaseLightningModule(**multi_species_config)
        seq = torch.randint(0, NUM_BASES, (4, 1024))
        output = module(seq)
        assert isinstance(output, dict)
        assert "human" in output
        assert "mouse" in output


class TestTrainingStep:
    def test_single_species_training_step(self, single_species_config, sample_single_batch):
        module = BaseLightningModule(**single_species_config)
        loss = module.training_step(sample_single_batch, 0)
        assert isinstance(loss, Tensor)
        assert loss.ndim == 0
        assert loss.item() >= 0

    def test_multi_species_training_step(self, multi_species_config, sample_multi_batch):
        module = BaseLightningModule(**multi_species_config)
        loss = module.training_step(sample_multi_batch, 0)
        assert isinstance(loss, Tensor)
        assert loss.ndim == 0

    def test_training_logs_metrics(self, single_species_config, sample_single_batch):
        module = BaseLightningModule(**single_species_config)
        logged = {}
        module.log = lambda name, value, **kw: logged.update({name: value})
        module.training_step(sample_single_batch, 0)
        assert "train__loss" in logged
        assert "train__corr" in logged

    def test_cross_species_not_implemented(self, single_species_config):
        single_species_config["mode"] = "cross-species"
        module = BaseLightningModule(**single_species_config)
        batch = {"seq": torch.randn(4, 1024), "target": torch.randn(4, 1, 10)}
        with pytest.raises(NotImplementedError):
            module.training_step(batch, 0)


class TestValidationStep:
    def test_single_species(self, single_species_config, sample_single_batch):
        module = BaseLightningModule(**single_species_config)
        loss = module.validation_step(sample_single_batch, 0)
        assert isinstance(loss, Tensor)
        assert loss.ndim == 0

    def test_multi_species(self, multi_species_config, sample_multi_batch):
        module = BaseLightningModule(**multi_species_config)
        loss = module.validation_step(sample_multi_batch, 0)
        assert isinstance(loss, Tensor)
        assert loss.ndim == 0


class TestConfigureOptimizers:
    def test_optimizer_creation(self, single_species_config):
        single_species_config["optimizer_config"] = DictConfig(single_species_config["optimizer_config"])
        single_species_config["scheduler_config"] = DictConfig(single_species_config["scheduler_config"])
        module = BaseLightningModule(**single_species_config)
        opt_cfg = module.configure_optimizers()
        assert "optimizer" in opt_cfg
        assert isinstance(opt_cfg["optimizer"], torch.optim.Adam)

    def test_scheduler_configuration(self, single_species_config):
        single_species_config["optimizer_config"] = DictConfig(single_species_config["optimizer_config"])
        single_species_config["scheduler_config"] = DictConfig(single_species_config["scheduler_config"])
        module = BaseLightningModule(**single_species_config)
        opt_cfg = module.configure_optimizers()
        assert "lr_scheduler" in opt_cfg
        assert opt_cfg["lr_scheduler"]["monitor"] == "val__loss"

    def test_step_based_scheduler(self, single_species_config):
        single_species_config["optimizer_config"] = DictConfig(single_species_config["optimizer_config"])
        single_species_config["scheduler_config"] = DictConfig(
            {
                "_target_": "torch.optim.lr_scheduler.StepLR",
                "step_size": 10,
                "gamma": 0.1,
            }
        )
        module = BaseLightningModule(**single_species_config)
        opt_cfg = module.configure_optimizers()
        assert opt_cfg["lr_scheduler"]["interval"] == "step"

    def test_different_optimizer(self, single_species_config):
        single_species_config["optimizer_config"] = DictConfig(
            {
                "_target_": "torch.optim.SGD",
                "lr": 1e-3,
                "momentum": 0.9,
            }
        )
        single_species_config["scheduler_config"] = DictConfig(single_species_config["scheduler_config"])
        module = BaseLightningModule(**single_species_config)
        opt_cfg = module.configure_optimizers()
        assert isinstance(opt_cfg["optimizer"], torch.optim.SGD)


class TestEdgeCases:
    def test_partial_masking(self, single_species_config):
        module = BaseLightningModule(**single_species_config)
        batch = {
            "seq": torch.randint(0, NUM_BASES, (4, 1024)),
            "target": torch.randn(4, 1, 10),
            "mask": torch.rand(4, 1, 10) > 0.5,
        }
        loss = module.training_step(batch, 0)
        assert isinstance(loss, Tensor)


class TestLightningIntegration:
    def test_required_methods(self, single_species_config):
        module = BaseLightningModule(**single_species_config)
        for method in ["forward", "training_step", "validation_step", "configure_optimizers"]:
            assert hasattr(module, method) and callable(getattr(module, method))

    def test_state_dict_save_load(self, single_species_config):
        m1 = BaseLightningModule(**single_species_config)
        m2 = BaseLightningModule(**single_species_config)
        m2.load_state_dict(m1.state_dict())
        for p1, p2 in zip(m1.parameters(), m2.parameters(), strict=True):
            assert torch.allclose(p1, p2)


class TestMultiSpeciesSpecific:
    def test_loss_aggregation(self, multi_species_config, sample_multi_batch):
        module = BaseLightningModule(**multi_species_config)
        logged = {}
        module.log = lambda name, value, **kw: logged.update({name: value})
        module.training_step(sample_multi_batch, 0)
        assert "train__loss__human" in logged
        assert "train__loss__mouse" in logged
        assert "train__loss" in logged

    def test_per_species_correlations(self, multi_species_config, sample_multi_batch):
        module = BaseLightningModule(**multi_species_config)
        logged = {}
        module.log = lambda name, value, **kw: logged.update({name: value})
        module.training_step(sample_multi_batch, 0)
        assert "train__corr__human" in logged
        assert "train__corr__mouse" in logged

    def test_multi_species_val_metrics_logged(self, multi_species_config, sample_multi_batch):
        """Validation metrics should be computed per species at epoch end."""
        module = BaseLightningModule(**multi_species_config)
        logged = {}
        module.log = lambda name, value, **kw: logged.update({name: value})

        # Simulate a validation epoch: accumulate then compute
        module.validation_step(sample_multi_batch, 0)
        module.on_validation_epoch_end()

        # Check per-species val metrics exist
        assert "val__mae__human" in logged
        assert "val__mae__mouse" in logged
        assert "val__corr__human" in logged
        assert "val__corr__mouse" in logged

    def test_multi_species_train_per_target_keys(self, multi_species_config, sample_multi_batch):
        """Per-target metrics should include species and target name in key."""
        # Use the per-target metric for train
        multi_species_config["train_metrics_config"] = [
            {"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"},
        ]
        module = BaseLightningModule(**multi_species_config)
        logged = {}
        module.log = lambda name, value, **kw: logged.update({name: value})
        module.training_step(sample_multi_batch, 0)

        # Per-target keys include species and target name
        assert "train__corr__human__human_track_0" in logged
        assert "train__corr__mouse__mouse_track_0" in logged
        # Mean keys per species
        assert "train__corr__human" in logged
        assert "train__corr__mouse" in logged


class TestLossFunctionIntegration:
    @pytest.mark.parametrize(
        "loss_cfg",
        [
            {"_target_": "torch.nn.MSELoss"},
            {"_target_": "torch.nn.L1Loss"},
            {"_target_": "torch.nn.SmoothL1Loss"},
        ],
    )
    def test_different_loss_functions(self, single_species_config, loss_cfg):
        single_species_config["loss_fn_config"] = loss_cfg
        module = BaseLightningModule(**single_species_config)
        assert module.loss_fn is not None

    def test_loss_function_applied(self, single_species_config, sample_single_batch):
        module = BaseLightningModule(**single_species_config)
        loss = module.training_step(sample_single_batch, 0)
        assert loss.item() >= 0


class TestSingleTrackPerTargetLogging:
    """Regression: per-target metric logging must work when ``num_tracks == 1``.

    torchmetrics squeezes a size-1 ``compute()`` result to 0-dim, so without the
    ``torch.atleast_1d`` guard the per-target ``result[i]`` / ``value[i]`` logging raises
    ``IndexError``. Single-cell-type MPRA is exactly this case. These fail before the fix.
    """

    @staticmethod
    def _single_track_config():
        return {
            "mode": "single-species",
            "species": "human",
            "target_names": ["track_0"],  # one target -> num_tracks == 1
            "model_config": {
                "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
                "seq_len": 1024,
                "output_length": 1,
            },
            "optimizer_config": {"_target_": "torch.optim.Adam", "lr": 1e-4},
            "scheduler_config": {"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 10, "gamma": 0.1},
            "loss_fn_config": {"_target_": "torch.nn.MSELoss"},
            "learning_rate": 1e-4,
            # Per-target metric (is_per_target=True) on train and val exercises the
            # single-track indexing path in both logging sites.
            "train_metrics_config": [{"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"}],
            "val_metrics_config": [{"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"}],
        }

    @staticmethod
    def _batch():
        return {
            "seq": torch.randint(0, NUM_BASES, (4, 1024)),
            "target": torch.randn(4, 1, 1),
            "mask": torch.ones(4, 1, 1, dtype=torch.bool),
        }

    def test_train_step_single_track(self):
        module = BaseLightningModule(**self._single_track_config())
        logged: dict = {}
        module.log = lambda name, value, **kw: logged.update({name: value})
        module.training_step(self._batch(), 0)
        assert "train__corr__track_0" in logged
        assert "train__corr" in logged

    def test_val_epoch_end_single_track(self):
        module = BaseLightningModule(**self._single_track_config())
        logged: dict = {}
        module.log = lambda name, value, **kw: logged.update({name: value})
        module.validation_step(self._batch(), 0)
        module.on_validation_epoch_end()
        assert "val__corr__track_0" in logged
        assert "val__corr" in logged

    def test_multi_species_single_track_per_species(self):
        cfg = {
            "mode": "multi-species",
            "species": ["human", "mouse"],
            "target_names": {"human": ["h0"], "mouse": ["m0"]},  # one track per species
            "model_config": {
                "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
                "seq_len": 1024,
                "output_length": 1,
            },
            "optimizer_config": {"_target_": "torch.optim.Adam", "lr": 1e-4},
            "scheduler_config": {"_target_": "torch.optim.lr_scheduler.StepLR", "step_size": 10, "gamma": 0.1},
            "loss_fn_config": {"_target_": "torch.nn.MSELoss"},
            "learning_rate": 1e-4,
            "train_metrics_config": [{"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"}],
            "val_metrics_config": [{"_target_": "regrex.training.metrics.PearsonCorrAcrossBatchPerTarget"}],
        }

        def _sp_batch():
            return {
                "seq": torch.randint(0, NUM_BASES, (4, 1024)),
                "target": torch.randn(4, 1, 1),
                "mask": torch.ones(4, 1, 1, dtype=torch.bool),
            }

        module = BaseLightningModule(**cfg)
        logged: dict = {}
        module.log = lambda name, value, **kw: logged.update({name: value})
        module.training_step({"human": _sp_batch(), "mouse": _sp_batch()}, 0)
        assert "train__corr__human__h0" in logged
        assert "train__corr__mouse__m0" in logged


# ---------------------------------------------------------------------------
# Target-pipeline binding in setup()
# ---------------------------------------------------------------------------


def _pipeline_for(track_names):
    """A Borzoi squashed-scale pipeline over the given tracks."""
    c = len(track_names)
    params = SoftClipParams(
        clip=torch.full((c,), 64.0, dtype=torch.float64),
        clip_soft=torch.full((c,), 8.0, dtype=torch.float64),
        scale=torch.ones(c, dtype=torch.float64),
        power=torch.ones(c, dtype=torch.float64),
        sum_stat=("mean",) * c,
        track_names=tuple(track_names),
    )
    return TargetPipeline([BorzoiSquashedScale(params)])


def test_setup_binds_datamodule_pipelines(single_species_config):
    module = BaseLightningModule(**single_species_config)
    pipeline = _pipeline_for(single_species_config["target_names"])
    module._trainer = SimpleNamespace(datamodule=SimpleNamespace(target_pipelines={"human": pipeline}))

    module.setup("fit")

    assert module._target_pipelines == {"human": pipeline}


def test_setup_clears_pipelines_when_reattached_to_a_plain_datamodule(single_species_config):
    """A reused module must reflect the current datamodule, not keep the previous pipelines.

    Regression: setup() returned early when the new datamodule had no pipelines, leaving
    the module still processing targets with a pipeline that no longer applies.
    """
    module = BaseLightningModule(**single_species_config)
    pipeline = _pipeline_for(single_species_config["target_names"])
    module._trainer = SimpleNamespace(datamodule=SimpleNamespace(target_pipelines={"human": pipeline}))
    module.setup("fit")
    assert module._target_pipelines

    # target_processing=null datamodule, then one that is not a ZarrDataModule at all.
    module._trainer = SimpleNamespace(datamodule=SimpleNamespace(target_pipelines={}))
    module.setup("fit")
    assert module._target_pipelines == {}

    module.setup("fit")
    module._trainer = SimpleNamespace(datamodule=None)
    module.setup("fit")
    assert module._target_pipelines == {}


def test_setup_rejects_a_pipeline_whose_tracks_mismatch_the_head(single_species_config):
    module = BaseLightningModule(**single_species_config)
    module._trainer = SimpleNamespace(
        datamodule=SimpleNamespace(target_pipelines={"human": _pipeline_for(["other_0", "other_1"])})
    )

    with pytest.raises(ValueError, match="misaligned"):
        module.setup("fit")
    # A rejected binding must not leave a partially applied state behind.
    assert module._target_pipelines == {}
