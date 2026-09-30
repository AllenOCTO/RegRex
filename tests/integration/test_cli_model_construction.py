"""Model construction through ``regrex/train.py``: data length, resolved head, reload.

Runs the packaged finetune configs end to end on synthetic tables with small stand-in
backbones (an AlphaGenome whose encoder is a 128-bp ceil-binning stub, and a small
DilatedCNN), and builds the multi-species toy training config on a synthetic store. This
is wiring evidence for the CLI: the real AlphaGenome encoder geometry is covered by
``tests/models/test_alphagenome_encoder_geometry.py``.
"""

from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict

import regrex.train as train_module
from regrex.models.alphagenome import ALPHAGENOME_ENCODER_CHANNELS, AlphaGenomeWrapper
from regrex.models.dilated_cnn import DilatedCNN
from regrex.models.head_adapters import DilatedCNNAdapter
from regrex.models.head_builder import AttachedHeadModel
from regrex.models.lightning_module import BaseLightningModule
from tests.data.store_helpers import make_store

CONF = Path(__file__).resolve().parents[2] / "conf"
_MPRA_LENGTH = 281
_CLS_LENGTH = 200
_RUNTIME_OVERRIDES = [
    "trainer.accelerator=cpu",
    "trainer.devices=1",
    "trainer.precision=32",
    "trainer.max_epochs=1",
    "trainer.log_every_n_steps=1",
    "trainer.enable_progress_bar=false",
    "trainer.enable_model_summary=false",
    "data.num_workers=0",
    "data.pin_memory=false",
    "data.batch_size=8",
    "data.drop_last=false",
    "matmul_precision=null",
]


class _ProjectedBinnedEncoder(nn.Module):
    """Encoder stand-in with AlphaGenome's geometry: (B, L, 4) -> ((B, 1536, ceil(L / 128)), None)."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(4, ALPHAGENOME_ENCODER_CHANNELS)

    def forward(self, x: torch.Tensor):
        h = self.proj(x).transpose(1, 2)
        return nn.functional.max_pool1d(h, kernel_size=128, stride=128, ceil_mode=True), None


class _TinyAlphaGenome(nn.Module):
    def __init__(self, **_kwargs) -> None:
        super().__init__()
        self.encoder = _ProjectedBinnedEncoder()
        self.tower = nn.Linear(2, 2)


def load_tiny_alphagenome() -> AlphaGenomeWrapper:
    """Checkpoint-loader stand-in; ``regrex.models.alphagenome.AlphaGenome`` is patched in the test."""
    return AlphaGenomeWrapper()


def load_tiny_dilated_cnn() -> DilatedCNN:
    """Checkpoint-loader stand-in: the packaged DilatedCNN config at a small width."""
    config = OmegaConf.to_container(OmegaConf.load(CONF / "model" / "dilated_cnn.yaml"))
    config.update(
        target_names=["pretrained_0"],
        input_length=_CLS_LENGTH,
        first_conv_filters=8,
        first_conv_filter_size=5,
        n_dil_layers=1,
        num_filters=8,
    )
    return hydra.utils.instantiate(config, _recursive_=False, _convert_="all")


def _sequences(rng: np.random.Generator, n: int, length: int) -> list[str]:
    return ["".join(rng.choice(list("ACGT"), size=length)) for _ in range(n)]


def _run_cli(config_name: str, overrides: list[str], loader: str, output_dir: Path) -> None:
    """Compose a packaged config, swap in a stand-in loader, and run ``train.main``."""
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(config_name=config_name, overrides=_RUNTIME_OVERRIDES + overrides, return_hydra_config=True)
    with open_dict(cfg):
        cfg.hydra.runtime.output_dir = str(output_dir)
        cfg.finetuning.pretrained_model = {"_target_": f"{__name__}.{loader}"}
        cfg.logger = None  # no W&B
    HydraConfig.instance().set_config(cfg)
    try:
        train_module.main(cfg)
    finally:
        HydraConfig.instance().cfg = None


def _reload_without_data(checkpoint_path: Path) -> tuple[dict, BaseLightningModule]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    hyper_parameters = checkpoint["hyper_parameters"]
    module = BaseLightningModule(**hyper_parameters)
    module.load_state_dict(checkpoint["state_dict"])
    return hyper_parameters, module.eval()


@pytest.fixture
def tiny_alphagenome(monkeypatch):
    monkeypatch.setattr("regrex.models.alphagenome.AlphaGenome", _TinyAlphaGenome)


@pytest.fixture
def captured_modules(monkeypatch) -> list[BaseLightningModule]:
    """Record the modules train.py trains (Stage 1 construction and the Stage 2 result)."""
    modules: list[BaseLightningModule] = []

    class _Recording(BaseLightningModule):
        def __init__(self, *args, **kwargs) -> None:
            super().__init__(*args, **kwargs)
            modules.append(self)

    original_second_stage = train_module.run_second_stage

    def _second_stage(**kwargs):
        model, trainer = original_second_stage(**kwargs)
        modules.append(model)
        return model, trainer

    monkeypatch.setattr(train_module, "BaseLightningModule", _Recording)
    monkeypatch.setattr(train_module, "run_second_stage", _second_stage)
    return modules


def test_mpra_cli_saves_data_length_and_resolved_head(tmp_path, tiny_alphagenome, captured_modules):
    rng = np.random.default_rng(0)
    table = pd.DataFrame(
        {
            "seq": _sequences(rng, 24, _MPRA_LENGTH),
            "mean_value": rng.normal(size=24),
            "split": ["train"] * 16 + ["val"] * 4 + ["test"] * 4,
        }
    )
    table.to_csv(tmp_path / "mpra.csv", index=False)

    _run_cli(
        "config_finetune_alphagenome_mpra",
        [f"data.table_path={tmp_path / 'mpra.csv'}", "two_stage.second_stage_epochs=1"],
        "load_tiny_alphagenome",
        tmp_path,
    )

    stage1_path, stage2_path = (
        sorted(tmp_path.glob("checkpoints/*.ckpt")),
        sorted(tmp_path.glob("checkpoints/stage2/*.ckpt")),
    )
    assert len(stage1_path) == len(stage2_path) == 1
    for checkpoint_path in (stage1_path[0], stage2_path[0]):
        hyper_parameters, reloaded = _reload_without_data(checkpoint_path)
        assert hyper_parameters["input_length"] == _MPRA_LENGTH
        assert hyper_parameters["finetuning_config"]["adapter"] == {
            "_target_": "regrex.models.readout_head.ScalarReadoutHead",
            "attach": "encoder",
            "pooling": {"_target_": "regrex.models.pooling.FlattenPool", "n_bins": 3},
            "hidden_sizes": [1024],
            "dropout": 0.1,
        }
        assert isinstance(reloaded.model, AttachedHeadModel)
        assert reloaded.model.input_length == _MPRA_LENGTH

    trained = captured_modules[-1].eval()  # the Stage 2 module; its last epoch is the saved best
    _hyper_parameters, reloaded = _reload_without_data(stage2_path[0])
    batch = torch.randint(0, 4, (4, _MPRA_LENGTH))
    with torch.no_grad():
        torch.testing.assert_close(reloaded(batch), trained(batch))
    assert reloaded(batch).shape == (4, 1, 1)

    stage1_trainable = {name for name, p in captured_modules[0].model.named_parameters() if p.requires_grad}
    stage2_trainable = {name for name, p in trained.model.named_parameters() if p.requires_grad}
    assert stage1_trainable and all(name.startswith("readout.") for name in stage1_trainable)
    assert stage2_trainable == stage1_trainable | {
        name for name, _ in trained.model.named_parameters() if name.startswith("base_model.model.encoder.")
    }


def test_classification_cli_keeps_checkpoint_length(tmp_path, captured_modules):
    rng = np.random.default_rng(1)
    table = pd.DataFrame(
        {"sequence": _sequences(rng, 30, _CLS_LENGTH), "label": rng.choice(["weak", "strong"], size=30)}
    )
    table.to_csv(tmp_path / "classes.csv", index=False)

    _run_cli(
        "config_finetune_classification_dilated_cnn",
        [
            "name=cls",
            f"data.table_path={tmp_path / 'classes.csv'}",
            "data.sequence_column=sequence",
            "data.label_column=label",
            f"data.input_length={_CLS_LENGTH}",
            "data.splitter.n_splits=3",
        ],
        "load_tiny_dilated_cnn",
        tmp_path,
    )

    (checkpoint_path,) = [path for path in tmp_path.glob("checkpoints/*.ckpt") if path.name != "last.ckpt"]
    hyper_parameters, reloaded = _reload_without_data(checkpoint_path)
    assert hyper_parameters["input_length"] == _CLS_LENGTH
    assert hyper_parameters["finetuning_config"]["adapter"] == {
        "_target_": "regrex.models.head_adapters.DilatedCNNAdapter",
        "disable_output_activation": True,
    }
    assert isinstance(reloaded.model, DilatedCNNAdapter)
    batch = torch.randint(0, 4, (3, _CLS_LENGTH))
    with torch.no_grad():
        assert reloaded(batch).shape == (3, 1, 2)


def test_cli_rejects_data_length_that_differs_from_checkpoint(tmp_path, captured_modules):
    rng = np.random.default_rng(2)
    table = pd.DataFrame({"sequence": _sequences(rng, 12, 180), "label": rng.choice(["a", "b"], size=12)})
    table.to_csv(tmp_path / "classes.csv", index=False)

    with pytest.raises(ValueError, match=r"checkpoint fixes input_length=200; the data input_length is 180"):
        _run_cli(
            "config_finetune_classification_dilated_cnn",
            [
                "name=cls",
                f"data.table_path={tmp_path / 'classes.csv'}",
                "data.sequence_column=sequence",
                "data.label_column=label",
                "data.input_length=180",
                "data.splitter.n_splits=3",
            ],
            "load_tiny_dilated_cnn",
            tmp_path,
        )


def test_multispecies_toy_config_builds_species_keyed_model(tmp_path):
    """Training from scratch on multi-species data keeps its species-keyed output."""
    store = tmp_path / "toy.zarr"
    species = ["human", "mouse"]
    for name, tracks in zip(species, [("h0", "h1"), ("m0",)], strict=True):
        make_store(store, species=name, n_sequences=4, input_length=1024, output_bins=4, track_ids=tracks)
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(
            config_name="config_train",
            overrides=[
                "data=multi_species_toy",
                "datamodule=multi_species_toy",
                f"data.zarr_root={store}",
                f"data.species=[{','.join(species)}]",
                "data.split_config.method=chromosome",
                "+data.split_config.train_chroms=auto",
                "+data.split_config.val_chroms=[]",
                "+data.split_config.test_chroms=[]",
                "data.num_workers=0",
                "model.input_length=1024",
                "model.output_bins=4",
                "model.dim=384",
                "model.depth=1",
                "model.heads=2",
                "+model.target_length=4",  # Enformer crop; EnformerWrapper does not derive it from output_bins
            ],
        )
    datamodule = hydra.utils.instantiate(cfg.data)
    datamodule.setup(stage="train")

    module = BaseLightningModule(
        mode=cfg.mode,
        species=cfg.data.species,
        target_names=datamodule.train_dataset.celltype_names,
        model_config=cfg.model,
        optimizer_config=cfg.optimizer,
        scheduler_config=cfg.scheduler,
        loss_fn_config=cfg.loss,
        learning_rate=cfg.learning_rate,
        train_metrics_config=cfg.metrics.train_metrics,
        val_metrics_config=cfg.metrics.val_metrics,
        finetuning_config=cfg.get("finetuning"),
        input_length=datamodule.input_length,
    )

    assert module.hparams["input_length"] == 1024
    with torch.no_grad():
        output = module(torch.randint(0, 4, (2, 1024)))
    assert isinstance(output, dict)
    assert {name: tuple(prediction.shape) for name, prediction in output.items()} == {
        "human": (2, 4, 2),
        "mouse": (2, 4, 1),
    }
