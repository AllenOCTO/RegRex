"""Dataset/loading ownership and isolated evaluation composition."""

from pathlib import Path

import pandas as pd
import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate
from omegaconf import OmegaConf

from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.evaluation import evaluator
from regrex.evaluation.evaluator import _resolve_data_config
from regrex.evaluation.manifest import EvaluationManifest
from regrex.evaluation.prepare_manifest import build_stage1_entry, prepare_evaluation_manifest
from tests.data.store_helpers import make_store

CONF = Path(__file__).resolve().parents[2] / "conf"
PAIRS = [
    ("single_species", "profile"),
    ("single_species", "scalar"),
    ("single_species", "profile_small_batch"),
    ("single_species_specific", "scalar_specific"),
    ("demo/single_species", "demo/default"),
    ("demo/single_species_scalar_output", "demo/default"),
    ("demo/multi_species", "demo/multi_species"),
    ("basenji_barnyard_131k", "published"),
    ("enformer_barnyard", "published"),
    ("borzoi_paper", "published"),
]


@pytest.mark.parametrize(("dataset", "datamodule"), PAIRS)
def test_dataset_loading_ownership(dataset: str, datamodule: str) -> None:
    identity = OmegaConf.load(CONF / "data" / f"{dataset}.yaml")
    loading = OmegaConf.load(CONF / "datamodule" / f"{datamodule}.yaml")
    assert set(identity) == {"zarr_root", "species", "mode"}
    assert not set(identity) & set(loading)
    cfg = _resolve_data_config(dataset, seed=37, datamodule=datamodule)
    assert cfg._target_ == "regrex.data.loading.lightning_datamodule.ZarrDataModule"
    assert cfg.seed == 37
    assert "datamodule" not in cfg


def test_named_group_and_key_overrides() -> None:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(
            config_name="config_train",
            overrides=[
                "data=demo/single_species_scalar_output",
                "datamodule=scalar",
                "data.batch_size=7",
                "data.num_workers=0",
                "seed=91",
            ],
        )
    assert cfg.data.batch_size == 7
    assert cfg.data.num_workers == 0
    assert cfg.data.seed == 91
    assert OmegaConf.to_container(cfg, resolve=False)["data"]["seed"] == "${seed}"
    assert cfg.data.split_config.val_chroms == ["chr8", "chr18"]
    assert "samples_per_specie" not in cfg.data
    assert "datamodule" not in cfg


@pytest.mark.parametrize(("datamodule", "batch_size"), [("profile", 12), ("scalar", 1024), ("profile_small_batch", 8)])
def test_profile_loading_variants(datamodule: str, batch_size: int) -> None:
    cfg = _resolve_data_config("single_species", 37, datamodule)
    assert cfg.batch_size == batch_size
    assert cfg.augmentations == ["reverse_complement"]
    assert cfg.split_config == {
        "method": "chromosome",
        "train_chroms": "auto",
        "val_chroms": ["chr8", "chr18"],
        "test_chroms": [],
    }
    assert "samples_per_specie" not in cfg


@pytest.mark.parametrize(
    ("dataset", "datamodule"), [("demo/multi_species", "demo/multi_species"), ("borzoi_paper", "published")]
)
def test_annotation_splits_have_no_chromosome_keys(dataset: str, datamodule: str) -> None:
    cfg = _resolve_data_config(dataset, 37, datamodule)
    assert cfg.split_config == {"method": "annotation"}
    assert "samples_per_specie" in cfg and cfg.samples_per_specie is None
    if datamodule == "published":
        assert cfg.augmentations[0].stochastic_shift == {"max_shift": 3, "p_no_shift": 0.142857}
        assert cfg.species == ["human", "mouse"]
    else:
        assert cfg.augmentations == ["reverse_complement"]
        assert cfg.species == ["Homo_sapiens", "Macaca_mulatta", "Callithrix_jacchus"]


def test_specificity_loading_has_no_augmentation_key() -> None:
    cfg = _resolve_data_config("single_species_specific", 37, "scalar_specific")
    assert "augmentations" not in cfg
    assert "samples_per_specie" not in cfg
    assert cfg.species == "mouse"
    assert cfg.split_config.specificity_filter == {"enabled": True, "apply_to": ["train", "val", "test"]}


@pytest.mark.parametrize("dataset", ["lentimpra", "sequence_classification"])
def test_complete_table_data_configs(dataset: str) -> None:
    expected = OmegaConf.create({"seed": 37, "data": OmegaConf.load(CONF / "data" / f"{dataset}.yaml")})
    cfg = _resolve_data_config(dataset, seed=37)
    assert OmegaConf.to_container(cfg, resolve=True) == OmegaConf.to_container(expected.data, resolve=True)
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        composed = compose(config_name="config_train", overrides=[f"data={dataset}", "~datamodule", "seed=37"])
    assert OmegaConf.to_container(composed.data, resolve=True) == OmegaConf.to_container(cfg, resolve=True)
    with pytest.raises(ValueError, match="already defines a datamodule"):
        _resolve_data_config(dataset, 37, "profile")


def test_dataset_only_selection_requires_loading_preset(caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(ValueError, match="explicit datamodule"):
        _resolve_data_config("demo/single_species", seed=37)
    assert "demo/single_species" in caplog.text


def test_unpackaged_datamodule_yaml_names_missing_directive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A loading preset without ``# @package data`` lands under ``cfg.datamodule`` and is reported as such."""
    (tmp_path / "datamodule").mkdir()
    (tmp_path / "datamodule" / "unpackaged.yaml").write_text(
        "_target_: regrex.data.loading.lightning_datamodule.ZarrDataModule\nbatch_size: 4\n"
    )
    real_compose = evaluator._compose_config
    monkeypatch.setattr(
        evaluator,
        "_compose_config",
        lambda overrides: real_compose(overrides=[*overrides, f"hydra.searchpath=[file://{tmp_path}]"]),
    )
    with pytest.raises(ValueError, match="must start with '# @package data'"):
        _resolve_data_config("demo/single_species", 37, "unpackaged")
    assert "datamodule=unpackaged" in caplog.text
    cfg = _resolve_data_config("demo/single_species", 37, "demo/default")
    assert cfg._target_ == "regrex.data.loading.lightning_datamodule.ZarrDataModule"


def test_composition_preserves_active_hydra_state() -> None:
    previous_runtime = HydraConfig.instance().cfg
    try:
        with initialize_config_dir(config_dir=str(CONF), version_base=None):
            app = compose(config_name="config_train", overrides=["seed=91"], return_hydra_config=True)
            HydraConfig.instance().set_config(app)
            active = GlobalHydra.instance().hydra
            runtime = HydraConfig.instance().cfg
            snapshot = OmegaConf.to_container(app, resolve=False)
            cfg = _resolve_data_config("demo/single_species", 37, "demo/default")
            assert cfg.seed == 37
            with pytest.raises(ValueError, match="Cannot compose evaluation"):
                _resolve_data_config("demo/single_species", 37, "missing_loading_preset")
            assert GlobalHydra.instance().hydra is active
            assert HydraConfig.instance().cfg is runtime
            assert OmegaConf.to_container(app, resolve=False) == snapshot
            assert compose(config_name="config_train", overrides=["seed=91"]).data.seed == 91
    finally:
        HydraConfig.instance().cfg = previous_runtime


def test_composed_datamodule_sets_up_synthetic_store(tmp_path: Path) -> None:
    sequences = pd.DataFrame(
        {
            "id": ["train", "val", "test"],
            "chromosome": ["chr20", "chr21", "chr22"],
            "start": [0, 0, 0],
            "end": [8, 8, 8],
        }
    )
    cfg = _resolve_data_config("demo/single_species", 37, "demo/default")
    cfg.zarr_root = make_store(tmp_path / "data.zarr", species=cfg.species, sequences=sequences, seed=cfg.seed)
    cfg.num_workers = 0
    datamodule = instantiate(cfg)
    assert isinstance(datamodule, ZarrDataModule)
    datamodule.setup()
    assert len(datamodule.train_dataset) == 1
    assert len(datamodule.val_dataset) == 1
    assert len(datamodule.test_dataset) == 1


def test_prepared_manifest_loading_selectors(tmp_path: Path) -> None:
    entries = [
        build_stage1_entry("demo/single_species"),
        build_stage1_entry("single_species", datamodule="scalar"),
        build_stage1_entry("lentimpra", datamodule=None),
    ]
    output = tmp_path / "manifest.yaml"
    prepare_evaluation_manifest(entries, output, shared={"model": "model.ckpt", "datamodule": "demo/default"})
    manifest = EvaluationManifest.from_config(OmegaConf.load(output))
    assert [entry.datamodule for entry in manifest.entries] == ["demo/default", "scalar", None]
    assert "datamodule" not in build_stage1_entry("lentimpra")


@pytest.mark.parametrize("value", ["", " ", 3, ["toy"]])
def test_manifest_and_helper_reject_invalid_loading_selector(value: object) -> None:
    with pytest.raises(ValueError, match="datamodule.*non-empty string"):
        build_stage1_entry("single_species", datamodule=value)
    with pytest.raises(ValueError, match="datamodule.*non-empty string"):
        EvaluationManifest.from_config(
            {"manifest": {"model": "model.ckpt", "dataset": "single_species", "datamodule": value, "entries": [{}]}}
        )
