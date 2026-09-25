"""Composition and dispatch checks for the live interpretation and inference presets."""

from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf

CONF_DIR = Path(__file__).resolve().parents[1] / "conf"
INTERPRETATION_TASKS = (
    "contributions",
    "seqlets",
    "saturation_mutagenesis",
    "marginalization",
    "genomic_region",
)
METHOD_CASES = [("inference", "embeddings")]
METHOD_NAMES = (*INTERPRETATION_TASKS, "embeddings")


@pytest.mark.parametrize("task", INTERPRETATION_TASKS)
def test_interpretation_task_presets(task: str) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config_interpret", overrides=[f"task={task}"])

    expected = OmegaConf.load(CONF_DIR / "task" / f"{task}.yaml")
    assert OmegaConf.to_container(cfg[task], resolve=True) == OmegaConf.to_container(expected[task], resolve=True)
    assert set(cfg) & set(INTERPRETATION_TASKS) == {task}


def test_interpretation_defaults_to_contributions() -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config_interpret")

    assert set(cfg) & set(INTERPRETATION_TASKS) == {"contributions"}


@pytest.mark.parametrize("overrides", [[], ["method=embeddings"]], ids=["default", "explicit-method"])
def test_inference_uses_complete_embeddings_preset(overrides: list[str]) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(
            config_name="config_inference",
            overrides=[*overrides, "data.metadata_columns=[cell_type]"],
        )

    expected = OmegaConf.create({"data": cfg.data, "method": OmegaConf.load(CONF_DIR / "method" / "embeddings.yaml")})
    assert OmegaConf.to_container(cfg.method, resolve=True) == OmegaConf.to_container(expected.method, resolve=True)
    assert cfg.method.name == "embeddings"
    assert cfg.method.layer == "model.transformer"
    assert cfg.method.umap.color_by == cfg.method.tsne.color_by == cfg.method.pca.color_by == ["cell_type"]
    assert cfg.save_embeddings is True


@pytest.mark.parametrize("overrides", [[], ["task=marginalization"]], ids=["default", "explicit-task"])
def test_marginalization_example_selects_one_task(overrides: list[str]) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="example_marginalization", overrides=overrides)
        base = compose(config_name="config_interpret", overrides=["task=marginalization"])

    assert set(cfg) & set(INTERPRETATION_TASKS) == {"marginalization"}
    assert cfg.seed == base.seed
    assert cfg.device == base.device
    assert cfg.species == base.species
    assert cfg.marginalization.motifs == ["GATAA", "CACGTG", "CANNTG", "TATAAA", "CAAT"]
    assert cfg.marginalization.batch_size == 16
    assert cfg.marginalization.position_testing.enabled is True
    assert cfg.marginalization.position_testing.motif_index == base.marginalization.position_testing.motif_index
    assert [position.fraction for position in cfg.marginalization.position_testing.positions] == [0.4, 0.5, 0.6]


@pytest.mark.parametrize(("entrypoint", "method"), METHOD_CASES)
def test_method_presets_are_flat(entrypoint: str, method: str) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name=f"config_{entrypoint}", overrides=[f"method={method}"])

    expected = OmegaConf.create({"data": cfg.data, "method": OmegaConf.load(CONF_DIR / "method" / f"{method}.yaml")})
    assert cfg.method.name == method
    assert OmegaConf.to_container(cfg.method, resolve=True) == OmegaConf.to_container(expected.method, resolve=True)
    assert not set(cfg) & {"task", *METHOD_NAMES}
    assert not set(cfg.method) & set(METHOD_NAMES)


@pytest.mark.parametrize(
    ("entrypoint", "method", "parameter", "value", "expected"),
    [
        ("inference", "embeddings", "pca.enabled", "true", True),
        ("inference", "embeddings", "batch_size", "8", 8),
    ],
)
def test_method_parameter_overrides(entrypoint: str, method: str, parameter: str, value: str, expected: object) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(
            config_name=f"config_{entrypoint}",
            overrides=[f"method={method}", f"method.{parameter}={value}"],
        )

    assert cfg.method.name == method
    assert OmegaConf.select(cfg.method, parameter) == expected
    assert cfg.name == entrypoint


@pytest.mark.parametrize("config_name", ["config_inference"])
@pytest.mark.parametrize(
    "override",
    ["task=embeddings", "embeddings.batch_size=8", "method.embeddings.batch_size=8", "method=unknown"],
)
def test_retired_or_unknown_cli_paths_fail_composition(config_name: str, override: str) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        with pytest.raises(ConfigCompositionException):
            compose(config_name=config_name, overrides=[override])


@pytest.mark.parametrize(("entrypoint", "method"), METHOD_CASES)
def test_entrypoint_dispatches_explicit_method(
    entrypoint: str, method: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    module = import_module(f"regrex.{entrypoint}")
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(
            config_name=f"config_{entrypoint}",
            overrides=[f"method={method}", "data=inference/synthetic", "data.n_sequences=2", "device=cpu"],
            return_hydra_config=True,
        )
    cfg.model = {"_target_": "tests.interpretation.conftest.ConvScalarModel", "seq_len": 64, "num_tracks": 3}
    cfg.data.motifs = {}
    cfg.hydra.runtime.output_dir = str(tmp_path)
    monkeypatch.setattr(HydraConfig.instance(), "cfg", None)
    HydraConfig.instance().set_config(cfg)
    runner = Mock()
    monkeypatch.setattr(module, f"run_{method}", runner)

    module.main.__wrapped__(cfg)

    runner.assert_called_once()
    args = runner.call_args.args
    assert args[1].integer_encoded.shape == (2, 64)
    assert args[2] is cfg
    assert args[-1] == tmp_path


@pytest.mark.parametrize("entrypoint", ["inference"])
@pytest.mark.parametrize("method_cfg", [None, {}, {"name": None}, {"name": ""}, {"name": "???"}, "embeddings"])
def test_missing_method_name_fails_before_model_loading(entrypoint: str, method_cfg: object) -> None:
    module = import_module(f"regrex.{entrypoint}")
    cfg = OmegaConf.create({} if method_cfg is None else {"method": method_cfg})
    with pytest.raises(ValueError, match=r"Missing method\.name.*method=<preset>"):
        module.main.__wrapped__(cfg)


@pytest.mark.parametrize(("entrypoint", "method"), [("inference", name) for name in (*INTERPRETATION_TASKS, "unknown")])
def test_unsupported_method_fails_before_model_loading(entrypoint: str, method: str) -> None:
    module = import_module(f"regrex.{entrypoint}")
    with pytest.raises(ValueError, match=r"Unsupported method\.name.*supported methods:"):
        module.main.__wrapped__(OmegaConf.create({"method": {"name": method}}))


@pytest.mark.parametrize("entrypoint", ["inference"])
@pytest.mark.parametrize("legacy_key", ["task", *METHOD_NAMES])
@pytest.mark.parametrize("include_method", [False, True])
def test_legacy_selectors_are_not_inferred_or_ignored(entrypoint: str, legacy_key: str, include_method: bool) -> None:
    module = import_module(f"regrex.{entrypoint}")
    cfg = OmegaConf.create({legacy_key: "embeddings" if legacy_key == "task" else {}})
    if include_method:
        cfg.method = {"name": "embeddings"}
    with pytest.raises(ValueError, match=r"Retired method configuration keys:.*method=<preset>"):
        module.main.__wrapped__(cfg)


@pytest.mark.parametrize("wrapper", ["embeddings", "contributions"])
def test_nested_method_payloads_are_rejected(wrapper: str) -> None:
    module = import_module("regrex.inference_tasks._common")
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config_inference", overrides=[f"+method.{wrapper}.batch_size=8"])

    with pytest.raises(ValueError, match=r"Nested method configuration keys:.*method\.<parameter>"):
        module._get_method_name(cfg, ("embeddings",))


@pytest.mark.parametrize("entrypoint", ["inference"])
def test_ambiguous_legacy_payloads_are_rejected(entrypoint: str) -> None:
    module = import_module(f"regrex.{entrypoint}")
    cfg = OmegaConf.create({"contributions": {}, "embeddings": {}, "seqlets": {}})
    with pytest.raises(ValueError, match=r"Retired method configuration keys: contributions, embeddings, seqlets"):
        module.main.__wrapped__(cfg)
