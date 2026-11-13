"""Composition and dispatch checks for the live interpretation and inference presets."""

from importlib import import_module
from pathlib import Path
from unittest.mock import Mock

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from hydra.errors import ConfigCompositionException
from omegaconf import OmegaConf

from regrex.inference_tasks._common import _get_method_name

CONF_DIR = Path(__file__).resolve().parents[1] / "conf"
INTERPRETATION_METHODS = (
    "contributions",
    "seqlets",
    "saturation_mutagenesis",
    "marginalization",
    "genomic_region",
)
INFERENCE_RECIPES = ("dilated_cnn_embeddings", "predict")
METHOD_CASES = [("inference", "embeddings")] + [("interpret", method) for method in INTERPRETATION_METHODS]


def test_canonical_presets_match_dispatch_inventory(monkeypatch: pytest.MonkeyPatch) -> None:
    dispatched = set()
    for entrypoint in ("inference", "interpret"):
        module = import_module(f"regrex.{entrypoint}")
        validator = Mock(wraps=_get_method_name)
        monkeypatch.setattr(module, "_get_method_name", validator)
        with pytest.raises(ValueError, match=r"Missing method\.name"):
            module.main.__wrapped__(OmegaConf.create({}))
        runners = validator.call_args.args[1]
        assert isinstance(runners, dict)
        assert all(callable(runner) for runner in runners.values())
        dispatched.update((entrypoint, name) for name in runners)

    assert dispatched == set(METHOD_CASES)
    assert len(dispatched) == len({name for _, name in dispatched})
    presets = {path.stem for path in (CONF_DIR / "method").glob("*.yaml")}
    # Typed InferenceTask recipes are declared presets that no CLI entrypoint dispatches.
    assert presets - {name for _, name in dispatched} == set(INFERENCE_RECIPES)


@pytest.mark.parametrize("entrypoint", ["inference", "interpret"])
@pytest.mark.parametrize("method", INFERENCE_RECIPES)
def test_cli_rejects_declared_inference_recipes_before_loading(entrypoint: str, method: str) -> None:
    """A declared recipe is never routed into an existing runner that ignores its semantics."""
    module = import_module(f"regrex.{entrypoint}")
    cfg = OmegaConf.create({"method": OmegaConf.load(CONF_DIR / "method" / f"{method}.yaml")})
    with pytest.raises(ValueError, match=f"Unsupported method.name: '{method}'"):
        module.main.__wrapped__(cfg)


def test_interpretation_defaults_to_contributions() -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config_interpret")

    assert cfg.method.name == "contributions"
    assert cfg.method.backend == "gradient"
    assert cfg.method.algorithm == "integrated_gradients"  # same default as regrex.contributions
    assert cfg.method.gap_handling == "segment"
    assert cfg.method.n_shuffles == 10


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


@pytest.mark.parametrize("overrides", [[], ["method=marginalization"]], ids=["default", "explicit-method"])
def test_marginalization_example_selects_one_method(overrides: list[str]) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="example_marginalization", overrides=overrides)
        base = compose(config_name="config_interpret", overrides=["method=marginalization"])

    assert cfg.method.name == "marginalization"
    assert cfg.seed == base.seed
    assert cfg.device == base.device
    assert cfg.species == base.species
    assert cfg.method.motifs == ["GATAA", "CACGTG", "CANNTG", "TATAAA", "CAAT"]
    assert cfg.method.batch_size == 16
    assert cfg.method.position_testing.enabled is True
    assert cfg.method.position_testing.motif_index == base.method.position_testing.motif_index
    assert [position.fraction for position in cfg.method.position_testing.positions] == [0.4, 0.5, 0.6]
    assert cfg.data.source == "synthetic"
    assert cfg.data.n_sequences == 5
    assert cfg.data.motifs.GATAA == [50000, 98000, 146000]


@pytest.mark.parametrize(("entrypoint", "method"), METHOD_CASES)
def test_method_presets_are_flat(entrypoint: str, method: str) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name=f"config_{entrypoint}", overrides=[f"method={method}"])

    expected = OmegaConf.create({"data": cfg.data, "method": OmegaConf.load(CONF_DIR / "method" / f"{method}.yaml")})
    assert cfg.method.name == method
    assert OmegaConf.to_container(cfg.method, resolve=True) == OmegaConf.to_container(expected.method, resolve=True)
    assert _get_method_name(cfg, (method,)) == method


@pytest.mark.parametrize(
    ("entrypoint", "method", "parameter", "value", "expected"),
    [
        ("inference", "embeddings", "pca.enabled", "true", True),
        ("inference", "embeddings", "batch_size", "8", 8),
        ("interpret", "contributions", "backend", "tangermeme", "tangermeme"),
        ("interpret", "contributions", "n_shuffles", "20", 20),
        ("interpret", "seqlets", "algorithm", "tfmodisco", "tfmodisco"),
        ("interpret", "saturation_mutagenesis", "start", "12", 12),
        ("interpret", "marginalization", "motifs", "[GATAA,TACAGT]", ["GATAA", "TACAGT"]),
        ("interpret", "genomic_region", "visualization.show_target", "false", False),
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
    assert _get_method_name(cfg, (method,)) == method


def test_unknown_method_preset_fails_composition() -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        with pytest.raises(ConfigCompositionException):
            compose(config_name="config_inference", overrides=["method=unknown"])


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
    runners = {}
    for name in INTERPRETATION_METHODS if entrypoint == "interpret" else ("embeddings",):
        runners[name] = Mock()
        monkeypatch.setattr(module, f"run_{name}", runners[name])

    module.main.__wrapped__(cfg)

    runners[method].assert_called_once()
    for name, runner in runners.items():
        if name != method:
            runner.assert_not_called()
    args = runners[method].call_args.args
    assert args[1].integer_encoded.shape == (2, 64)
    assert args[2] is cfg
    assert args[-1] == tmp_path
    if method == "marginalization":
        assert args[3] == "cpu"


@pytest.mark.parametrize("entrypoint", ["inference"])
@pytest.mark.parametrize("method_cfg", [None, {}, {"name": None}, {"name": ""}, {"name": "???"}, "embeddings"])
def test_missing_method_name_fails_before_model_loading(entrypoint: str, method_cfg: object) -> None:
    module = import_module(f"regrex.{entrypoint}")
    cfg = OmegaConf.create({} if method_cfg is None else {"method": method_cfg})
    with pytest.raises(ValueError, match=r"Missing method\.name.*method=<preset>"):
        module.main.__wrapped__(cfg)


@pytest.mark.parametrize(
    ("entrypoint", "method"), [("inference", name) for name in (*INTERPRETATION_METHODS, "unknown")]
)
def test_unsupported_method_fails_before_model_loading(entrypoint: str, method: str) -> None:
    module = import_module(f"regrex.{entrypoint}")
    with pytest.raises(ValueError, match=r"Unsupported method\.name.*supported methods:"):
        module.main.__wrapped__(OmegaConf.create({"method": {"name": method}}))


def test_unknown_method_parameters_name_unknown_and_valid_keys(caplog: pytest.LogCaptureFixture) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(
            config_name="config_inference",
            overrides=["+method.n_shufles=20", "+method.batch_sze=2"],
        )
    valid_keys = sorted(OmegaConf.load(CONF_DIR / "method" / "embeddings.yaml"))

    with pytest.raises(ValueError) as error:
        _get_method_name(cfg, ("embeddings",))

    assert str(error.value) == (
        f"Unknown parameters for method 'embeddings': batch_sze, n_shufles. Valid keys: {', '.join(valid_keys)}."
    )
    assert str(error.value) in caplog.text


@pytest.mark.parametrize(
    ("preset_name", "runner_name", "extra_parameters"),
    [
        ("fast_embeddings", "embeddings", {}),
        ("embeddings", "embeddings", {"n_shufles": 20}),
        ("fast_contributions", "contributions", {}),
    ],
)
def test_external_preset_uses_canonical_runner_keys(
    tmp_path: Path, preset_name: str, runner_name: str, extra_parameters: dict[str, int]
) -> None:
    method_dir = tmp_path / "method"
    method_dir.mkdir()
    preset = OmegaConf.load(CONF_DIR / "method" / f"{runner_name}.yaml")
    preset.batch_size = 8
    OmegaConf.save(OmegaConf.merge(preset, extra_parameters), method_dir / f"{preset_name}.yaml")
    OmegaConf.save(
        OmegaConf.create({"defaults": [{"method": preset_name}, "_self_"], "data": {"metadata_columns": []}}),
        tmp_path / "config.yaml",
    )
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        cfg = compose(config_name="config")

    assert cfg.method.name == runner_name
    assert cfg.method.batch_size == 8
    if extra_parameters:
        with pytest.raises(ValueError, match=f"Unknown parameters for method {runner_name!r}: n_shufles"):
            _get_method_name(cfg, (runner_name,))
    else:
        assert _get_method_name(cfg, (runner_name,)) == runner_name


def test_prediction_task_root_is_independent_of_method() -> None:
    cfg = OmegaConf.create({"task": {"name": "regression"}, "method": {"name": "embeddings", "batch_size": 8}})
    assert _get_method_name(cfg, ("embeddings",)) == "embeddings"


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ({}, r"Missing method\.name"),
        ({"method": {"name": "embeddings"}}, r"Unsupported method\.name"),
    ],
)
def test_interpretation_validates_method_before_model_loading(payload: dict[str, object], error: str) -> None:
    module = import_module("regrex.interpret")
    with pytest.raises(ValueError, match=error):
        module.main.__wrapped__(OmegaConf.create(payload))


def test_cli_name_override_rejects_contributions_parameters_in_seqlets() -> None:
    module = import_module("regrex.interpret")
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config_interpret", overrides=["method=contributions", "method.name=seqlets"])
    with pytest.raises(ValueError, match="Unknown parameters for method 'seqlets':.*backend"):
        module.main.__wrapped__(cfg)


@pytest.mark.parametrize("override_preset", [False, True], ids=["name-overlay", "defaults-override"])
def test_yaml_method_selection_requires_defaults_override(tmp_path: Path, override_preset: bool) -> None:
    defaults = (
        ["config_interpret", {"override method": "seqlets"}, "_self_"]
        if override_preset
        else ["config_interpret", "_self_"]
    )
    OmegaConf.save(
        OmegaConf.create(
            {
                "defaults": defaults,
                "hydra": {"searchpath": [f"file://{CONF_DIR}"]},
                "method": {"n_shuffles": 20} if override_preset else {"name": "seqlets"},
            }
        ),
        tmp_path / "custom.yaml",
    )
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        cfg = compose(config_name="custom")

    if override_preset:
        assert _get_method_name(cfg, INTERPRETATION_METHODS) == "seqlets"
        assert cfg.method.algorithm == "recursive"
        assert cfg.method.n_shuffles == 20
        assert "backend" not in cfg.method
    else:
        module = import_module("regrex.interpret")
        with pytest.raises(ValueError, match="Unknown parameters for method 'seqlets':.*backend"):
            module.main.__wrapped__(cfg)


@pytest.mark.parametrize("gap_handling", [None, "join"])
def test_cli_contributions_default_matches_python_contributions(
    gap_handling: str | None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The configured CLI, with the algorithm omitted, computes the scores regrex.contributions does."""
    import numpy as np
    import pandas as pd

    import regrex
    from regrex.inference_tasks import contributions as task
    from regrex.utils.sequence_utils import center_pad_offsets

    interpret = import_module("regrex.interpret")
    # A short sequence (centre-padded with fill) and a full-length one, both with interior N.
    sequences = [
        "ACGTTGCAAGCTNACGGATCCATGCAAGTTGACCAGTANGGCATGCAA",
        "TTGACCAGTACGGCATNCAAGTCCAGTAACGACGTTGCAAGCTACGGANCCATGCAAGTGGACT",
    ]
    pd.DataFrame({"sequence": sequences}).to_csv(tmp_path / "sequences.tsv", sep="\t", index=False)
    overrides = [
        "method=contributions",
        f"data.file_path={tmp_path / 'sequences.tsv'}",
        "device=cpu",
        "species=null",
        "method.target_idx=1",
        "method.n_sequences=2",
        "method.num_baselines=3",
        "method.num_steps=4",
    ]
    if gap_handling is not None:
        overrides.append(f"method.gap_handling={gap_handling}")
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config_interpret", overrides=overrides, return_hydra_config=True)
    assert cfg.method.algorithm == "integrated_gradients"
    cfg.model = {"_target_": "tests.interpretation.conftest.ConvScalarModel", "seq_len": 64, "num_tracks": 3}
    cfg.hydra.runtime.output_dir = str(tmp_path)
    monkeypatch.setattr(HydraConfig.instance(), "cfg", None)
    HydraConfig.instance().set_config(cfg)

    used = {}
    real_runner = interpret.run_contributions

    def runner(model, seq_data, run_cfg, output_dir):
        used["model"] = model
        return real_runner(model, seq_data, run_cfg, output_dir)

    saved = []
    monkeypatch.setattr(interpret, "run_contributions", runner)
    monkeypatch.setattr(
        task, "_save_contribution_plots", lambda scores, seq, _title, i, *_a, **_k: saved.append((i, scores, seq))
    )
    interpret.main.__wrapped__(cfg)

    python = regrex.contributions(
        regrex.Model.from_module(used["model"]),
        sequences,
        tracks=1,
        num_baselines=3,
        num_steps=4,
        seed=cfg.seed,
        batch_size=cfg.method.batch_size,
        **({} if gap_handling is None else {"gap_handling": gap_handling}),
    )
    assert [i for i, _, _ in saved] == [0, 1]  # one output per input row, in order
    for i, scores, seq in saved:
        left, _ = center_pad_offsets(len(sequences[i]), 64)
        expected = python.scores[i, 0]
        np.testing.assert_allclose(scores, expected[left : left + len(sequences[i])], rtol=1e-5, atol=1e-7)
        assert np.abs(scores).sum() > 0
        assert not np.abs(scores[seq == 4]).any()  # N rows score zero
        assert not np.abs(np.delete(expected, np.s_[left : left + len(sequences[i])], axis=0)).any()  # fill
