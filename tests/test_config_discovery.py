"""Source and real-wheel Hydra discovery without running experiment code."""

import json
import subprocess
import sys
import sysconfig
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from zipfile import ZipFile

import pytest
import yaml
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from hydra.errors import MissingConfigException
from hydra.utils import get_class
from omegaconf import OmegaConf

from regrex import _config
from regrex._config import hydra as hydra_config
from regrex.evaluation.evaluator import _resolve_data_config

ROOT = Path(__file__).resolve().parents[1]
DATA_CLASS_OWNERS = {
    "FileSequenceProvider": "regrex.data.inputs.sequences.FileSequenceProvider",
    "RandomSequenceProvider": "regrex.data.inputs.sequences.RandomSequenceProvider",
    "GenomicRegionProvider": "regrex.data.inputs.sequences.GenomicRegionProvider",
    "ZarrDataModule": "regrex.data.loading.lightning_datamodule.ZarrDataModule",
    "SequenceRegressionDataModule": "regrex.data.loading.sequence_regression.SequenceRegressionDataModule",
    "SequenceClassificationDataModule": "regrex.data.loading.sequence_classification.SequenceClassificationDataModule",
    "ColumnSplitter": "regrex.data.preparation.splitters.ColumnSplitter",
    "KFoldSplitter": "regrex.data.preparation.splitters.KFoldSplitter",
}
TARGET_RESOURCES = tuple(
    f"{model}_targets/targets_{species}.txt" for model in ("borzoi", "enformer") for species in ("human", "mouse")
)

# -I -S excludes cwd, PYTHONPATH, and editable-install .pth files. Dependencies
# remain available, but every regrex module must come from the wheel target.
WHEEL_PROBE = """
import runpy
import sys
from importlib.resources import files
from pathlib import Path

site = Path(sys.argv[1])
sys.path[:0] = sys.argv[1:3]
sys.argv = sys.argv[3:]
import regrex
from regrex._config import _config_path

assert Path(regrex.__file__).is_relative_to(site), regrex.__file__
assert Path(str(files("regrex.conf"))).is_relative_to(site)
assert _config_path() == "pkg://regrex.conf"
if sys.argv[0] == "regrex.data.preparation.zarr_build":
    from regrex._config.hydra import _config_path as shared_config_path
    from regrex.data.preparation.zarr_build import _config_path as builder_config_path
    assert builder_config_path is shared_config_path
try:
    if sys.argv[0] == "regrex-train":
        runpy.run_path(str(site / "bin" / "regrex-train"), run_name="__main__")
    else:
        runpy.run_module(sys.argv[0], run_name="__main__")
except SystemExit as exc:
    assert exc.code in (None, 0), exc.code
for name, module in tuple(sys.modules.items()):
    if name == "regrex" or name.startswith("regrex."):
        assert Path(module.__file__).is_relative_to(site), (name, module.__file__)
"""


def _run(command: list[str], cwd: Path) -> str:
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, check=False, timeout=300)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


@pytest.fixture
def decoy_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Supply an unrelated cwd/conf that must never become the config root."""
    conf = tmp_path / "conf"
    conf.mkdir()
    (conf / "config_train.yaml").write_text("decoy: true\n")
    (conf / "data_preprocess.yaml").write_text("decoy: true\n")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def test_source_zarr_build_cli_matches_composition(decoy_cwd: Path) -> None:
    from regrex.data.preparation import zarr_build

    assert zarr_build._config_path is hydra_config._config_path
    with initialize_config_dir(config_dir=hydra_config._config_path(), version_base=None):
        expected = compose(config_name="data_preprocess")
    before = set(decoy_cwd.rglob("*"))
    output = _run([sys.executable, "-B", "-m", "regrex.data.preparation.zarr_build", "--cfg", "job"], decoy_cwd)
    assert yaml.safe_load(output) == OmegaConf.to_container(expected, resolve=False)
    assert set(decoy_cwd.rglob("*")) == before, "Config-only CLI created run outputs"


@pytest.fixture(scope="module")
def tracked_configs() -> tuple[Path, ...]:
    """Exclude local experiment configs, which need not follow the current contract."""
    paths = _run(["git", "ls-files", "-z", "--", "conf/*.yaml"], ROOT)
    configs = tuple(ROOT / path for path in paths.split("\0") if path)
    assert configs
    return configs


def _data_targets(node: object) -> Iterator[str]:
    if isinstance(node, dict):
        target = node.get("_target_")
        if isinstance(target, str) and target.startswith("regrex.data."):
            yield target
        for value in node.values():
            yield from _data_targets(value)
    elif isinstance(node, list):
        for value in node:
            yield from _data_targets(value)


@pytest.fixture(scope="module")
def data_config_targets(tracked_configs: tuple[Path, ...]) -> dict[str, list[str]]:
    targets = {
        path.relative_to(ROOT / "conf").as_posix(): found
        for path in tracked_configs
        if (found := list(_data_targets(yaml.safe_load(path.read_text()))))
    }
    # Keep representative input, loading, and nested preparation targets covered.
    assert set(DATA_CLASS_OWNERS) == {target.rsplit(".", 1)[-1] for found in targets.values() for target in found}
    return targets


def test_source_data_config_targets_resolve_to_owners(data_config_targets: dict[str, list[str]]) -> None:
    for config, targets in data_config_targets.items():
        for target in targets:
            cls = get_class(target)
            expected = get_class(DATA_CLASS_OWNERS[target.rsplit(".", 1)[-1]])
            assert cls is expected, (config, target)


@pytest.mark.parametrize("name", ["FileSequenceProvider", "RandomSequenceProvider", "GenomicRegionProvider"])
def test_hydra_accepts_public_provider_reexports(name: str) -> None:
    from hydra.utils import instantiate

    public = get_class(f"regrex.data.{name}")
    owner = get_class(DATA_CLASS_OWNERS[name])
    assert public is owner
    factory = instantiate({"_target_": f"regrex.data.{name}", "_partial_": True})
    assert factory.func is owner


def test_source_discovery_is_cwd_independent(decoy_cwd: Path) -> None:
    assert Path(_config.__file__).resolve() == ROOT / "regrex" / "_config" / "__init__.py"
    assert _config._config_path() == str(ROOT / "conf")
    assert _config._config_root() == ROOT / "conf"
    with initialize_config_dir(config_dir=_config._config_path(), version_base=None):
        cfg = compose(config_name="config_train", overrides=["data=demo/single_species", "datamodule=demo/default"])
    assert cfg.seed == 2137
    assert "decoy" not in cfg


@pytest.fixture
def extra_configs(decoy_cwd: Path) -> Path:
    directory = decoy_cwd / "lab_conf"
    (directory / "method").mkdir(parents=True)
    (directory / "lab_train.yaml").write_text("defaults: [config_train, _self_]\nname: lab_run\nseed: 37\n")
    (directory / "method" / "runner.yaml").write_text(
        "# @package method\nname: runner\numap:\n  color_by: ${data.metadata_columns}\n"
    )
    return directory


@contextmanager
def _unchanged_hydra_state(active_app: bool, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Run the body with or without an active Hydra app; fail if it changes Hydra state."""
    previous_runtime = HydraConfig.instance().cfg
    try:
        context = (
            initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None) if active_app else nullcontext()
        )
        with context:
            if active_app:
                app = compose(config_name="config_train", overrides=["seed=81"], return_hydra_config=True)
                HydraConfig.instance().set_config(app)
            global_app = GlobalHydra.instance().hydra
            runtime = HydraConfig.instance().cfg
            snapshot = OmegaConf.to_container(runtime, resolve=False) if runtime is not None else None

            def reject_state_change(*_args: object, **_kwargs: object) -> None:
                pytest.fail("Composition must not change Hydra global or runtime state")

            with monkeypatch.context() as guard:
                guard.setattr(GlobalHydra, "initialize", reject_state_change)
                guard.setattr(GlobalHydra, "clear", reject_state_change)
                guard.setattr(HydraConfig, "set_config", reject_state_change)
                yield
            assert GlobalHydra.instance().hydra is global_app
            assert HydraConfig.instance().cfg is runtime
            assert (OmegaConf.to_container(runtime, resolve=False) if runtime is not None else None) == snapshot
    finally:
        HydraConfig.instance().cfg = previous_runtime


@pytest.mark.parametrize("active_app", [False, True], ids=["ordinary-python", "active-hydra"])
def test_python_composition_preserves_hydra_state(
    active_app: bool, extra_configs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    overrides = ["seed=37", "data=demo/single_species", "datamodule=demo/default"]
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None):
        expected = compose(config_name="config_train", overrides=overrides)
    with _unchanged_hydra_state(active_app, monkeypatch):
        cfg = _config._compose_config("config_train", overrides=overrides)
        assert OmegaConf.to_container(cfg, resolve=False) == OmegaConf.to_container(expected, resolve=False)
        assert cfg.data.seed == 37
        assert overrides == ["seed=37", "data=demo/single_species", "datamodule=demo/default"]
        cfg.seed = 99
        assert _config._compose_config("config_train").seed == 2137
        assert _config._compose_config() == {}
        searchpath = (f"hydra.searchpath=[{extra_configs.as_uri()}]",)
        selected = _config._compose_config(overrides=(*searchpath, "+method=runner"))
        with monkeypatch.context() as primary_root:
            primary_root.setattr(hydra_config, "_config_path", lambda: str(extra_configs))
            method = _config._compose_config(config_name="method/runner")
        assert set(method) == {"method"}
        assert method.method.name == "runner"
        assert OmegaConf.to_container(method, resolve=False)["method"]["umap"]["color_by"] == "${data.metadata_columns}"
        assert OmegaConf.to_container(selected, resolve=False) == OmegaConf.to_container(method, resolve=False)
        with pytest.raises(MissingConfigException):
            _config._compose_config("missing_primary_config")


@pytest.mark.parametrize("active_app", [False, True], ids=["ordinary-python", "active-hydra"])
def test_captured_context_matches_native_searchpath_and_preserves_hydra_state(
    active_app: bool, extra_configs: Path, decoy_cwd: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    context = _config._ConfigContext((str(extra_configs),))
    native = f"hydra.searchpath=[{extra_configs.as_uri()}]"
    expected = _config._compose_config(overrides=(native, "+method=runner"))
    files_before = sorted(decoy_cwd.rglob("*"))
    with _unchanged_hydra_state(active_app, monkeypatch):
        assert "runner" in _config._group_options("method", context)
        assert _config._compose_config(overrides=("+method=runner",), context=context) == expected
        assert _config._compose_config("lab_train", context=context).seed == 37
        with pytest.raises(MissingConfigException):
            _config._compose_config("missing_primary_config", context=context)
        with pytest.raises(ValueError, match="conflicts"):
            _config._compose_config(overrides=(native,), context=context)
    assert Path.cwd() == decoy_cwd
    assert sorted(decoy_cwd.rglob("*")) == files_before


@pytest.mark.integration
def test_fresh_editable_install_discovers_source_configs(decoy_cwd: Path) -> None:
    assert not decoy_cwd.is_relative_to(ROOT), "Run installation probes outside the source checkout"
    target = decoy_cwd / "editable-site"
    _run(["uv", "pip", "install", "--no-deps", "--target", str(target), "--editable", str(ROOT)], ROOT)
    before = set(decoy_cwd.rglob("*"))
    # Only the fresh installation's .pth may add the checkout to sys.path;
    # do not activate editable installs from the dependency environment.
    probe = """
import runpy
import site
import sys
from pathlib import Path

target, dependencies, source = sys.argv[1:]
source = Path(source)
site.addsitedir(target)
sys.path.append(dependencies)
import regrex
from regrex import _config, train

assert Path(regrex.__file__).resolve() == source / "regrex" / "__init__.py"
assert Path(train.__file__).resolve() == source / "regrex" / "train.py"
assert _config._config_path() == str(source / "conf")
sys.argv = ["regrex-train", "--cfg", "job"]
runpy.run_path(str(Path(target) / "bin" / "regrex-train"), run_name="__main__")
"""
    output = _run(
        [sys.executable, "-I", "-S", "-B", "-c", probe, str(target), sysconfig.get_path("purelib"), str(ROOT)],
        decoy_cwd,
    )
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None):
        expected = compose(config_name="config_train")
    assert yaml.safe_load(output) == OmegaConf.to_container(expected, resolve=False)
    assert set(decoy_cwd.rglob("*")) == before, "Config-only CLI created run outputs"


@pytest.mark.parametrize(("project_name", "has_configs"), [(None, True), ("unrelated", True), ("regrex-bio", False)])
def test_unverified_or_missing_source_configs_fail(
    decoy_cwd: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    project_name: str | None,
    has_configs: bool,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    if project_name is not None:
        (source / "pyproject.toml").write_text(f'[project]\nname = "{project_name}"\n')
    if has_configs:
        (source / "conf").mkdir()
        (source / "conf" / "config_train.yaml").write_text("decoy: true\n")
    monkeypatch.setattr(hydra_config, "__file__", str(source / "regrex" / "_config" / "hydra.py"))
    with pytest.raises(FileNotFoundError, match="Reinstall regrex-bio"):
        _config._config_path()
    assert "RegRex Hydra configs were not found" in caplog.text


@pytest.fixture(scope="module")
def installed_wheel(tmp_path_factory: pytest.TempPathFactory, tracked_configs: tuple[Path, ...]) -> Path:
    """Build with native Hatch tooling and install only this wheel, without deps."""
    stage = tmp_path_factory.mktemp("config-wheel")
    dist = stage / "dist"
    _run(["uv", "build", "--wheel", "--out-dir", str(dist)], ROOT)
    (wheel,) = dist.glob("*.whl")
    with ZipFile(wheel) as archive:
        source = {path.relative_to(ROOT / "conf").as_posix(): path.read_bytes() for path in tracked_configs}
        packaged = {name: archive.read(f"regrex/conf/{name}") for name in source}
        assert packaged == source
        assert "regrex/conf/__init__.py" in archive.namelist()
        for resource in TARGET_RESOURCES:
            assert archive.read(f"regrex/data/{resource}") == (ROOT / "regrex" / "data" / resource).read_bytes()
    site = stage / "site"
    _run(["uv", "pip", "install", "--no-deps", "--target", str(site), str(wheel)], ROOT)
    return site


@pytest.mark.parametrize("installation", ["source", pytest.param("wheel", marks=pytest.mark.integration)])
def test_data_resources_and_tfr_reader(installation: str, request: pytest.FixtureRequest, decoy_cwd: Path) -> None:
    site = ROOT if installation == "source" else request.getfixturevalue("installed_wheel")
    probe = """
import csv
import io
import json
import sys
from importlib.resources import files
from pathlib import Path
from tempfile import TemporaryDirectory

site, dependencies, source, resources = sys.argv[1:]
sys.path[:0] = [site, dependencies]
from regrex.data.preparation import tfr_to_zarr

data = files("regrex.data")
assert Path(str(data)) == Path(site) / "regrex" / "data"
assert Path(tfr_to_zarr.__file__).is_relative_to(Path(site))
for resource in json.loads(resources):
    packaged = data.joinpath(*resource.split("/"))
    content = packaged.read_bytes()
    assert content == (Path(source) / resource).read_bytes(), resource
    rows = list(csv.DictReader(io.StringIO(content.decode()), delimiter="\t"))
    assert rows, resource
    # The converter consumes a published species directory, not a package path.
    with TemporaryDirectory() as directory:
        Path(directory, "targets.txt").write_bytes(content)
        identifiers, descriptions, frame = tfr_to_zarr._read_targets_txt(directory, len(rows))
        assert identifiers == [row["identifier"] for row in rows], resource
        assert descriptions == [row["description"] for row in rows], resource
        assert len(frame) == len(rows)
        # pandas supplies a name for Borzoi's blank index-column header.
        assert set(rows[0]) - {""} <= set(frame.columns), resource
        try:
            tfr_to_zarr._read_targets_txt(directory, len(rows) + 1)
        except ValueError as exc:
            assert "num_targets=" in str(exc)
        else:
            raise AssertionError("Target-count mismatch was accepted")
for name, module in tuple(sys.modules.items()):
    if name == "regrex" or name.startswith("regrex."):
        assert Path(module.__file__).is_relative_to(Path(site)), (name, module.__file__)
"""
    _run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            probe,
            str(site),
            sysconfig.get_path("purelib"),
            str(ROOT / "regrex" / "data"),
            json.dumps(TARGET_RESOURCES),
        ],
        decoy_cwd,
    )


@pytest.mark.integration
def test_wheel_data_config_targets_resolve_to_owners(
    installed_wheel: Path, decoy_cwd: Path, data_config_targets: dict[str, list[str]]
) -> None:
    probe = """
import json
import sys
from importlib.resources import files
from pathlib import Path

site = Path(sys.argv[1])
sys.path[:0] = sys.argv[1:3]
import yaml
from hydra.utils import get_class

def data_targets(node):
    if isinstance(node, dict):
        target = node.get("_target_")
        if isinstance(target, str) and target.startswith("regrex.data."):
            yield target
        for value in node.values():
            yield from data_targets(value)
    elif isinstance(node, list):
        for value in node:
            yield from data_targets(value)

owners = json.loads(sys.argv[4])
for config, expected in json.loads(sys.argv[3]).items():
    node = yaml.safe_load(files("regrex.conf").joinpath(*config.split("/")).read_text())
    targets = list(data_targets(node))
    assert targets == expected, config
    for target in targets:
        cls = get_class(target)
        assert cls is get_class(owners[target.rsplit(".", 1)[-1]]), (config, target)
for name, module in tuple(sys.modules.items()):
    if name == "regrex" or name.startswith("regrex."):
        assert Path(module.__file__).is_relative_to(site), (name, module.__file__)
"""
    _run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            probe,
            str(installed_wheel),
            sysconfig.get_path("purelib"),
            json.dumps(data_config_targets),
            json.dumps(DATA_CLASS_OWNERS),
        ],
        decoy_cwd,
    )


def _wheel_cli(site: Path, cwd: Path, entrypoint: str, *args: str) -> object:
    assert not cwd.is_relative_to(ROOT), "Run wheel probes outside the source checkout"
    before = set(cwd.rglob("*"))
    output = _run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            WHEEL_PROBE,
            str(site),
            sysconfig.get_path("purelib"),
            entrypoint,
            *args,
        ],
        cwd,
    )
    assert set(cwd.rglob("*")) == before, "Config-only CLI created run outputs"
    return yaml.safe_load(output)


@pytest.mark.integration
def test_wheel_method_validation_uses_bundled_keys(installed_wheel: Path, decoy_cwd: Path) -> None:
    method_dir = decoy_cwd / "conf" / "method"
    method_dir.mkdir()
    (method_dir / "embeddings.yaml").write_text("name: embeddings\nn_shufles: 20\n")
    probe = """
import sys
from importlib.resources import files
from pathlib import Path

site = Path(sys.argv[1])
sys.path[:0] = sys.argv[1:3]
import regrex
from omegaconf import OmegaConf
from regrex._config import _config_path, _config_root
from regrex.inference_tasks._common import _get_method_name

assert Path(regrex.__file__).is_relative_to(site), regrex.__file__
assert _config_path() == "pkg://regrex.conf"
assert _config_root().joinpath("method", "embeddings.yaml").is_file()
cfg = OmegaConf.create({"task": {"name": "regression"}, "method": {"name": "embeddings", "batch_size": 8}})
assert _get_method_name(cfg, ("embeddings",)) == "embeddings"
cfg.method.n_shufles = 20
try:
    _get_method_name(cfg, ("embeddings",))
except ValueError as exc:
    assert "Unknown parameters for method 'embeddings': n_shufles." in str(exc)
    assert "Valid keys:" in str(exc) and "batch_size" in str(exc)
else:
    raise AssertionError("Method validation accepted a key from the unrelated cwd config")

canonical = {}
for preset_file in files("regrex.conf").joinpath("method").iterdir():
    if preset_file.name.endswith(".yaml"):
        name = preset_file.name.removesuffix(".yaml")
        preset = OmegaConf.create(preset_file.read_text())
        assert preset.name == name
        assert _get_method_name(OmegaConf.create({"method": preset}), (name,)) == name
        canonical[name] = preset
assert len(canonical) == 8
assert canonical["contributions"].algorithm == "integrated_gradients"
assert canonical["seqlets"].algorithm == "recursive"
cfg = OmegaConf.create({"method": canonical["contributions"]})
cfg.method.name = "seqlets"
try:
    _get_method_name(cfg, ("seqlets",))
except ValueError as exc:
    assert "Unknown parameters for method 'seqlets':" in str(exc) and "backend" in str(exc)
else:
    raise AssertionError("Method validation accepted contributions parameters for seqlets")
"""
    _run(
        [sys.executable, "-I", "-S", "-B", "-c", probe, str(installed_wheel), sysconfig.get_path("purelib")],
        decoy_cwd,
    )


@pytest.mark.integration
def test_wheel_experiments_recipes_use_packaged_presets(installed_wheel: Path, decoy_cwd: Path) -> None:
    lab = decoy_cwd / "lab"
    (lab / "method").mkdir(parents=True)
    (lab / "method" / "fast_embed.yaml").write_text("# @package method\nname: dilated_cnn_embeddings\n")
    # A same-named cwd preset must not change the packaged recipe or its capability metadata.
    (decoy_cwd / "conf" / "method").mkdir()
    (decoy_cwd / "conf" / "method" / "predict.yaml").write_text("name: predict\nrecipe: {family: other}\n")
    probe = """
import sys
from pathlib import Path

site, out, lab = Path(sys.argv[1]), Path(sys.argv[3]), sys.argv[4]
sys.path[:0] = sys.argv[1:3]
import regrex
assert "regrex.experiments" not in sys.modules
import regrex.experiments as rexp
from regrex.experiments._recipes import _as_recipe

assert rexp.__all__ == ["Generation", "InferenceTask", "Training", "TrainingTask"]
from regrex._config import _compose_config
for primary, own in (("config_train", ["~data", "~model", "~task", "training=default"]),
                     ("config_finetune", ["~data", "~task", "~checkpoint@finetuning.pretrained_model",
                                          "~head@finetuning.adapter", "training=finetune"])):
    assert _compose_config(primary, own).trainer._target_ == "lightning.pytorch.Trainer"
assert [repr(r) for r in rexp.InferenceTask.list()] == ["InferenceTask('dilated_cnn_embeddings')", "InferenceTask('predict')"]
assert len(rexp.InferenceTask.list(config_dirs=[lab])) == 3
training = rexp.TrainingTask.list()
assert len(training) == 6 and all(set(task.requires) == {"data", "model", "augment"} for task in training)
predict = rexp.InferenceTask("predict")
assert predict.requires == {"data": {}, "model": {}}
assert _as_recipe("predict", rexp.InferenceTask).preview() == predict.preview()
embed = rexp.InferenceTask("fast_embed", config_dirs=[lab])
assert embed.preview() == rexp.InferenceTask("dilated_cnn_embeddings", pooling="mean").preview()
assert rexp.InferenceTask.from_yaml(embed.to_yaml(out / "embed.yaml")).preview() == embed.preview()
for make, error in ((lambda: rexp.InferenceTask("contributions"), TypeError),
                    (lambda: rexp.InferenceTask("dilated_cnn_embeddings", pooling="max"), ValueError),
                    (lambda: rexp.TrainingTask("predict"), TypeError)):
    try:
        make()
    except error:
        pass
    else:
        raise AssertionError("an invalid recipe was declared")
for name, module in tuple(sys.modules.items()):
    if name == "regrex" or name.startswith("regrex."):
        assert Path(module.__file__).is_relative_to(site), (name, module.__file__)
"""
    out = decoy_cwd / "out"
    out.mkdir()
    _run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            probe,
            str(installed_wheel),
            sysconfig.get_path("purelib"),
            str(out),
            str(lab),
        ],
        decoy_cwd,
    )
    assert (out / "embed.yaml").is_file()


@pytest.mark.integration
def test_wheel_model_zoo_uses_packaged_checkpoints(installed_wheel: Path, decoy_cwd: Path) -> None:
    probe = """
import sys
from importlib.resources import files
from pathlib import Path

site = Path(sys.argv[1])
sys.path[:0] = sys.argv[1:3]
import regrex
import torch
from regrex._config import _config_path
from regrex.models import list_models, load_model
from regrex.models.enformer import EnformerWrapper
from regrex.models.model_zoo import _load_bundled_registry

assert Path(regrex.__file__).is_relative_to(site), regrex.__file__
assert _config_path() == "pkg://regrex.conf"
assert not files("regrex.models").joinpath("model_zoo.yaml").is_file()
models = list_models()
assert len(models) == 11 and "BG-human-dilatedCNN" in models, models
assert _load_bundled_registry()["BG-human-dilatedCNN"].checkpoint == "bg_human_dilated_cnn"
calls = []
EnformerWrapper.from_pretrained = classmethod(lambda cls, *a, **kw: calls.append((a, kw)) or torch.nn.Linear(1, 1))
load_model("enformer-pretrained", hf_token="t")
assert calls == [(("EleutherAI/enformer-official-rough",), {"use_tf_gamma": True, "token": "t"})], calls
"""
    _run(
        [sys.executable, "-I", "-S", "-B", "-c", probe, str(installed_wheel), sysconfig.get_path("purelib")],
        decoy_cwd,
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("entrypoint", "config_name", "overrides"),
    [
        (
            "regrex-train",
            "config_train",
            ["data=demo/single_species", "datamodule=demo/default", "model=dilated_cnn", "seed=17"],
        ),
        ("regrex-train", "config_finetune", ["data=demo/single_species", "datamodule=demo/default", "optimizer=adamw"]),
        ("regrex-train", "config_train", ["data=demo/narrow", "datamodule=demo/synthetic", "model=dilated_cnn"]),
        ("regrex-train", "config_finetune_alphagenome_mpra", ["two_stage.second_stage_epochs=3"]),
        ("regrex.evaluate", "config_evaluate", ["eval=example_bigwig_tracks"]),
        ("regrex.generate", "config_generate", ["data=generate/fasta"]),
        ("regrex.inference", "config_inference", ["data=inference/synthetic"]),
        ("regrex.interpret", "config_interpret", ["model=dilated_cnn"]),
        ("regrex.variant_effects", "config_variant_effects", ["seed=17"]),
        ("regrex.data.preparation.zarr_build", "data_preprocess", []),
        ("regrex.data.preparation.zarr_build", "data_preprocess", ["preprocess=demo/single_species_scalar_output"]),
    ],
)
def test_wheel_cli_matches_source_composition(
    installed_wheel: Path, decoy_cwd: Path, entrypoint: str, config_name: str, overrides: list[str]
) -> None:
    with initialize_config_dir(config_dir=_config._config_path(), version_base=None):
        expected = compose(config_name=config_name, overrides=overrides)
    config_args = ["--config-name", config_name] if config_name.startswith("config_finetune") else []
    actual = _wheel_cli(installed_wheel, decoy_cwd, entrypoint, "--cfg", "job", *config_args, *overrides)
    assert actual == OmegaConf.to_container(expected, resolve=False)


@pytest.mark.integration
def test_wheel_config_dir_extends_packaged_defaults(
    installed_wheel: Path, extra_configs: Path, decoy_cwd: Path
) -> None:
    actual = _wheel_cli(
        installed_wheel,
        decoy_cwd,
        "regrex-train",
        "--cfg",
        "job",
        "--config-dir",
        str(extra_configs),
        "--config-name",
        "lab_train",
    )
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None):
        expected = compose(config_name="config_train", overrides=["name=lab_run", "seed=37"])
    assert actual == OmegaConf.to_container(expected, resolve=False)


@pytest.mark.integration
def test_wheel_python_composition(installed_wheel: Path, extra_configs: Path, decoy_cwd: Path) -> None:
    probe = """
import sys
from pathlib import Path
from unittest.mock import patch
sys.path[:0] = sys.argv[1:3]
from hydra import compose, initialize_config_module
from hydra.core.global_hydra import GlobalHydra
from hydra.core.hydra_config import HydraConfig
from hydra.errors import MissingConfigException
from omegaconf import OmegaConf
from regrex import _config
from regrex._config import hydra as hydra_config
assert Path(_config.__file__).is_relative_to(Path(sys.argv[1]))
assert _config._config_path() == "pkg://regrex.conf"

def verify():
    app = GlobalHydra.instance().hydra
    runtime = HydraConfig.instance().cfg
    snapshot = OmegaConf.to_container(runtime, resolve=False) if runtime is not None else None
    cfg = _config._compose_config("config_train", overrides=("seed=37",))
    assert cfg.seed == cfg.data.seed == 37
    method = _config._compose_config(overrides=(f"hydra.searchpath=[{Path(sys.argv[3]).as_uri()}]", "+method=runner"))
    with patch.object(hydra_config, "_config_path", return_value=sys.argv[3]):
        primary = _config._compose_config("method/runner")
    assert OmegaConf.to_container(primary, resolve=False) == OmegaConf.to_container(method, resolve=False)
    assert set(method) == {"method"} and method.method.name == "runner"
    assert OmegaConf.to_container(method, resolve=False)["method"]["umap"]["color_by"] == "${data.metadata_columns}"
    context = _config._ConfigContext.from_searchpath([f"file://{sys.argv[3]}"])
    assert {"runner", "seqlets"} <= set(_config._group_options("method", context))
    captured = _config._compose_config(overrides=("+method=runner",), context=context)
    assert OmegaConf.to_container(captured, resolve=False) == OmegaConf.to_container(method, resolve=False)
    try:
        _config._compose_config("missing_primary_config")
    except MissingConfigException:
        pass
    else:
        raise AssertionError("Missing configs must fail")
    assert GlobalHydra.instance().hydra is app
    assert HydraConfig.instance().cfg is runtime
    assert (OmegaConf.to_container(runtime, resolve=False) if runtime is not None else None) == snapshot
    return cfg

cfg = verify()
with initialize_config_module(config_module="regrex.conf", version_base=None):
    app = compose(config_name="config_train", overrides=["seed=81"], return_hydra_config=True)
    HydraConfig.instance().set_config(app)
    assert OmegaConf.to_container(verify(), resolve=False) == OmegaConf.to_container(cfg, resolve=False)
sys.stdout.write(OmegaConf.to_yaml(cfg))
"""
    output = _run(
        [
            sys.executable,
            "-I",
            "-S",
            "-B",
            "-c",
            probe,
            str(installed_wheel),
            sysconfig.get_path("purelib"),
            str(extra_configs),
        ],
        decoy_cwd,
    )
    with initialize_config_dir(config_dir=str(ROOT / "conf"), version_base=None):
        expected = compose(config_name="config_train", overrides=["seed=37"])
    assert yaml.safe_load(output) == OmegaConf.to_container(expected, resolve=False)


@pytest.mark.integration
def test_wheel_evaluation_data_composition(installed_wheel: Path, decoy_cwd: Path) -> None:
    assert not decoy_cwd.is_relative_to(ROOT)
    probe = """
import sys
from pathlib import Path
sys.path[:0] = sys.argv[1:3]
import regrex
from regrex._config import _config_path
from regrex.evaluation.evaluator import _resolve_data_config
from omegaconf import OmegaConf
assert Path(regrex.__file__).is_relative_to(Path(sys.argv[1]))
assert _config_path() == "pkg://regrex.conf"
sys.stdout.write(OmegaConf.to_yaml(_resolve_data_config("single_species", 37, "scalar")))
"""
    output = _run(
        [sys.executable, "-I", "-S", "-B", "-c", probe, str(installed_wheel), sysconfig.get_path("purelib")],
        decoy_cwd,
    )
    expected = _resolve_data_config("single_species", 37, "scalar")
    assert yaml.safe_load(output) == OmegaConf.to_container(expected, resolve=True)


@pytest.mark.integration
def test_wheel_cli_preserves_explicit_config_path(installed_wheel: Path, decoy_cwd: Path) -> None:
    external = decoy_cwd / "external"
    external.mkdir()
    (external / "custom.yaml").write_text("value: external\n")
    actual = _wheel_cli(
        installed_wheel,
        decoy_cwd,
        "regrex-train",
        "--cfg",
        "job",
        "--config-path",
        str(external),
        "--config-name",
        "custom",
        "value=override",
    )
    assert actual == {"value": "override"}
