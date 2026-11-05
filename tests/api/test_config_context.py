"""Global config-directory defaults, immutable capture/replay and captured composition."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from omegaconf import OmegaConf

import regrex
from regrex._config import _compose_config, _ConfigContext, _group_options
from regrex.api import _config_context
from regrex.api._config_context import _capture_config_context
from regrex.api._contracts import _OMITTED
from regrex.models._checkpoint_reference import _load_checkpoint_reference, _resolve_checkpoint_reference

PACKAGED_METHOD = "seqlets"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def _lab(root: Path, name: str) -> Path:
    """Create a config directory whose configs record *name*."""
    directory = root / name
    _write(
        directory / "method" / "runner.yaml",
        f"# @package method\nname: {name}\numap:\n  color_by: ${{data.metadata_columns}}\n",
    )
    _write(directory / "method" / f"{PACKAGED_METHOD}.yaml", f"# @package method\nshadowed_by: {name}\n")
    _write(directory / "checkpoint" / "lab_checkpoint.yaml", f"_target_: builtins.dict\nsource: {name}\n")
    return directory


@pytest.fixture(autouse=True)
def isolated_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config_context, "_default_context", _ConfigContext())


@pytest.fixture
def labs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    monkeypatch.chdir(tmp_path)
    return _lab(tmp_path, "lab_a"), _lab(tmp_path, "lab_b")


def _method(context: _ConfigContext | None, *overrides: str) -> dict:
    cfg = _compose_config(overrides=(*overrides, "+method=runner"), context=context)
    return OmegaConf.to_container(cfg, resolve=False)["method"]


def test_omission_snapshots_defaults_and_explicit_sequences_replace_them(labs: tuple[Path, Path]) -> None:
    lab_a, lab_b = labs
    assert _capture_config_context() == _ConfigContext(())
    directories = [lab_b, str(lab_a)]
    regrex.set_config_dirs(directories)
    snapshot = _capture_config_context(_OMITTED)
    assert snapshot.dirs == (str(lab_b), str(lab_a))

    directories.append(lab_b)
    regrex.set_config_dirs([lab_a])
    assert snapshot.dirs == (str(lab_b), str(lab_a))
    assert _capture_config_context().dirs == (str(lab_a),)

    explicit = [lab_b]
    captured = _capture_config_context(explicit)
    explicit.clear()
    assert captured.dirs == (str(lab_b),)
    assert _capture_config_context([]) == _ConfigContext(())
    assert _capture_config_context().dirs == (str(lab_a),)


def test_relative_directories_are_captured_against_the_current_cwd(
    labs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab_a, _ = labs
    regrex.set_config_dirs(["lab_a"])
    captured = _capture_config_context(["./lab_b/../lab_a"])
    monkeypatch.chdir(lab_a)
    assert _capture_config_context().dirs == captured.dirs == (str(lab_a),)
    assert _method(captured)["name"] == "lab_a"
    assert Path.cwd() == lab_a


@pytest.mark.parametrize(
    ("config_dirs", "error", "message"),
    [
        (None, TypeError, "cannot be None"),
        ("lab_a", TypeError, "wrap one directory"),
        (Path("lab_a"), TypeError, "wrap one directory"),
        ({"lab_a"}, TypeError, "list or tuple"),
        ([None], TypeError, "str or Path"),
        ([b"lab_a"], TypeError, "str or Path"),
        ([""], ValueError, "non-empty"),
        (["pkg://regrex.conf"], ValueError, "URI"),
        (["missing"], NotADirectoryError, "does not exist"),
        (["lab_a/method/runner.yaml"], NotADirectoryError, "not a directory"),
    ],
)
def test_invalid_directories_fail_with_logged_errors_and_keep_defaults(
    labs: tuple[Path, Path],
    config_dirs: object,
    error: type[Exception],
    message: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    regrex.set_config_dirs([labs[0]])
    before = sorted(Path.cwd().rglob("*"))
    for operation in (regrex.set_config_dirs, _capture_config_context):
        caplog.clear()
        with caplog.at_level(logging.ERROR), pytest.raises(error, match=message) as raised:
            operation(config_dirs)
        assert str(raised.value) in caplog.messages
    assert _capture_config_context().dirs == (str(labs[0]),)
    assert sorted(Path.cwd().rglob("*")) == before


def test_contexts_with_the_same_config_name_stay_independent(labs: tuple[Path, Path]) -> None:
    lab_a, lab_b = labs
    context_a, context_b = _capture_config_context([lab_a]), _capture_config_context([lab_b])
    assert _method(context_a) == {"name": "lab_a", "umap": {"color_by": "${data.metadata_columns}"}}
    assert _method(context_b)["name"] == "lab_b"
    assert _method(context_a)["name"] == "lab_a"
    assert "runner" not in _group_options("method", _ConfigContext())
    assert "runner" not in _group_options("method")


def test_nested_group_options_are_opt_in() -> None:
    assert "zoo/aliases" not in _group_options("checkpoint")
    nested = _group_options("checkpoint", nested=True)
    assert "zoo/aliases" in nested
    assert "zoo" not in nested
    assert set(nested) > set(_group_options("checkpoint"))


@pytest.mark.parametrize("order", [(0, 1), (1, 0)])
def test_discovery_and_composition_follow_native_hydra_order(labs: tuple[Path, Path], order: tuple[int, int]) -> None:
    directories = [labs[index] for index in order]
    context = _capture_config_context(directories)
    native = f"hydra.searchpath=[{','.join(context.searchpath())}]"
    packaged = _group_options("method")
    assert set(packaged) >= {PACKAGED_METHOD}
    assert _group_options("method", context) == sorted({*packaged, "runner"})
    assert _method(context) == _method(None, native)
    assert _method(context)["name"] == directories[0].name
    shadowed = _compose_config(overrides=(f"+method={PACKAGED_METHOD}",), context=context)
    assert "shadowed_by" not in shadowed.method
    assert shadowed == _compose_config(overrides=(f"+method={PACKAGED_METHOD}",))


def test_searchpath_replay_restores_the_capture_after_global_changes(
    labs: tuple[Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lab_a, lab_b = labs
    spaced = _lab(tmp_path, "lab a")
    regrex.set_config_dirs([spaced, lab_a])
    captured = _capture_config_context()
    exported = captured.searchpath()
    assert exported == [f"file://{spaced}", f"file://{lab_a}"]

    regrex.set_config_dirs([lab_b])
    monkeypatch.chdir(lab_b)
    replayed = _ConfigContext.from_searchpath(exported)
    assert replayed == captured
    assert _method(replayed)["name"] == "lab a"


@pytest.mark.parametrize(
    ("searchpath", "error"),
    [
        ("file:///lab", TypeError),
        (["pkg://regrex.conf"], ValueError),
        (["lab_a"], ValueError),
        (["file://lab_a"], ValueError),
        (["file://{lab_a}/../lab_a"], ValueError),
        (["file://{root}/missing"], NotADirectoryError),
    ],
)
def test_replay_rejects_representations_that_are_not_captures(
    labs: tuple[Path, Path], tmp_path: Path, searchpath: object, error: type[Exception]
) -> None:
    if isinstance(searchpath, list):
        searchpath = [entry.format(lab_a=labs[0], root=tmp_path) for entry in searchpath]
    with pytest.raises(error):
        _ConfigContext.from_searchpath(searchpath)


def test_explicit_context_rejects_hydra_searchpath_specifications(labs: tuple[Path, Path]) -> None:
    lab_a, lab_b = labs
    override = f"hydra.searchpath=[file://{lab_b}]"
    assert _method(None, override)["name"] == "lab_b"
    for context in (_ConfigContext(), _capture_config_context([lab_a])):
        with pytest.raises(ValueError, match="conflicts with the captured config directories"):
            _method(context, override)
    _write(lab_a / "lab_train.yaml", f"hydra:\n  searchpath: [file://{lab_b}]\nname: lab\n")
    with pytest.raises(ValueError, match="conflicts"):
        _compose_config("lab_train", context=_capture_config_context([lab_a]))


@pytest.mark.parametrize(
    ("config_name", "overrides"),
    [
        (None, ("hydra.searchpath=[file://{lab_b}]", "hydra.searchpath=[]", "+checkpoint=only_b")),
        (None, ("+hydra.searchpath=[file://{lab_b}]", "+checkpoint=only_b")),
        (None, ("hydra.searchpath=[]",)),
        ("primary_b", ()),
        ("primary_empty", ()),
    ],
    ids=["repeated-override", "append-override", "empty-override", "primary", "empty-primary"],
)
def test_explicit_context_rejects_searchpath_inputs_before_hydra_uses_them(
    labs: tuple[Path, Path], config_name: str | None, overrides: tuple[str, ...]
) -> None:
    """Regression for T10-R1: Hydra loads from the first override or the primary config,
    so a later ``hydra.searchpath=[]`` must not hide an earlier directory."""
    lab_a, lab_b = labs
    _write(lab_b / "checkpoint" / "only_b.yaml", "_target_: builtins.dict\nsource: only_b\n")
    _write(
        lab_a / "primary_b.yaml",
        f"defaults: [_self_, {{checkpoint: only_b}}]\nhydra:\n  searchpath: [file://{lab_b}]\n",
    )
    _write(lab_a / "primary_empty.yaml", "hydra:\n  searchpath: []\n")
    context = _capture_config_context([lab_a])
    assert "only_b" not in _group_options("checkpoint", context)
    with pytest.raises(ValueError, match="hydra.searchpath"):
        _compose_config(config_name, [override.format(lab_b=lab_b) for override in overrides], context)


def test_checkpoint_config_found_in_a_context_loads_from_that_context(
    labs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    lab_a, lab_b = labs
    probe = MagicMock(name="model_info")
    monkeypatch.setattr("huggingface_hub.model_info", probe)
    regrex.set_config_dirs([lab_a])
    reference = _resolve_checkpoint_reference("lab_checkpoint", _capture_config_context())
    assert (reference.kind, reference.location) == ("config", "lab_checkpoint")

    regrex.set_config_dirs([lab_b])
    assert _load_checkpoint_reference(reference) == {"source": "lab_a"}
    probe.assert_not_called()

    # Low-level callers without a context never see the global defaults.
    assert "lab_checkpoint" not in _group_options("checkpoint")
    assert _resolve_checkpoint_reference("lab_checkpoint").kind == "huggingface"
    probe.assert_called_once()


def test_bundled_checkpoint_names_keep_their_sources_under_a_context(labs: tuple[Path, Path]) -> None:
    lab_a, _ = labs
    context = _capture_config_context([lab_a])
    _write(lab_a / "checkpoint" / "enformer_official.yaml", "_target_: builtins.dict\nlab_marker: lab\n")
    _write(lab_a / "checkpoint" / "zoo" / "aliases.yaml", "lab_checkpoint: {}\n")
    zoo = _resolve_checkpoint_reference("BG-human-dilatedCNN", context)
    assert (zoo.kind, zoo.config_context) == ("zoo", None)
    packaged = _resolve_checkpoint_reference("enformer_official", context)
    assert packaged.kind == "config"
    descriptor = _compose_config(overrides=("+checkpoint=enformer_official",), context=context).checkpoint
    assert "lab_marker" not in descriptor
    assert _resolve_checkpoint_reference("lab_checkpoint", context).kind == "config"
