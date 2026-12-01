"""Data(config=...), immutable split views and replayable Data.config."""

import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
import zarr
from zarr.core.array import AsyncArray

import regrex
from regrex import Data
from regrex._config import _ConfigContext
from regrex.api import _config_context
from regrex.data.storage import annotation_storage, sequence_integrity
from regrex.data.storage.annotation_access import add_annotation_variable, add_split
from regrex.data.storage.annotations import InvalidAnnotationError
from regrex.utils.sequence_encoding import NUM_BASES
from tests.data.store_helpers import make_store

HUMAN_TRACKS = ("t0", "t1", "t2")
FOLD_0 = ["train", "val", "test", "unassigned"]
FOLD_1 = ["val", "train", "train", "test"]


@pytest.fixture(autouse=True)
def _isolated_config_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_config_context, "_default_context", _ConfigContext())


def _split_store(path: Path) -> str:
    """Human with split columns fold_0/fold_1 and a role-free 'fold'; mouse with no split column."""
    make_store(path, species="human", n_sequences=4, track_ids=HUMAN_TRACKS)
    make_store(path, species="mouse", n_sequences=3, track_ids=("m0",), seed=1)
    add_split(path, "human", "fold_0", FOLD_0, description="Fold 0.")
    add_split(path, "human", "fold_1", FOLD_1, description="Fold 1.")
    add_annotation_variable(path, "human", "sequences", "fold", FOLD_0, description="No role.")
    return str(path)


@pytest.fixture
def store(tmp_path: Path) -> str:
    return _split_store(tmp_path / "split.zarr")


def _preset(directory: Path, name: str, config: dict[str, object]) -> Path:
    (directory / "data").mkdir(parents=True, exist_ok=True)
    (directory / "data" / f"{name}.yaml").write_text(yaml.safe_dump(config))
    return directory


def _replay(data: Data, directory: Path, **params: object) -> Data:
    return Data(config="saved", config_dirs=[_preset(directory, "saved", dict(data.config))], **params)


@pytest.fixture
def forbid_values(monkeypatch: pytest.MonkeyPatch) -> Callable[[], None]:
    """Return a switch that makes any stored value or annotation read fail."""

    def install() -> None:
        def fail(*args: object, **kwargs: object) -> None:
            raise AssertionError("metadata-only Data operation read stored values")

        monkeypatch.setattr(annotation_storage, "_read_annotation", fail)
        monkeypatch.setattr(sequence_integrity, "_iter_stored_sequence_hashes", fail)
        monkeypatch.setattr(AsyncArray, "_get_selection", fail)

    return install


# Config-backed open


def test_config_open_matches_path_open_and_resolves_local_paths_now(
    store: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    labs = _preset(tmp_path / "labs", "mine", {"zarr_root": "split.zarr", "mode": "single-species", "species": "human"})

    from_config = Data(config="mine", config_dirs=[labs])
    from_path = Data("split.zarr").select(species="human")

    assert from_config.species == from_path.species == ("human",)
    assert from_config.preview() == from_path.preview()
    assert from_config.preview()["path"] == store
    assert from_config.config == from_path.config == {"zarr_root": store, "mode": "single-species", "species": "human"}
    assert Data("split.zarr").config == {"zarr_root": store, "mode": "multi-species", "species": ["human", "mouse"]}


def test_captured_config_directory_is_kept_after_defaults_change(tmp_path: Path) -> None:
    store_a = _split_store(tmp_path / "a.zarr")
    store_b = make_store(tmp_path / "b.zarr", species="human", n_sequences=2)
    lab_a = _preset(tmp_path / "lab_a", "mine", {"zarr_root": store_a, "mode": "single-species", "species": "human"})
    lab_b = _preset(tmp_path / "lab_b", "mine", {"zarr_root": store_b, "mode": "single-species", "species": "human"})

    regrex.set_config_dirs([lab_a])
    declared = Data(config="mine")
    regrex.set_config_dirs([lab_b])

    assert declared.config["zarr_root"] == store_a
    assert Data(config="mine").config["zarr_root"] == store_b
    assert Data(config="mine", config_dirs=[lab_a]).config["zarr_root"] == store_a


def test_recorded_local_path_replays_from_another_working_directory(
    store: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    view = Data("split.zarr").select(species="human").split("fold_0")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    replayed = _replay(view, tmp_path / "saved")

    assert replayed.config == view.config
    assert replayed.preview()["path"] == store


def test_explicit_parameters_replace_preset_values_as_python_values(store: str, tmp_path: Path) -> None:
    labs = _preset(
        tmp_path / "labs",
        "mine",
        {
            "zarr_root": store,
            "mode": "single-species",
            "species": "human",
            "split_config": {"method": "annotation", "column": "fold_0"},
        },
    )

    assert Data(config="mine", config_dirs=[labs]).preview()["species"]["human"]["split"] == {  # type: ignore[index]
        "method": "annotation",
        "column": "fold_0",
    }
    cleared = Data(config="mine", config_dirs=[labs], split_config=None)
    assert "split_config" not in cleared.config
    multi = Data(config="mine", config_dirs=[labs], mode="multi-species", species=("mouse", "human"), split_config=None)
    assert multi.species == ("mouse", "human")
    packaged = Data(config="single_species", zarr_root=Path(store), species="human")
    assert packaged.config == {"zarr_root": store, "mode": "single-species", "species": "human"}


@pytest.mark.parametrize(
    ("preset", "params"),
    [
        ("demo/narrow", {}),
        ("demo/wide", {}),
        ("demo/single_species", {"species": "toy"}),
        ("demo/multi_species", {"species": ("toy",)}),
    ],
)
def test_nested_demo_presets_open_through_data_config(tmp_path: Path, preset: str, params: dict[str, object]) -> None:
    """Packaged ``data/demo/*`` presets pass name validation and read the declared store."""
    ids = ["toy_a", "toy_b", "toy_c"]
    windows = pd.DataFrame(
        {"id": ids, "chromosome": ["chrA", "chrB", "chrC"], "start": [0, 10, 20], "end": [8, 18, 28]}
    )
    store = make_store(tmp_path / "toy.zarr", species="toy", sequences=windows, track_ids=("track1", "track2"), seed=3)
    raw = zarr.open_group(store, mode="r")["toy"]

    data = Data(config=preset, zarr_root=store, **params)

    # A one-species selection of the multi-species preset normalizes to a single-species view.
    assert data.config == {"zarr_root": store, "mode": "single-species", "species": "toy"}
    assert data.species == ("toy",)
    assert list(data.sequences["id"]) == ids
    assert list(data.tracks["track_id"]) == ["track1", "track2"]
    np.testing.assert_array_equal(np.asarray(data.seq()), raw["seq"][:])
    np.testing.assert_array_equal(np.asarray(data.target()), raw["target"][:])


DEMO_DATA_PRESETS = sorted((Path(__file__).parents[2] / "conf" / "data" / "demo").glob("*.yaml"))
BUNDLED_DEMO_PRESETS = [path for path in DEMO_DATA_PRESETS if yaml.safe_load(path.read_text())["zarr_root"] != "???"]


@pytest.mark.parametrize("preset_file", BUNDLED_DEMO_PRESETS, ids=lambda path: path.stem)
def test_demo_presets_with_a_bundled_store_read_it(preset_file: Path) -> None:
    """A ``data/demo/*`` preset that names a store in the repository reads it at the current schema."""
    repo_root = preset_file.parents[3]
    preset = yaml.safe_load(preset_file.read_text())
    data = Data(config=f"demo/{preset_file.stem}", zarr_root=repo_root / preset["zarr_root"])
    assert data.species == (preset["species"],)
    assert len(data.sequences) == np.asarray(data.target()).shape[0] > 0


def test_overrides_apply_before_dependent_preset_fields_resolve(tmp_path: Path) -> None:
    make_store(tmp_path / "human.zarr", species="mouse", n_sequences=2)
    mouse = make_store(tmp_path / "mouse.zarr", species="mouse", n_sequences=3)
    literal = make_store(tmp_path / "lit${.species}.zarr", species="mouse", n_sequences=1)
    dependent = {"zarr_root": f"{tmp_path}/${{.species}}.zarr", "mode": "single-species"}
    labs = _preset(tmp_path / "labs", "dependent", dependent | {"species": "human"})
    _preset(labs, "unset", dependent | {"species": "???"})

    overridden = Data(config="dependent", config_dirs=[labs], species="mouse")
    assert overridden.config["zarr_root"] == mouse
    assert overridden.preview()["species"]["mouse"]["num_sequences"] == 3  # type: ignore[index]
    assert Data(config="unset", config_dirs=[labs], species="mouse").config["zarr_root"] == mouse
    with pytest.raises(
        ValueError, match=r"cannot resolve zarr_root: .*data\.species\. Pass zarr_root or the value it depends on"
    ):
        Data(config="unset", config_dirs=[labs])
    # Python strings are literal: '${.species}' in a parameter is not an interpolation.
    opened = Data(config="dependent", config_dirs=[labs], zarr_root=literal, species="mouse")
    assert opened.preview()["path"] == literal
    assert opened.species == ("mouse",)


@pytest.mark.parametrize("explicit_path", [False, True])
@pytest.mark.parametrize("selected", [False, True])
def test_literal_path_yaml_replay_keeps_source_and_rows(tmp_path: Path, explicit_path: bool, selected: bool) -> None:
    literal = make_store(tmp_path / "lit${.species}.zarr", species="mouse", n_sequences=4)
    substituted = make_store(tmp_path / "litmouse.zarr", species="mouse", n_sequences=4, seed=1)
    view = Data(config="single_species", zarr_root=literal, species="mouse") if explicit_path else Data(literal)
    if selected:
        view = view.isel(sequences=[2, 0], tracks=[1, 0])

    replayed = _replay(view, tmp_path / "saved", species="mouse")

    assert replayed.preview()["path"] == literal
    assert replayed.config == view.config
    pd.testing.assert_frame_equal(replayed.sequences, view.sequences)
    pd.testing.assert_frame_equal(replayed.tracks, view.tracks)
    np.testing.assert_array_equal(replayed.seq(), view.seq())
    np.testing.assert_array_equal(replayed.target(), view.target())
    assert not np.array_equal(view.seq(), Data(substituted).seq()[[2, 0]] if selected else Data(substituted).seq())


@pytest.mark.parametrize("key", ["split_config", "selection"])
@pytest.mark.parametrize("mandatory", [False, True])
def test_optional_config_fields_distinguish_omission_from_mandatory(
    store: str, tmp_path: Path, key: str, mandatory: bool
) -> None:
    config: dict[str, object] = {"zarr_root": store, "mode": "single-species", "species": "human"}
    if mandatory:
        config[key] = "???"
    labs = _preset(tmp_path / "labs", "mine", config)

    if mandatory:
        with pytest.raises(ValueError, match=f"no value for {key}; pass it explicitly"):
            Data(config="mine", config_dirs=[labs])
    else:
        view = Data(config="mine", config_dirs=[labs])
        assert view.config == config
        assert view.preview()["species"]["human"]["num_sequences"] == 4  # type: ignore[index]


@pytest.mark.parametrize("replacement", ["split", "no_split", "selection"])
def test_mandatory_optional_fields_accept_explicit_replacements(store: str, tmp_path: Path, replacement: str) -> None:
    expected = Data(store).select(species="human")
    if replacement == "selection":
        expected = expected.isel(sequences=[2, 0])
        key, value = "selection", expected.config["selection"]
    else:
        if replacement == "split":
            expected = expected.split("fold_0")
        key, value = "split_config", expected.config.get("split_config")
    labs = _preset(
        tmp_path / "labs", "mine", {"zarr_root": store, "mode": "single-species", "species": "human", key: "???"}
    )

    view = Data(config="mine", config_dirs=[labs], **{key: value})

    assert view.config == expected.config
    pd.testing.assert_frame_equal(view.sequences, expected.sequences)


@pytest.mark.parametrize(
    ("params", "error", "match"),
    [
        ({}, ValueError, r"no value for zarr_root; pass it explicitly, for example Data\(config=\.\.\., zarr_root"),
        ({"zarr_root": None}, TypeError, "zarr_root cannot be None; omit it"),
        ({"species": None}, TypeError, "species cannot be None; omit it"),
        ({"mode": None}, TypeError, "mode cannot be None"),
        ({"selection": None}, TypeError, "selection cannot be None"),
        ({"species": ["human"]}, TypeError, "mode 'single-species' takes one species name"),
        ({"mode": "multi-species"}, TypeError, "takes a non-empty list of species names"),
        ({"mode": "multi-species", "species": ["human", "human"]}, ValueError, "repeats a name"),
        ({"mode": "both"}, ValueError, "mode must be 'single-species' or 'multi-species'"),
        ({"species": "rat"}, KeyError, r"species \['rat'\] not in store"),
        ({"batch_size": 8}, TypeError, "belong to the operation"),
        ({"augmentations": ["reverse_complement"]}, TypeError, "belong to the operation"),
        ({"speces": "human"}, TypeError, "Did you mean 'species' for 'speces'"),
        ({"species": object()}, TypeError, "species must hold plain config values"),
    ],
)
def test_config_parameters_fail_with_actionable_errors(
    store: str, params: dict[str, object], error: type[Exception], match: str, caplog: pytest.LogCaptureFixture
) -> None:
    defaults: dict[str, object] = {"species": "human"} if params else {}
    if params and "zarr_root" not in params:
        defaults["zarr_root"] = store
    with caplog.at_level(logging.ERROR), pytest.raises(error, match=match) as raised:
        Data(config="single_species", **(defaults | params))
    assert "'None'" not in str(raised.value)
    assert caplog.messages


def test_config_names_presets_and_sources_are_checked(store: str, tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="data config name"):
        Data(config=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"Unknown data config 'single_specie'\. Did you mean"):
        Data(config="single_specie")
    with pytest.raises(TypeError, match=r"declares \['_target_', 'batch_size'.*belong to the operation"):
        Data(config="lentimpra")
    no_species = _preset(tmp_path / "labs", "partial", {"zarr_root": store, "mode": "single-species"})
    with pytest.raises(ValueError, match="no value for species; pass it explicitly"):
        Data(config="partial", config_dirs=[no_species])
    ambiguous = tmp_path / "two"
    make_store(ambiguous / "x.zarr")
    make_store(ambiguous / "y.zarr")
    with pytest.raises(ValueError, match="Ambiguous dataset directory"):
        Data(config="single_species", zarr_root=ambiguous, species="human")
    with pytest.raises(TypeError, match="takes no config_dirs or config parameters"):
        Data(store, config_dirs=[tmp_path])
    with pytest.raises(TypeError, match="takes no config_dirs or config parameters"):
        Data(store, species="human")


# Split views


def test_split_keeps_every_row_and_never_changes_the_parent(store: str) -> None:
    human = Data(store).select(species="human")
    fold_0 = human.split("fold_0")
    fold_1 = fold_0.split("fold_1")

    assert human.preview()["species"]["human"]["split"] is None  # type: ignore[index]
    assert fold_0.preview()["species"]["human"]["split"] == {"method": "annotation", "column": "fold_0"}  # type: ignore[index]
    assert fold_1.config["split_config"] == {"method": "annotation", "column": "fold_1"}
    assert fold_0.config["split_config"] == {"method": "annotation", "column": "fold_0"}
    assert fold_0.sequences["fold_0"].tolist() == FOLD_0
    assert fold_0.preview()["species"]["human"]["num_sequences"] == 4  # type: ignore[index]


def test_split_and_selection_compose_in_either_order(store: str, tmp_path: Path) -> None:
    human = Data(store).select(species="human")
    positions = [2, 0]
    split_first = human.split("fold_0").isel(sequences=positions).select(tracks=["t2", "t0"])
    split_last = human.isel(sequences=positions).select(tracks=["t2", "t0"]).split("fold_0")

    assert positions == [2, 0]
    assert (
        split_first.config
        == split_last.config
        == {
            "zarr_root": store,
            "mode": "single-species",
            "species": "human",
            "split_config": {"method": "annotation", "column": "fold_0"},
            "selection": {"zarr_root": store, "species": "human", "tracks": [2, 0], "sequences": [2, 0]},
        }
    )
    replayed = _replay(split_first, tmp_path / "saved")
    assert replayed.config == split_first.config
    assert replayed.tracks["track_id"].tolist() == ["t2", "t0"]
    pd.testing.assert_frame_equal(replayed.sequences, split_first.sequences)
    np.testing.assert_array_equal(replayed.seq(), split_first.seq())
    np.testing.assert_array_equal(replayed.target(), split_first.target())
    assert human.config == {"zarr_root": store, "mode": "single-species", "species": "human"}


def test_boolean_reordered_and_id_selections_replay_exactly(store: str, tmp_path: Path) -> None:
    human = Data(store).select(species="human")
    ids = human.sequences["id"].tolist()
    by_mask = human.select(sequences=human.sequences["fold_0"] != "train")
    reordered = by_mask.isel(sequences=[2, 0, 1])
    by_ids = human.select(sequences=[ids[3], ids[1]])

    assert by_mask.config["selection"]["sequences"] == [1, 2, 3]  # type: ignore[index]
    assert reordered.config["selection"]["sequences"] == [3, 1, 2]  # type: ignore[index]
    for index, view in enumerate((by_mask, reordered, by_ids)):
        replayed = _replay(view, tmp_path / f"saved_{index}")
        assert replayed.sequences["id"].tolist() == view.sequences["id"].tolist()


def test_empty_and_all_selections_stay_distinct(store: str, tmp_path: Path) -> None:
    human = Data(store).select(species="human")
    empty = human.isel(sequences=[], tracks=[])

    assert empty.config["selection"] == {"zarr_root": store, "species": "human", "tracks": [], "sequences": []}
    replayed_empty = _replay(empty, tmp_path / "empty")
    assert replayed_empty.preview()["species"]["human"]["num_sequences"] == 0  # type: ignore[index]
    assert replayed_empty.target().shape == (0, 2, 0)
    replayed_all = _replay(human, tmp_path / "all")
    assert "selection" not in replayed_all.config
    assert replayed_all.preview()["species"]["human"]["num_tracks"] == len(HUMAN_TRACKS)  # type: ignore[index]


def test_split_requires_a_declared_split_role_on_the_selected_species(store: str) -> None:
    data = Data(store)
    human = data.select(species="human")

    with pytest.raises(ValueError, match=r"Data\.split is per-species"):
        data.split("fold_0")
    with pytest.raises(ValueError, match="without role 'split'; roles are declared, never inferred"):
        human.split("fold")
    with pytest.raises(ValueError, match=r"no split column 'nope'.*\['fold_0', 'fold_1'\]"):
        human.split("nope")
    with pytest.raises(ValueError, match="needs explicit chromosome lists"):
        human.split("chromosome")
    for column in (None, 0, ["fold_0"]):
        with pytest.raises(TypeError, match="sequences column name"):
            human.split(column)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match=r"\[mouse\] has no split column 'fold_0'.*Declared split columns: \[\]"):
        data.select(species="mouse").split("fold_0")
    with pytest.raises(ValueError, match=r"\[mouse\] has no split column 'fold_0'"):
        Data(
            config="single_species",
            zarr_root=store,
            species="mouse",
            split_config={"method": "annotation", "column": "fold_0"},
        )


@pytest.mark.parametrize(
    ("split_config", "error", "match"),
    [
        ({"method": "annotation"}, ValueError, "needs an explicit 'column'"),
        ({"method": "random"}, ValueError, "must be 'annotation' or 'chromosome'"),
        ({"method": ["annotation"]}, ValueError, "must be 'annotation' or 'chromosome'"),
        ({"method": "annotation", "column": "fold_0", "specificity_filter": {}}, ValueError, "belong to the operation"),
        ({"method": "chromosome"}, ValueError, "needs explicit"),
        ({"method": "chromosome", "val_chroms": "auto"}, TypeError, "val_chroms must be a list of chromosome names"),
        ({"method": "chromosome", "train_chroms": ["chr1", "chr1"]}, ValueError, "repeats a chromosome"),
        ("fold_0", TypeError, "split_config must be a mapping"),
    ],
)
def test_configured_splits_are_validated(store: str, split_config: object, error: type, match: str) -> None:
    with pytest.raises(error, match=match):
        Data(config="single_species", zarr_root=store, species="human", split_config=split_config)


def test_chromosome_split_needs_explicit_lists_and_replays(store: str, tmp_path: Path) -> None:
    split_config = {"method": "chromosome", "train_chroms": "auto", "val_chroms": ["chr2"], "test_chroms": []}
    data = Data(config="single_species", zarr_root=store, species="human", split_config=split_config)

    assert data.config["split_config"] == split_config
    assert _replay(data, tmp_path / "saved").config == data.config


# Metadata-only operations and integrity checks


def test_split_config_preview_and_replay_read_metadata_only(
    store: str, tmp_path: Path, forbid_values: Callable[[], None]
) -> None:
    view = Data(store).select(species="human").isel(sequences=[3, 1], tracks=[1])
    forbid_values()

    split = view.split("fold_1")
    config = split.config
    replayed = _replay(split, tmp_path / "saved")

    assert replayed.config == config
    assert replayed.preview()["species"]["human"]["num_sequences"] == 2  # type: ignore[index]
    assert Data(config="single_species", zarr_root=store, species="human").split("fold_0").config


def test_replayed_views_keep_explicit_sequence_verification(store: str, tmp_path: Path) -> None:
    saved = Data(store).select(species="human").split("fold_0").config
    seq = zarr.open_group(store, mode="a")["human"]["seq"]
    seq[0] = (np.asarray(seq[0]) + 1) % NUM_BASES

    replayed = Data(config="saved", config_dirs=[_preset(tmp_path / "saved", "saved", dict(saved))])
    with pytest.raises(InvalidAnnotationError, match="does not match stored seq"):
        _ = replayed.sequences


# Source-scoped selections


def test_recorded_positions_never_bind_to_another_species_or_store(store: str, tmp_path: Path) -> None:
    view = Data(store).select(species="human").isel(tracks=[0])
    other = _split_store(tmp_path / "other.zarr")
    labs = _preset(tmp_path / "saved", "saved", dict(view.config))

    with pytest.raises(ValueError, match="belong to species 'human', not 'mouse'"):
        Data(config="saved", config_dirs=[labs], species="mouse")
    with pytest.raises(ValueError, match="never applied to another store"):
        Data(config="saved", config_dirs=[labs], zarr_root=other)
    with pytest.raises(ValueError, match="per-species"):
        Data(config="saved", config_dirs=[labs], mode="multi-species", species=["human", "mouse"])
    stale = dict(view.config) | {"selection": {"zarr_root": store, "species": "human", "tracks": [3]}}
    with pytest.raises(IndexError, match=r"within the 3 stored tracks of human; out of range: \[3\]"):
        Data(config="single_species", **stale)
    with pytest.raises(TypeError, match="selection.sequences cannot be null"):
        Data(
            config="single_species",
            **(stale | {"selection": {"zarr_root": store, "species": "human", "sequences": None}}),
        )


# Unpersisted views and returned mappings


def test_in_memory_view_splits_but_has_no_replayable_config(tmp_path: Path) -> None:
    data = Data.from_arrays(
        np.zeros((2, 4), dtype=np.int8),
        np.zeros((2, 1, 1), dtype=np.float32),
        tracks=pd.DataFrame({"track_id": ["t0"]}),
        sequences=pd.DataFrame({"id": ["a", "b"], "fold": ["train", "val"]}),
        species="human",
        target_metadata={"target": {"kind": "continuous"}},
        sequence_roles={"fold": "split"},
        duplicate_sequence_policy="allow",
    )
    split = data.split("fold")

    assert split.preview()["species"]["human"]["split"] == {"method": "annotation", "column": "fold"}  # type: ignore[index]
    assert split.preview()["path"] is None
    with pytest.raises(ValueError, match="replayable only for a persistent store.*Data.from_arrays"):
        _ = split.config
    assert not list(tmp_path.iterdir())


def test_returned_config_is_owned_by_the_caller(store: str) -> None:
    view = Data(store).select(species="human").split("fold_0").isel(tracks=[1, 0])
    config = view.config
    expected = view.config

    config["species"] = "mouse"  # type: ignore[index]
    config["split_config"]["column"] = "fold_1"  # type: ignore[index]
    config["selection"]["tracks"].append(2)  # type: ignore[index]

    assert view.config == expected
