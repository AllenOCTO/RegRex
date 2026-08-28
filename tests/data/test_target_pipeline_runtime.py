"""Tests for the lazy runtime target-processing engine.

Covers the chunkwise forward equivalence, invalid-bin preservation, reconstruction
from persisted records (including mixed built-in + data-fitted pipelines), and
seed-deterministic fitting + persistence round-trip.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import pytest
import torch
import zarr
from zarr.storage import MemoryStore

import regrex
from regrex.data.target_processing import (
    TARGET_PROCESSING_SCHEMA_VERSION,
    TargetChunk,
    TargetPipeline,
    TargetStageRecord,
    TargetTransform,
)
from regrex.data.target_storage import (
    TARGET_PIPELINE_FINGERPRINT_ATTR,
    TARGET_PROCESSING_GROUP,
    TARGET_PROCESSING_STAGES_ATTR,
    load_fitted_pipeline_records,
    persist_fitted_pipeline,
    persisted_pipeline_species,
)
from regrex.data.target_transforms import (
    BorzoiSquashedScale,
    SoftClipParams,
    build_target_pipeline,
    reconstruct_pipeline,
    reconstruct_transform,
)


def _borzoi_transform(track_names: Sequence[str]) -> BorzoiSquashedScale:
    """A small per-track Borzoi squashed-scale transform (mean tracks, power 1.0)."""
    c = len(track_names)
    params = SoftClipParams(
        clip=torch.full((c,), 64.0, dtype=torch.float64),
        clip_soft=torch.full((c,), 8.0, dtype=torch.float64),
        scale=torch.linspace(0.5, 1.5, c, dtype=torch.float64),
        power=torch.ones(c, dtype=torch.float64),
        sum_stat=("mean",) * c,
        track_names=tuple(track_names),
    )
    return BorzoiSquashedScale(params)


def _borzoi_pipeline(track_names: Sequence[str]) -> TargetPipeline:
    """A single-stage pipeline wrapping :func:`_borzoi_transform`."""
    return TargetPipeline([_borzoi_transform(track_names)])


# --------------------------------------------------------------------------------------
# Lazy chunk forward vs. full-tensor forward
# --------------------------------------------------------------------------------------


def test_forward_chunk_all_valid_matches_full_forward_exactly() -> None:
    """forward_chunk on an all-valid chunk equals forward on the full tensor.

    Tolerance is rtol=0, atol=0 (exact equality). forward_chunk only gathers/scatters
    the same per-track elementwise op forward runs, so any drift would signal a
    non-elementwise stage leaking through rather than acceptable float noise.
    """
    track_names = [f"t{i}" for i in range(4)]
    pipeline = _borzoi_pipeline(track_names)
    target = torch.rand(3, 16, 4, dtype=torch.float64) * 50.0

    full = pipeline.forward(target)
    chunked = pipeline.forward_chunk(TargetChunk(target, torch.ones(3, 16, dtype=torch.bool)))

    torch.testing.assert_close(chunked.values, full, rtol=0.0, atol=0.0)


def test_forward_chunk_preserves_invalid_bins() -> None:
    """Masked bins keep their source fill value; valid bins are transformed."""
    track_names = [f"t{i}" for i in range(3)]
    pipeline = _borzoi_pipeline(track_names)

    target = torch.rand(2, 8, 3, dtype=torch.float64) * 30.0
    sentinel = -123.5
    valid_mask = torch.ones(2, 8, dtype=torch.bool)
    valid_mask[0, 2] = False
    valid_mask[1, 5:7] = False
    # Invalid bins carry a fill value the forward would otherwise reject (negative).
    target[~valid_mask] = sentinel

    result = pipeline.forward_chunk(TargetChunk(target, valid_mask))

    torch.testing.assert_close(result.values[~valid_mask], target[~valid_mask], rtol=0.0, atol=0.0)
    # forward is elementwise, so transforming a non-negative copy gives the same valid-bin
    # result while avoiding the transform's (correct) rejection of the sentinel fill.
    clean = target.clone()
    clean[~valid_mask] = 0.0
    expected_valid = pipeline.forward(clean)[valid_mask]
    torch.testing.assert_close(result.values[valid_mask], expected_valid, rtol=0.0, atol=0.0)
    assert result.valid_mask is not None
    torch.testing.assert_close(result.valid_mask, valid_mask)


# --------------------------------------------------------------------------------------
# Reconstruction from persisted records
# --------------------------------------------------------------------------------------


def test_reconstruct_borzoi_pipeline_round_trips_fingerprint_and_values() -> None:
    """A Borzoi pipeline reconstructs from its records with identical identity/output."""
    track_names = [f"t{i}" for i in range(5)]
    pipeline = build_target_pipeline(
        [
            {
                "name": "borzoi_squashed_scale",
                "params": {"sum_stat": "mean", "clip_soft": 8.0, "scale": 1.25, "clip": 64.0},
            }
        ],
        track_names,
    )
    assert pipeline is not None

    rebuilt = reconstruct_pipeline(pipeline.records)

    assert rebuilt.fingerprint == pipeline.fingerprint
    target = torch.rand(2, 6, 5, dtype=torch.float64) * 40.0
    torch.testing.assert_close(rebuilt.forward(target), pipeline.forward(target), rtol=0.0, atol=0.0)


# --------------------------------------------------------------------------------------
# Minimal synthetic data-fitted transform: seed determinism + persistence round-trip
# --------------------------------------------------------------------------------------


class _PerTrackScale:
    """A trivial data-fitted per-track scaling transform (fit_scope="all")."""

    NAME = "synthetic_per_track_scale"
    VERSION = "1"

    def __init__(
        self,
        scale: torch.Tensor,
        track_names: Sequence[str],
        seed: int,
        input_space: str = "raw",
        output_space: str = "scaled",
    ) -> None:
        self._scale = scale.to(torch.float64)
        self._track_names = tuple(track_names)
        self._seed = seed
        # Parameterized so this stage can also sit after a built-in stage, whose output space
        # it must consume; the spaces are recorded fields, so reconstruction restores them.
        self._input_space = input_space
        self._output_space = output_space

    @property
    def record(self) -> TargetStageRecord:
        return TargetStageRecord(
            {
                "schema_version": TARGET_PROCESSING_SCHEMA_VERSION,
                "name": self.NAME,
                "implementation_version": self.VERSION,
                "input_space": self._input_space,
                "output_space": self._output_space,
                "inverse_kind": "exact",
                "application": "per_track",
                "fit_scope": "all",
                "track_names": list(self._track_names),
                "generator": "tests.data.test_target_pipeline_runtime:_PerTrackScale",
                "regrex_version": regrex.__version__,
                "parameters": {"scale": self._scale.tolist(), "seed": self._seed},
            }
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._scale.view(1, 1, -1).to(device=x.device, dtype=x.dtype)

    def inverse(self, x: torch.Tensor) -> torch.Tensor:
        return x / self._scale.view(1, 1, -1).to(device=x.device, dtype=x.dtype)


def _fit_per_track_scale(
    values: torch.Tensor,
    track_names: Sequence[str],
    seed: int,
    input_space: str = "raw",
    output_space: str = "scaled",
) -> _PerTrackScale:
    """Fit a per-track scale as the mean over a seeded bootstrap sample of rows.

    The bootstrap draw derives entirely from ``seed`` so the fit is reproducible: the
    same seed selects the same rows and yields identical parameters.
    """
    n_rows = values.shape[0]
    generator = torch.Generator().manual_seed(seed)
    sampled = torch.randint(0, n_rows, (n_rows,), generator=generator)
    scale = values[sampled].mean(dim=(0, 1)).to(torch.float64) + 1.0  # +1 keeps scale > 0
    return _PerTrackScale(scale, track_names, seed, input_space, output_space)


_SYNTHETIC_RECONSTRUCTORS: Mapping[tuple[str, str], Callable[[TargetStageRecord], TargetTransform]] = {
    (_PerTrackScale.NAME, _PerTrackScale.VERSION): lambda record: _PerTrackScale(
        torch.tensor(list(record.parameters["scale"]), dtype=torch.float64),  # type: ignore[arg-type]
        record.track_names,
        int(record.parameters["seed"]),  # type: ignore[call-overload]
        record.input_space,
        record.output_space,
    ),
}


def test_fitted_scale_is_seed_deterministic() -> None:
    """The same seed reproduces identical fitted parameters; a different seed differs."""
    track_names = ["a", "b", "c"]
    values = torch.rand(20, 4, 3, dtype=torch.float64) * 10.0

    fit_a = _fit_per_track_scale(values, track_names, seed=7)
    fit_b = _fit_per_track_scale(values, track_names, seed=7)
    fit_other = _fit_per_track_scale(values, track_names, seed=8)

    torch.testing.assert_close(fit_a.record.parameters["scale"], fit_b.record.parameters["scale"], rtol=0.0, atol=0.0)
    assert fit_a.record.parameters["scale"] != fit_other.record.parameters["scale"]


def test_persist_and_reconstruct_fitted_pipeline_round_trips() -> None:
    """A data-fitted pipeline persists to zarr and reconstructs with identical identity."""
    track_names = ["a", "b", "c"]
    values = torch.rand(20, 4, 3, dtype=torch.float64) * 10.0
    pipeline = TargetPipeline([_fit_per_track_scale(values, track_names, seed=11)])

    root = zarr.group(store=MemoryStore())
    assert persist_fitted_pipeline(root, pipeline, "human") is True

    loaded = load_fitted_pipeline_records(root, "human")
    assert loaded is not None
    records, fingerprint = loaded
    assert fingerprint == pipeline.fingerprint
    # Provenance is excluded from the fingerprint, so assert it survives persist/load explicitly.
    assert [(r.generator, r.regrex_version) for r in records] == [
        (r.generator, r.regrex_version) for r in pipeline.records
    ]

    rebuilt = reconstruct_pipeline(records, registry=_SYNTHETIC_RECONSTRUCTORS)
    assert rebuilt.fingerprint == pipeline.fingerprint
    # Reconstruction round-trips provenance too: the registry rebuilds transforms whose
    # records carry the same generator/regrex_version they were persisted with.
    assert [(r.generator, r.regrex_version) for r in rebuilt.records] == [
        (r.generator, r.regrex_version) for r in records
    ]
    target = torch.rand(2, 4, 3, dtype=torch.float64) * 5.0
    torch.testing.assert_close(rebuilt.forward(target), pipeline.forward(target), rtol=0.0, atol=0.0)


def test_persist_skips_fully_external_pipeline() -> None:
    """Borzoi-only pipelines are reconstructed from config, so nothing is persisted."""
    pipeline = _borzoi_pipeline(["a", "b"])
    root = zarr.group(store=MemoryStore())

    assert persist_fitted_pipeline(root, pipeline, "human") is False
    assert TARGET_PROCESSING_GROUP not in root
    assert load_fitted_pipeline_records(root, "human") is None


# --------------------------------------------------------------------------------------
# Mixed external + data-fitted pipelines: a custom registry must not hide the built-ins
# --------------------------------------------------------------------------------------


def _mixed_pipeline(track_names: Sequence[str], seed: int = 3) -> TargetPipeline:
    """Built-in Borzoi squashed-scale followed by a data-fitted per-track scale."""
    values = torch.rand(20, 4, len(track_names), dtype=torch.float64) * 10.0
    fitted = _fit_per_track_scale(values, track_names, seed, input_space="squashed", output_space="scaled")
    return TargetPipeline([_borzoi_transform(track_names), fitted])


def test_persist_writes_every_stage_of_a_mixed_pipeline() -> None:
    """One fitted stage makes the whole pipeline persistable, built-in stages included."""
    pipeline = _mixed_pipeline(["a", "b", "c"])
    root = zarr.group(store=MemoryStore())

    assert persist_fitted_pipeline(root, pipeline, "human") is True

    loaded = load_fitted_pipeline_records(root, "human")
    assert loaded is not None
    records, _ = loaded
    assert [record.name for record in records] == ["borzoi_squashed_scale", _PerTrackScale.NAME]


def test_custom_registry_merges_over_the_shipped_reconstructors() -> None:
    """A caller supplying only its fitted stage must still reconstruct built-in stages.

    Regression: a custom registry used to *replace* RECONSTRUCTORS, so reconstructing a
    persisted mixed pipeline raised KeyError on the built-in Borzoi stage.
    """
    pipeline = _mixed_pipeline(["a", "b", "c"])
    root = zarr.group(store=MemoryStore())
    persist_fitted_pipeline(root, pipeline, "human")
    loaded = load_fitted_pipeline_records(root, "human")
    assert loaded is not None
    records, fingerprint = loaded

    rebuilt = reconstruct_pipeline(records, registry=_SYNTHETIC_RECONSTRUCTORS)

    assert rebuilt.fingerprint == fingerprint == pipeline.fingerprint
    target = torch.rand(2, 4, 3, dtype=torch.float64) * 30.0
    torch.testing.assert_close(rebuilt.forward(target), pipeline.forward(target), rtol=0.0, atol=0.0)


def test_shipped_stage_reconstructs_when_a_custom_registry_is_given() -> None:
    """The built-in lookup stays reachable even for a pipeline of only built-in stages."""
    pipeline = _borzoi_pipeline(["a", "b"])

    rebuilt = reconstruct_pipeline(pipeline.records, registry=_SYNTHETIC_RECONSTRUCTORS)

    assert rebuilt.fingerprint == pipeline.fingerprint


def test_custom_entry_overrides_a_shipped_reconstructor() -> None:
    """A colliding key intentionally overrides the shipped entry, not the other way round."""
    pipeline = _borzoi_pipeline(["a", "b"])
    record = pipeline.records[0]
    sentinel = _fit_per_track_scale(
        torch.ones(4, 2, 2, dtype=torch.float64), record.track_names, seed=1, input_space="coverage"
    )

    rebuilt = reconstruct_transform(
        record, registry={(record.name, record.implementation_version): lambda _record: sentinel}
    )

    assert rebuilt is sentinel


def test_unknown_stage_still_raises_with_a_custom_registry() -> None:
    """Merging must not make an unregistered stage silently resolvable."""
    unknown = _fit_per_track_scale(
        torch.ones(4, 2, 2, dtype=torch.float64), ["a", "b"], seed=1, output_space="other"
    ).record
    empty: Mapping[tuple[str, str], Callable[[TargetStageRecord], TargetTransform]] = {}

    with pytest.raises(KeyError, match="no reconstructor registered"):
        reconstruct_transform(unknown, registry=empty)


# --------------------------------------------------------------------------------------
# Per-species namespacing and fingerprint verification of persisted pipelines
# --------------------------------------------------------------------------------------


def _fitted_pipeline(track_names: Sequence[str], seed: int) -> TargetPipeline:
    """A single-stage data-fitted pipeline, seeded so distinct seeds differ in identity."""
    values = torch.rand(20, 4, len(track_names), dtype=torch.float64) * 10.0
    return TargetPipeline([_fit_per_track_scale(values, track_names, seed)])


def test_persisted_pipelines_are_namespaced_per_species() -> None:
    """Persisting a second species must not overwrite the first: pipelines are per species."""
    human = _fitted_pipeline(["h1", "h2"], seed=1)
    mouse = _fitted_pipeline(["m1", "m2", "m3"], seed=2)
    root = zarr.group(store=MemoryStore())

    assert persist_fitted_pipeline(root, human, "human") is True
    assert persist_fitted_pipeline(root, mouse, "mouse") is True

    assert persisted_pipeline_species(root) == ["human", "mouse"]
    loaded_human = load_fitted_pipeline_records(root, "human")
    loaded_mouse = load_fitted_pipeline_records(root, "mouse")
    assert loaded_human is not None
    assert loaded_mouse is not None
    assert loaded_human[1] == human.fingerprint
    assert loaded_mouse[1] == mouse.fingerprint
    assert [record.track_names for record in loaded_human[0]] == [("h1", "h2")]
    assert [record.track_names for record in loaded_mouse[0]] == [("m1", "m2", "m3")]


def test_load_returns_none_for_a_species_without_persisted_records() -> None:
    """A store holding one species' records says nothing about another species."""
    root = zarr.group(store=MemoryStore())
    persist_fitted_pipeline(root, _fitted_pipeline(["h1", "h2"], seed=1), "human")

    assert load_fitted_pipeline_records(root, "mouse") is None


def test_persist_rejects_an_empty_species_name() -> None:
    """An unnamed species would silently share one slot again."""
    root = zarr.group(store=MemoryStore())

    with pytest.raises(ValueError, match="species must be a non-empty name"):
        persist_fitted_pipeline(root, _fitted_pipeline(["a", "b"], seed=1), "")


def test_load_rejects_a_fingerprint_that_disagrees_with_its_records() -> None:
    """A stale fingerprint paired with stages (a torn write) must not be trusted."""
    pipeline = _fitted_pipeline(["a", "b"], seed=1)
    root = zarr.group(store=MemoryStore())
    persist_fitted_pipeline(root, pipeline, "human")

    group = root[f"{TARGET_PROCESSING_GROUP}/human"]
    assert isinstance(group, zarr.Group)
    group.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = _fitted_pipeline(["a", "b"], seed=99).fingerprint

    with pytest.raises(ValueError, match="does not match"):
        load_fitted_pipeline_records(root, "human")


def test_load_rejects_stages_written_without_a_fingerprint() -> None:
    """The fingerprint is written last, so stages without one mean an interrupted write."""
    pipeline = _fitted_pipeline(["a", "b"], seed=1)
    root = zarr.group(store=MemoryStore())
    persist_fitted_pipeline(root, pipeline, "human")

    group = root[f"{TARGET_PROCESSING_GROUP}/human"]
    assert isinstance(group, zarr.Group)
    group.attrs.put({TARGET_PROCESSING_STAGES_ATTR: group.attrs[TARGET_PROCESSING_STAGES_ATTR]})

    with pytest.raises(ValueError, match="interrupted write"):
        load_fitted_pipeline_records(root, "human")


def _species_group(root: zarr.Group, name: str) -> None:
    """Create a minimal group the loader recognizes as a species group (``seq`` + ``target``)."""
    group = root.require_group(name)
    group.create_array("seq", shape=(1, 4), dtype="uint8")
    group.create_array("target", shape=(1, 2, 2), dtype="float32")


def _write_legacy_records(root: zarr.Group, pipeline: TargetPipeline) -> None:
    """Write the pre-namespacing layout: records directly on ``target_processing/``."""
    legacy = root.require_group(TARGET_PROCESSING_GROUP)
    legacy.attrs[TARGET_PROCESSING_STAGES_ATTR] = [record.to_dict() for record in pipeline.records]
    legacy.attrs[TARGET_PIPELINE_FINGERPRINT_ATTR] = pipeline.fingerprint


def test_legacy_unnamespaced_records_read_for_the_only_species() -> None:
    """A single-species store attributes its unnamespaced records unambiguously."""
    pipeline = _fitted_pipeline(["a", "b"], seed=1)
    root = zarr.group(store=MemoryStore())
    _species_group(root, "human")
    _write_legacy_records(root, pipeline)

    loaded = load_fitted_pipeline_records(root, "human")

    assert loaded is not None
    assert loaded[1] == pipeline.fingerprint
    # Unnamespaced records name no species, so nothing is reported as per-species.
    assert persisted_pipeline_species(root) == []


def test_legacy_unnamespaced_records_rejected_in_a_multi_species_store() -> None:
    """One species' fitted parameters must never be silently applied to another.

    Regression: the legacy slot names no species, so it was returned for any requested one.
    """
    root = zarr.group(store=MemoryStore())
    _species_group(root, "human")
    _species_group(root, "mouse")
    _write_legacy_records(root, _fitted_pipeline(["a", "b"], seed=1))

    with pytest.raises(ValueError, match=r"cannot be attributed to species 'mouse'"):
        load_fitted_pipeline_records(root, "mouse")
    with pytest.raises(ValueError, match=r"species groups \['human', 'mouse'\]"):
        load_fitted_pipeline_records(root, "human")


def test_legacy_unnamespaced_records_rejected_for_a_different_species() -> None:
    """A single-species store still refuses to hand its records to another species."""
    root = zarr.group(store=MemoryStore())
    _species_group(root, "human")
    _write_legacy_records(root, _fitted_pipeline(["a", "b"], seed=1))

    with pytest.raises(ValueError, match="cannot be attributed to species 'mouse'"):
        load_fitted_pipeline_records(root, "mouse")


def test_legacy_unnamespaced_records_rejected_without_an_identifiable_species() -> None:
    """No species group means no evidence of ownership, so the records are not guessed."""
    root = zarr.group(store=MemoryStore())
    _write_legacy_records(root, _fitted_pipeline(["a", "b"], seed=1))

    with pytest.raises(ValueError, match="no identifiable species group"):
        load_fitted_pipeline_records(root, "human")


def test_namespaced_records_are_read_without_species_group_evidence() -> None:
    """The ambiguity check is legacy-only: namespaced records already name their species."""
    pipeline = _fitted_pipeline(["a", "b"], seed=1)
    root = zarr.group(store=MemoryStore())
    persist_fitted_pipeline(root, pipeline, "human")

    loaded = load_fitted_pipeline_records(root, "human")

    assert loaded is not None
    assert loaded[1] == pipeline.fingerprint
