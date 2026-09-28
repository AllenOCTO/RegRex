"""Immutable data-view contracts; storage and array operations are not implemented."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

from ._contracts import _OMITTED, _Omitted, _unsupported

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import pandas as pd
    import torch
    import xarray as xr

type _Array = npt.NDArray[np.generic] | torch.Tensor
type _Selection = str | Sequence[str] | pd.Series


class _RequiredTargetMetadata(TypedDict):
    kind: Literal["counts", "continuous", "binary", "categorical"]


class TargetMetadata(_RequiredTargetMetadata, total=False):
    """Required scientific kind and optional categorical class order for a target array."""

    class_order: Sequence[str]


class Data:
    """Describe a dataset without loading sequence or target values.

    Target behavior: ``path`` and ``config`` are alternatives. Named configs are
    discovered in Hydra's ``data/`` group, including external search paths.
    ``config_dirs`` captures search directories using ``set_config_dirs``
    semantics; later global changes do not affect this declaration.
    Opening reads metadata only; selections and loading return new views.
    All construction, access and operations currently raise NotImplementedError.
    """

    def __init__(
        self,
        path: str | Path | None = None,
        *,
        config: str | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
        **config_params: object,
    ) -> None:
        """Declare a store path or named data config with explicit config parameters."""
        _unsupported("Data")

    @classmethod
    def from_arrays(
        cls,
        seq: _Array,
        targets: _Array | Mapping[str, _Array],
        *,
        tracks: pd.DataFrame,
        sequences: pd.DataFrame,
        species: str,
        target_metadata: Mapping[str, TargetMetadata],
        duplicate_sequence_policy: Literal["auto", "allow", "reject"] = "auto",
    ) -> Data:
        """Declare one species group of in-memory data from explicitly supplied metadata.

        Args:
            seq: Canonically encoded integer DNA, shape ``(N, L)``.
            targets: Numeric targets, shape ``(N, output_bins, C)``, or named
                arrays of that shape. Target kind must be declared, not inferred.
            tracks: Track annotations with explicit ``track_id`` values for the C tracks.
            sequences: Annotations for N rows with unique row IDs, split/fold
                columns or real chromosome/start/end coordinates.
            species: Species label for this group of arrays and annotations.
            target_metadata: Metadata keyed by target array name. An unnamed target
                array uses ``"target"``; categorical targets require ``class_order``.
            duplicate_sequence_policy: DNA duplicate policy. ``"auto"`` permits
                equal DNA only when every duplicate row has a complete real and
                distinct chromosome/start/end coordinate tuple, since short
                sequences at distinct genomic loci can match; it rejects
                coordinate-free and same-locus duplicates. ``"allow"`` and
                ``"reject"`` explicitly override that policy.

        Scientific metadata validation and storage remain unsupported in this
        contract-only scaffold. A future persisted store records and verifies the
        selected duplicate policy. Values are never used to infer kind, class
        order or species.
        """
        _unsupported("Data.from_arrays")

    def select(
        self,
        *,
        species: str | None = None,
        tracks: _Selection | None = None,
        sequences: _Selection | None = None,
    ) -> Data:
        """Return a new selection by IDs or boolean annotation Series, never mutate self."""
        _unsupported("Data.select")

    def load(self) -> Data:
        """Return a new in-memory Data containing only the current selection."""
        _unsupported("Data.load")

    def to_zarr(self, path: str | Path) -> Data:
        """Persist the selection and return a new exportable Data, leaving self unchanged."""
        _unsupported("Data.to_zarr")

    def seq(self, ids: Sequence[str] | None = None, as_str: bool = False) -> _Array | list[str]:
        """Read integer DNA ``(B, L)`` for selected IDs, or decoded strings when requested."""
        _unsupported("Data.seq")

    def target(
        self,
        tracks: _Selection | None = None,
        sequences: _Selection | None = None,
        array: str = "target",
    ) -> _Array:
        """Read the named target values as ``(B, output_bins, C)``."""
        _unsupported("Data.target")

    def to_xarray(self) -> xr.Dataset:
        """Return a lazy signal dataset with sequence, bin and track dimensions."""
        _unsupported("Data.to_xarray")

    def preview(self) -> Mapping[str, object]:
        """Describe metadata, geometry, target capabilities and exportability without reading values."""
        _unsupported("Data.preview")

    def describe(self, *, num_workers: int = 0) -> pd.DataFrame:
        """Read all selected values in chunks for per-track statistics; default to no worker processes."""
        _unsupported("Data.describe")

    @property
    def config(self) -> Mapping[str, object]:
        """Return the data configuration, including recorded selections."""
        _unsupported("Data.config")

    @property
    def species(self) -> tuple[str, ...]:
        """Return the available species, never cell types."""
        _unsupported("Data.species")

    @property
    def tracks(self) -> pd.DataFrame:
        """Return track annotations; multi-species views require explicit species selection."""
        _unsupported("Data.tracks")

    @property
    def sequences(self) -> pd.DataFrame:
        """Return sequence annotations; multi-species views require explicit species selection."""
        _unsupported("Data.sequences")

    @property
    def targets(self) -> Mapping[str, Mapping[str, object]]:
        """Describe each target array for the selected species.

        Entries declare ``kind`` (counts, continuous, binary or categorical),
        derived ``output_bins`` and ``num_tracks`` (C), recorded ``processing``,
        and, for categorical targets, ``class_order``. No normalization strategy
        or scientific kind is inferred.
        """
        _unsupported("Data.targets")

    @property
    def split_options(self) -> tuple[str, ...]:
        """Return stored split choices; loading never generates splits."""
        _unsupported("Data.split_options")

    @property
    def input_length(self) -> int:
        """Return the selected species' sequence length L."""
        _unsupported("Data.input_length")

    @property
    def stranded(self) -> bool:
        """Report whether the selected data is stranded."""
        _unsupported("Data.stranded")

    @property
    def has_target_mask(self) -> bool:
        """Report target-mask presence, without implementing masking."""
        _unsupported("Data.has_target_mask")
