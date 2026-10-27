"""Write a small synthetic supervised store with one acceptance config's geometry.

Rows sit on chr1-chr4 (training) and chr8/chr18 (the packaged datamodules' validation
chromosomes). Windows are unpadded and declare so (``left_pad``/``right_pad`` and the
target-invalidity counts are 0), so every content mask is all ``True`` by declaration,
not by the loader's fallback. Targets are Poisson counts in ``(N, output_bins, C)``,
already at the model's output resolution, so no crop or pad reconciles them. Track IDs
are deliberately unsorted to expose any reordering. The values carry no biology.

Usage::

    uv run python examples/training_acceptance/make_store.py dilated_cnn /tmp/acceptance/dilated_cnn.zarr
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from regrex.data.storage.annotation_access import publish_frame
from regrex.data.storage.annotations import GEOMETRY_VARIABLES
from regrex.data.storage.store_arrays import write_species_arrays
from regrex.data.storage.target_storage import publish_target_metadata
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import NUM_BASES

logger = setup_logger(__name__)

SPECIES = "Homo_sapiens"  # conf/data/single_species.yaml
TRACK_IDS = ("track_c", "track_a", "track_b")
_TRAIN_CHROMS = ("chr1", "chr2", "chr3", "chr4")
_VAL_CHROMS = ("chr8", "chr18")
_PRODUCED_BY = "examples/training_acceptance/make_store.py"


@dataclass(frozen=True)
class Geometry:
    """Store shape matching one acceptance config: ``seq (N, input_length)``, ``target (N, output_bins, C)``."""

    input_length: int
    output_bins: int
    n_train: int = 8
    n_val: int = 4


GEOMETRIES = {
    "dilated_cnn": Geometry(input_length=128, output_bins=1),
    "enformer": Geometry(input_length=2048, output_bins=8),
    "borzoi": Geometry(input_length=8192, output_bins=64, n_train=4, n_val=2),
    "alphagenome": Geometry(input_length=2048, output_bins=16, n_train=4, n_val=2),
}


def write_store(path: str | Path, geometry: Geometry, *, track_ids: tuple[str, ...] = TRACK_IDS, seed: int = 0) -> str:
    """Write a new store at ``path`` and return it; refuses to overwrite an existing path."""
    path = Path(path)
    if path.exists():
        msg = f"{path} exists; choose a new store path."
        logger.error(msg)
        raise FileExistsError(msg)
    rng = np.random.default_rng(seed)
    n = geometry.n_train + geometry.n_val
    chromosomes = [_TRAIN_CHROMS[i % len(_TRAIN_CHROMS)] for i in range(geometry.n_train)]
    chromosomes += [_VAL_CHROMS[i % len(_VAL_CHROMS)] for i in range(geometry.n_val)]
    starts = np.arange(n, dtype=np.int64) * (geometry.input_length + 1000)
    sequences = pd.DataFrame(
        {
            "id": [f"seq_{i}" for i in range(n)],
            "chromosome": chromosomes,
            "start": starts,
            "end": starts + geometry.input_length,
            **{name: np.zeros(n, dtype=np.int64) for name in GEOMETRY_VARIABLES},
        }
    )
    seq = rng.integers(0, NUM_BASES, size=(n, geometry.input_length), dtype=np.int8)
    target = rng.poisson(3.0, size=(n, geometry.output_bins, len(track_ids))).astype(np.float32)
    write_species_arrays(path, SPECIES, seq=seq, targets={"target": target}, ids=list(sequences["id"]))
    tracks = pd.DataFrame({"track_id": list(track_ids)})
    variables = dict.fromkeys(GEOMETRY_VARIABLES, "Unpadded synthetic window: 0.")
    publish_frame(
        path,
        SPECIES,
        "sequences",
        sequences,
        description="Synthetic sequences.",
        variables=variables,
        produced_by=_PRODUCED_BY,
    )
    publish_frame(path, SPECIES, "tracks", tracks, description="Synthetic tracks.", produced_by=_PRODUCED_BY)
    publish_target_metadata(path, SPECIES, {"target": {"kind": "counts"}})
    return str(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family", choices=sorted(GEOMETRIES))
    parser.add_argument("path", type=Path)
    parser.add_argument("--tracks", nargs="+", default=list(TRACK_IDS), help="Track IDs, in store order.")
    args = parser.parse_args()
    write_store(args.path, GEOMETRIES[args.family], track_ids=tuple(args.tracks))


if __name__ == "__main__":
    main()
