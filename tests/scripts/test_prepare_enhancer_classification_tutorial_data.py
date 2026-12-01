"""Tests for ``scripts/prepare_enhancer_classification_tutorial_data.py``: sequences, grouping and the store."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "prepare_enhancer_classification_tutorial_data.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("prepare_enhancer_classification_tutorial_data", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _table(**columns: list[str]) -> pd.DataFrame:
    rows = len(next(iter(columns.values())))
    blank = {column: ["NA"] * rows for column in ("Coordinates", "mm10 coordinates", "hg38 coordinates")}
    return pd.DataFrame({**blank, **columns})


def test_interval_nested_in_a_long_one_joins_its_group():
    """C lies inside A but not B; comparing only sorted neighbours would leave C alone."""
    groups = _load().overlap_groups(
        _table(**{"mm10 coordinates": ["chr1:0-1000", "chr1:100-200", "chr1:500-600", "chr1:2000-2100"]})
    )
    assert groups[0] == groups[1] == groups[2]
    assert groups[3] != groups[0]


def test_groups_join_across_columns_and_respect_chromosomes():
    """A mouse row and a human row are linked through their shared hg38 ortholog interval."""
    groups = _load().overlap_groups(
        _table(
            **{
                "Coordinates": ["chr1:0-500", "chr5:0-500", "chr2:0-500"],
                "mm10 coordinates": ["chr1:0-500", "NA", "chr2:0-500"],
                "hg38 coordinates": ["chr8:100-600", "chr8:400-900", "chr9:100-600"],
            }
        )
    )
    assert groups[0] == groups[1]
    assert groups[2] != groups[0]


def test_store_keeps_one_validated_row_per_sequence_in_class_order(tmp_path):
    """Only labelled rows with a class enter the store, deduplicated by sequence, with one-hot targets."""
    module = _load()
    table = pd.DataFrame(
        {
            "enhancer_id": ["e0", "e1", "e2", "e3", "e4"],
            "genome": ["mm10"] * 5,
            "primary_tcp": ["Astro", "Sst", "Sst", "L5_ET", "Neuron"],
            "labeling": ["On_Target_strong", "On_Target_weak", "On_Target_weak", "No_Labeling_none", "On_Target_weak"],
            "cell_class": ["Non-neuronal", "GABAergic", "GABAergic", "Glutamatergic", None],
            "split": ["train", "val", "val", "test", "train"],
            "sequence": ["ACGT" * 100, "GGCC" * 100, "GGCC" * 100, "TTAA" * 100, "CCAA" * 100],
        }
    )
    data = module.write_store(table, tmp_path / "store.zarr").split("split")
    assert data.sequences["id"].tolist() == ["e0", "e1"]  # e2 duplicates e1, e3 unlabelled, e4 classless
    assert data.tracks["track_id"].tolist() == list(module.CLASSES)
    assert data.input_length == module.INPUT_LENGTH
    target = data.target()
    assert target.shape == (2, 1, len(module.CLASSES))
    assert target[:, 0].argmax(axis=1).tolist() == [
        module.CLASSES.index("Non-neuronal"),
        module.CLASSES.index("GABAergic"),
    ]
    assert data.seq(as_str=True)[0].strip(".") == "ACGT" * 100  # centred in padding ("." in strings)


def _fasta(path: Path, chromosomes: dict[str, str]):
    import pyfaidx

    path.write_text("".join(f">{name}\n{sequence}\n" for name, sequence in chromosomes.items()))
    return pyfaidx.Fasta(str(path))


def test_prepare_table_extracts_each_genome_with_one_based_inclusive_coordinates(tmp_path):
    """Exact bases from the row's own genome, 0-based half-open coordinates, ortholog groups kept together."""
    rng = np.random.default_rng(0)
    bases = np.array(list("ACGT"))
    mm10 = {f"chr{i}": "".join(rng.choice(bases, 200)) for i in range(1, 9)}
    hg38 = {f"chr{i}": "".join(rng.choice(bases, 200)) for i in range(1, 9)}
    genomes = {"mm10": _fasta(tmp_path / "mm10.fa", mm10), "hg38": _fasta(tmp_path / "hg38.fa", hg38)}

    rows = [
        # Enhancer ID, Species, Type, Coordinates, mm10 coordinates, hg38 coordinates, Primary TCP
        ("m0", "mm10", "Enhancer", "chr1:11-20", "chr1:11-20", "chr5:101-130", "Sst"),
        ("h0", "hg38", "Enhancer", "chr5:101-130", "NA", "chr5:101-130", "Sst"),  # ortholog of m0
        *[(f"m{i}", "mm10", "Enhancer", f"chr{i}:1-10", f"chr{i}:1-10", "NA", "Astro") for i in range(2, 9)],
        ("b0", "mm10", "Bashed enhancer", "chr1:31-40", "chr1:31-40", "NA", "L5_ET"),
        ("p0", "mm10", "Promoter", "0", "0", "NA", "Neuron"),
        ("n0", "mm10", "Enhancer", "chr1:51-60", "chr1:51-60", "NA", "Neuron"),
    ]
    source = pd.DataFrame(
        rows,
        columns=[
            "Enhancer ID",
            "Species",
            "Type",
            "Coordinates",
            "mm10 coordinates",
            "hg38 coordinates",
            "Primary TCP",
        ],
    )
    source["Secondary TCP/s"] = "NA"
    source["Class"] = "On_Target_strong"
    source["Original publication"] = "This paper"

    table = _load().prepare_table(source, genomes).set_index("enhancer_id")

    assert "b0" not in table.index and "p0" not in table.index  # no genomic interval
    assert table.loc["m0", ["chrom", "start", "end"]].tolist() == ["chr1", 10, 20]
    assert table.loc["m0", "sequence"] == mm10["chr1"][10:20]
    assert table.loc["h0", ["chrom", "start", "end"]].tolist() == ["chr5", 100, 130]
    assert table.loc["h0", "sequence"] == hg38["chr5"][100:130]  # hg38 row read from hg38, not mm10
    assert table.loc["m2", "sequence"] == mm10["chr2"][:10]
    assert table.loc["m0", ["fold", "split"]].tolist() == table.loc["h0", ["fold", "split"]].tolist()
    assert table.loc["m0", "cell_class"] == "GABAergic" and table.loc["m2", "cell_class"] == "Non-neuronal"
    assert pd.isna(table.loc["n0", "cell_class"])
    assert set(table["split"]) <= {"train", "val", "test"}
    assert table["split"].eq(np.select([table["fold"] == 0, table["fold"] == 1], ["test", "val"], "train")).all()
