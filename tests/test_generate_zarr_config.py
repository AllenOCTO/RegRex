"""The generic generator preserves unknowns; assay callers can declare meaning explicitly."""

import pytest
import yaml

from scripts.generate_zarr_config import generate_config


@pytest.mark.parametrize("declare", [False, True])
def test_generator_only_writes_explicit_declarations(tmp_path, declare):
    (tmp_path / "human").mkdir()
    for track in ("B", "A"):
        (tmp_path / "human" / f"{track}.bw").touch()
    (tmp_path / "hg38_windows.bed").touch()
    output = tmp_path / "build.yaml"
    generate_config(
        base_dir=tmp_path,
        genome_mapping={"Homo_sapiens": "hg38"},
        bed_dir=tmp_path,
        fasta_dir=tmp_path,
        output_path=output,
        out_zarr=tmp_path / "data.zarr",
        **({"target_kind": "continuous", "track_strand": "."} if declare else {}),
    )
    species = yaml.safe_load(output.read_text())["species"]["Homo_sapiens"]
    if declare:
        assert species["target_metadata"] == {"target": {"kind": "continuous"}}
        assert species["track_strands"] == {"A": ".", "B": "."}
    else:
        assert "target_metadata" not in species and "track_strands" not in species
