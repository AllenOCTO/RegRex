"""Tests for DatasetBuilder: the config-driven facade over zarr_build."""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pyBigWig
import pytest
import zarr
from omegaconf import OmegaConf

from regrex.data.dataset_builder import DatasetBuilder
from regrex.data.zarr_build import build_from_cfg


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    tmpdir = tempfile.mkdtemp()
    yield Path(tmpdir)
    shutil.rmtree(tmpdir)


@pytest.fixture
def synthetic_inputs(temp_dir: Path) -> dict[str, Path]:
    """Write a tiny synthetic FASTA/BED/BigWig triple, sufficient for `build_from_cfg`."""
    fasta_path = temp_dir / "test.fa"
    fasta_path.write_text(">chr1\n" + "ACGT" * 300 + "\n")

    bed_path = temp_dir / "test.bed"
    bed_path.write_text("chr1\t0\t1000\n")

    bw_path = temp_dir / "test.bw"
    bw = pyBigWig.open(str(bw_path), "w")
    bw.addHeader([("chr1", 1200)])
    bw.addEntries(["chr1"], [0], ends=[1000], values=[1.0])
    bw.close()

    return {"fasta": fasta_path, "bed": bed_path, "bw": bw_path}


def _build_cfg_dict(synthetic_inputs: dict[str, Path], out_zarr: Path) -> dict:
    return {
        "out_zarr": str(out_zarr),
        "sequence_length": 1000,
        "bin_size": 100,
        "batch_size": 8,
        "species": {
            "test_species": {
                "fasta": str(synthetic_inputs["fasta"]),
                "bed": str(synthetic_inputs["bed"]),
                "chrom_mapping": None,
                "bigwigs": {"celltype_A": str(synthetic_inputs["bw"])},
            }
        },
    }


def _job_config(synthetic_inputs: dict[str, Path], out_zarr: Path):
    return OmegaConf.create({"preprocess": _build_cfg_dict(synthetic_inputs, out_zarr)})


class TestDatasetBuilderConfig:
    def test_from_config_applies_overrides(self):
        job = DatasetBuilder.from_config(overrides={"preprocess.batch_size": 32})
        assert job.config.preprocess.batch_size == 32

    def test_from_config_none_override_keeps_default(self):
        default_job = DatasetBuilder.from_config()
        job = DatasetBuilder.from_config(overrides={"preprocess.batch_size": None})
        assert job.config.preprocess.batch_size == default_job.config.preprocess.batch_size

    def test_extra_overrides_win_over_keyword_overrides(self):
        job = DatasetBuilder.from_config(
            overrides={"preprocess.batch_size": 32},
            extra_overrides=["preprocess.batch_size=99"],
        )
        assert job.config.preprocess.batch_size == 99


class TestDatasetBuilderInputs:
    def test_from_inputs_builds_config_without_io(self, temp_dir: Path):
        tracks = {"track_B": temp_dir / "B.bw", "track_A": "A.bw"}
        job = DatasetBuilder.from_inputs(
            fasta=temp_dir / "reference.fa",
            regions="regions.bed",
            tracks=tracks,
            species="human",
            output=temp_dir / "dataset.zarr",
            sequence_length=1000,
            bin_size=100,
            batch_size=8,
            aggregation_method="sum",
            chrom_mapping=temp_dir / "mapping.tsv",
        )

        assert OmegaConf.to_container(job.config, resolve=True) == {
            "preprocess": {
                "out_zarr": str(temp_dir / "dataset.zarr"),
                "sequence_length": 1000,
                "bin_size": 100,
                "batch_size": 8,
                "aggregation_method": "sum",
                "species": {
                    "human": {
                        "fasta": str(temp_dir / "reference.fa"),
                        "bed": "regions.bed",
                        "bigwigs": {"track_B": str(temp_dir / "B.bw"), "track_A": "A.bw"},
                        "chrom_mapping": str(temp_dir / "mapping.tsv"),
                    }
                },
            }
        }
        assert list(job.config.preprocess.species.human.bigwigs) == ["track_B", "track_A"]
        tracks.clear()
        preview = job.preview()
        assert preview.compatibility == ()
        assert preview.non_serializable == ()
        assert preview.estimated_work == {"n_species": 1, "n_bigwigs": 2}
        assert not job.output_dir.exists()
        saved = job.save_config(temp_dir / "config.yaml")
        assert DatasetBuilder(OmegaConf.load(saved)).experiment_id == job.experiment_id

    def test_from_inputs_defaults(self):
        job = DatasetBuilder.from_inputs(
            fasta="reference.fa",
            regions="regions.bed",
            tracks={"track": "signal.bw"},
            species="human",
            output="dataset.zarr",
            sequence_length=1000,
        )
        assert job.config.preprocess.bin_size is None
        assert job.config.preprocess.batch_size == 64
        assert job.config.preprocess.aggregation_method == "mean"
        assert job.config.preprocess.species.human.chrom_mapping is None

    @pytest.mark.parametrize(
        "overrides, message",
        [
            ({"species": " "}, "non-empty names"),
            ({"tracks": {}}, "non-empty names"),
            ({"tracks": {"": "signal.bw"}}, "non-empty names"),
            ({"sequence_length": 0}, "sequence_length must be a positive integer"),
            ({"sequence_length": True}, "sequence_length must be a positive integer"),
            ({"bin_size": -1}, "bin_size must be a positive integer"),
            ({"bin_size": 1.5}, "bin_size must be a positive integer"),
            ({"batch_size": 0}, "batch_size must be a positive integer"),
            ({"aggregation_method": "median"}, "aggregation_method must be"),
        ],
    )
    def test_from_inputs_rejects_invalid_arguments(self, overrides, message):
        inputs = {
            "fasta": "reference.fa",
            "regions": "regions.bed",
            "tracks": {"track": "signal.bw"},
            "species": "human",
            "output": "dataset.zarr",
            "sequence_length": 1000,
        }
        inputs.update(overrides)
        with pytest.raises(ValueError, match=message):
            DatasetBuilder.from_inputs(**inputs)


class TestDatasetBuilderIdentity:
    def test_composed_config_identity_and_preview_ignore_hydra(self, temp_dir: Path):
        job = DatasetBuilder.from_config(overrides={"preprocess.out_zarr": str(temp_dir / "dataset.zarr")})
        assert OmegaConf.is_missing(job.config.hydra.runtime, "output_dir")
        assert OmegaConf.is_missing(job.config.hydra.job, "num")
        without_hydra = OmegaConf.masked_copy(job.config, [key for key in job.config if key != "hydra"])

        experiment_id = job.experiment_id
        assert experiment_id == DatasetBuilder(without_hydra).experiment_id
        preview = job.preview()
        assert preview.experiment_id == experiment_id
        assert preview.output_dir == temp_dir / "dataset.zarr"
        assert preview.non_serializable == ()
        assert not preview.output_dir.exists()

        job.config.hydra.runtime.output_dir = str(temp_dir / "hydra_run")
        job.config.preprocess.out_zarr = str(temp_dir / "moved.zarr")
        assert job.experiment_id == experiment_id

    def test_experiment_id_stable_for_equivalent_config(self, temp_dir: Path, synthetic_inputs):
        config = _job_config(synthetic_inputs, temp_dir / "dataset.zarr")
        job_a = DatasetBuilder(config)
        job_b = DatasetBuilder(config.copy())
        assert job_a.experiment_id == job_b.experiment_id

    def test_experiment_id_changes_with_scientific_config(self, temp_dir: Path, synthetic_inputs):
        config = _job_config(synthetic_inputs, temp_dir / "dataset.zarr")
        job = DatasetBuilder(config)
        changed = config.copy()
        changed.preprocess.sequence_length = 2000
        assert job.experiment_id != DatasetBuilder(changed).experiment_id

    def test_experiment_id_ignores_output_store(self, temp_dir: Path, synthetic_inputs):
        config = _job_config(synthetic_inputs, temp_dir / "first.zarr")
        moved = config.copy()
        moved.preprocess.out_zarr = str(temp_dir / "second.zarr")

        assert DatasetBuilder(config).experiment_id == DatasetBuilder(moved).experiment_id


class TestDatasetBuilderPreview:
    def test_preview_performs_no_io(self, monkeypatch, temp_dir: Path, synthetic_inputs):
        """`preview()` must not touch build_from_cfg or the filesystem it writes to."""
        called = False

        def fail_if_called(*_args, **_kwargs):
            nonlocal called
            called = True
            raise AssertionError("preview() must not call build_from_cfg")

        monkeypatch.setattr("regrex.data.dataset_builder.build_from_cfg", fail_if_called)
        out_zarr = temp_dir / "dataset.zarr"
        job = DatasetBuilder(_job_config(synthetic_inputs, out_zarr))

        preview = job.preview()

        assert called is False
        assert not out_zarr.exists()
        assert preview.experiment_id == job.experiment_id
        assert preview.output_dir == out_zarr
        assert preview.compatibility == ()
        assert preview.non_serializable == ()
        assert preview.estimated_work["n_species"] == 1

    def test_preview_reports_missing_species(self, temp_dir: Path):
        config = OmegaConf.create(
            {"preprocess": {"out_zarr": str(temp_dir / "dataset.zarr"), "sequence_length": 1000, "species": {}}}
        )
        preview = DatasetBuilder(config).preview()
        codes = {issue.code for issue in preview.compatibility}
        assert "no_species_configured" in codes

    def test_preview_warns_on_alignment_dir_with_single_species(self, temp_dir: Path, synthetic_inputs):
        cfg_dict = _build_cfg_dict(synthetic_inputs, temp_dir / "dataset.zarr")
        cfg_dict["alignment_dir"] = str(temp_dir)
        preview = DatasetBuilder(OmegaConf.create({"preprocess": cfg_dict})).preview()
        issue = next(i for i in preview.compatibility if i.code == "alignment_dir_needs_multiple_species")
        assert issue.severity == "warning"


class TestDatasetBuilderRunnerParity:
    @pytest.mark.parametrize("from_inputs", [False, True])
    def test_run_matches_direct_build_from_cfg(self, temp_dir: Path, synthetic_inputs, from_inputs):
        """`DatasetBuilder.run()` and the CLI's `build_from_cfg` call must agree."""
        direct_out = temp_dir / "direct.zarr"
        build_from_cfg(_build_cfg_dict(synthetic_inputs, direct_out))

        job_out = temp_dir / "job.zarr"
        if from_inputs:
            job = DatasetBuilder.from_inputs(
                fasta=synthetic_inputs["fasta"],
                regions=synthetic_inputs["bed"],
                tracks={"celltype_A": synthetic_inputs["bw"]},
                species="test_species",
                output=job_out,
                sequence_length=1000,
                bin_size=100,
                batch_size=8,
            )
        else:
            job = DatasetBuilder(_job_config(synthetic_inputs, job_out))
        result = job.run()

        direct_group = zarr.open_group(str(direct_out), mode="r")["test_species"]
        job_group = zarr.open_group(str(job_out), mode="r")["test_species"]
        assert (direct_group["seq"][:] == job_group["seq"][:]).all()
        assert (direct_group["target"][:] == job_group["target"][:]).all()
        assert result.output_dir == job_out


class TestDatasetBuilderResultAndArtifacts:
    @pytest.mark.parametrize("composed", [False, True])
    def test_run_writes_provenance_with_matching_experiment_id(self, temp_dir: Path, synthetic_inputs, composed):
        out_zarr = temp_dir / "dataset.zarr"
        config = _job_config(synthetic_inputs, out_zarr)
        if composed:
            job = DatasetBuilder.from_config()
            job.config.preprocess = config.preprocess
        else:
            job = DatasetBuilder(config)

        result = job.run()

        assert result.experiment_id == job.experiment_id
        assert result.provenance_path == out_zarr / "provenance.json"
        assert result.provenance_path.exists()
        assert result.provenance.experiment_id == job.experiment_id
        if composed:
            assert result.provenance.config["hydra"]["runtime"]["output_dir"] == "???"
            assert result.provenance.config["hydra"]["sweep"]["subdir"] == "${hydra.job.num}"
        assert result.provenance.config["preprocess"]["out_zarr"] == str(out_zarr)

    def test_save_config_round_trips_experiment_id(self, temp_dir: Path, synthetic_inputs):
        out_zarr = temp_dir / "dataset.zarr"
        job = DatasetBuilder(_job_config(synthetic_inputs, out_zarr))
        saved_path = job.save_config(temp_dir / "config.yaml")

        reloaded = DatasetBuilder(OmegaConf.load(saved_path))

        assert saved_path.exists()
        assert reloaded.experiment_id == job.experiment_id
