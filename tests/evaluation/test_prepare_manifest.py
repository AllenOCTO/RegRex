"""Tests for prepare_manifest helper."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from regrex.evaluation.manifest import (
    EvalEntry,
    EvaluationManifest,
    ValidatedEnhancerEntry,
)
from regrex.evaluation.prepare_manifest import (
    _parse_fasta_arg,
    build_stage1_entry,
    build_validated_enhancer_entry,
    prepare_evaluation_manifest,
    prepare_validated_enhancer_eval,
    render_manifest_yaml,
)


def _write_csv(tmp_path: Path, rows: list[dict]) -> Path:
    path = tmp_path / "enhancers.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def _make_fasta(tmp_path: Path, name: str = "genome") -> Path:
    """Touch a placeholder FASTA file (path only; contents not parsed here)."""
    path = tmp_path / f"{name}.fa"
    path.write_text(">chr1\nACGT\n")
    return path


@pytest.fixture()
def fasta(tmp_path: Path) -> Path:
    return _make_fasta(tmp_path, "hg38")


@pytest.fixture(autouse=True)
def _isolate_default_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redirect the default manifest output into ``tmp_path`` so unit tests do
    not write into the real ``conf/eval/`` directory.

    Tests that explicitly verify the default location (or pass ``output_yaml``
    themselves) are unaffected because the wrapper only kicks in when
    ``output_yaml`` is ``None``.
    """
    import importlib

    mod = importlib.import_module("regrex.evaluation.prepare_manifest")

    original = mod.prepare_validated_enhancer_eval

    def wrapper(*args, output_yaml=None, **kwargs):
        if output_yaml is None:
            output_yaml = tmp_path / "default.manifest.yaml"
        return original(*args, output_yaml=output_yaml, **kwargs)

    import tests.evaluation.test_prepare_manifest as test_mod

    monkeypatch.setattr(test_mod, "prepare_validated_enhancer_eval", wrapper)


class TestManifestGeneration:
    def test_labels_sorted_alphabetically(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "Sst"},
                {"Enhancer ID": "e2", "Primary TCP": "Pvalb"},
                {"Enhancer ID": "e3", "Primary TCP": "Lamp5"},
            ],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        track_lines = [
            line.strip()
            for line in manifest.splitlines()
            if line.strip().endswith(": null") and "target_to_track" not in line
        ]
        assert track_lines == ["Lamp5: null", "Pvalb: null", "Sst: null"]

    def test_default_output_path_is_conf_eval(self, tmp_path: Path, fasta: Path) -> None:
        import importlib

        ppe_module = importlib.import_module("regrex.evaluation.prepare_manifest")

        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        manifest = ppe_module.prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        repo_root = Path(__file__).resolve().parents[2]
        yaml_path = repo_root / "conf" / "eval" / "enhancers.manifest.yaml"
        try:
            assert yaml_path.exists()
            assert yaml_path.read_text().strip() == manifest.strip()
        finally:
            yaml_path.unlink(missing_ok=True)

    def test_custom_output_path(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "L5_ET"}])
        out_yaml = tmp_path / "custom" / "mapping.yaml"
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
            output_yaml=out_yaml,
        )

        assert out_yaml.exists()
        assert out_yaml.read_text().strip() == manifest.strip()

    def test_manifest_contains_full_structure(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "L5_ET"}, {"Primary TCP": "L6_IT"}])
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        assert "manifest:" in manifest
        assert "entries:" in manifest
        assert "entry_type: validated_enhancer_eval" in manifest
        assert f"enhancer_table: {csv}" in manifest
        assert "coord_column: Coordinates" in manifest
        assert "species_column: Species" in manifest
        assert "target_column: Primary TCP" in manifest
        assert "fasta:" in manifest
        assert f"_default: {fasta}" in manifest
        assert "L5_ET: null" in manifest
        assert "L6_IT: null" in manifest
        assert "validated_enhancer_top1_accuracy" in manifest

    def test_multi_assembly_fasta(self, tmp_path: Path) -> None:
        hg38 = _make_fasta(tmp_path, "hg38")
        mm10 = _make_fasta(tmp_path, "mm10")
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "Sst", "Species": "hg38"},
                {"Enhancer ID": "e2", "Primary TCP": "Pvalb", "Species": "mm10"},
            ],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": hg38, "mm10": mm10},
        )

        assert f"hg38: {hg38}" in manifest
        assert f"mm10: {mm10}" in manifest

    def test_ignores_na_labels(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Primary TCP": "Sst"}, {"Primary TCP": None}],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        assert "Sst: null" in manifest
        assert "nan" not in manifest

    def test_deduplicates_labels(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Primary TCP": "Sst"}, {"Primary TCP": "Sst"}, {"Primary TCP": "Pvalb"}],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
        )

        assert manifest.count("Sst: null") == 1


class TestSpeciesFilter:
    def test_filter_restricts_labels(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "L5_ET", "Species": "hg38"},
                {"Enhancer ID": "e2", "Primary TCP": "L6_IT", "Species": "mm10"},
            ],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
            species_filter=["hg38"],
        )

        assert "L5_ET" in manifest
        assert "L6_IT" not in manifest
        assert "species_filter:" in manifest
        assert "- hg38" in manifest

    def test_filter_no_match_returns_empty_target_to_track(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Primary TCP": "L5_ET", "Species": "hg38"}],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
            species_filter=["mm10"],
        )

        assert "target_to_track:" in manifest
        assert "L5_ET" not in manifest


class TestFastaMapValidation:
    def test_empty_fasta_map_raises(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        with pytest.raises(ValueError, match="fasta_map"):
            prepare_validated_enhancer_eval(
                csv_path=csv,
                target_column="Primary TCP",
                fasta_map={},
                output_yaml=tmp_path / "out.yaml",
            )


class TestSequenceColumn:
    def test_sequence_column_written_into_manifest(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}],
        )
        manifest = prepare_validated_enhancer_eval(
            csv_path=csv,
            target_column="Primary TCP",
            sequence_column="Sequence",
            output_yaml=tmp_path / "out.yaml",
        )

        assert "sequence_column: Sequence" in manifest
        assert "fasta:" not in manifest

    def test_sequence_column_missing_in_csv_raises(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        with pytest.raises(ValueError, match="sequence_column 'Sequence' not found"):
            prepare_validated_enhancer_eval(
                csv_path=csv,
                target_column="Primary TCP",
                sequence_column="Sequence",
                output_yaml=tmp_path / "out.yaml",
            )

    def test_neither_fasta_nor_sequence_column_raises(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        with pytest.raises(ValueError, match="either"):
            prepare_validated_enhancer_eval(
                csv_path=csv,
                target_column="Primary TCP",
                output_yaml=tmp_path / "out.yaml",
            )


class TestBuildEntries:
    def test_validated_entry_seeds_target_to_track_with_nulls(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Primary TCP": "Sst"}, {"Enhancer ID": "e2", "Primary TCP": "Pvalb"}],
        )
        entry = build_validated_enhancer_entry(
            csv_path=csv, target_column="Primary TCP", model="m.ckpt", fasta_map={"_default": fasta}
        )
        assert entry["entry_type"] == "validated_enhancer_eval"
        assert entry["model"] == "m.ckpt"
        assert entry["enhancer_table"] == str(csv)
        assert entry["fasta"] == {"_default": str(fasta)}
        assert entry["target_to_track"] == {"Pvalb": None, "Sst": None}

    def test_validated_entry_sequence_column_omits_fasta(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        entry = build_validated_enhancer_entry(csv_path=csv, target_column="Primary TCP", sequence_column="Sequence")
        assert entry["sequence_column"] == "Sequence"
        assert "fasta" not in entry

    def test_validated_entry_requires_fasta_or_sequence(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        with pytest.raises(ValueError, match="either"):
            build_validated_enhancer_entry(csv_path=csv, target_column="Primary TCP")

    def test_validated_entry_species_filter_restricts_labels(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "L5_ET", "Species": "hg38"},
                {"Enhancer ID": "e2", "Primary TCP": "L6_IT", "Species": "mm10"},
            ],
        )
        entry = build_validated_enhancer_entry(
            csv_path=csv, target_column="Primary TCP", fasta_map={"_default": fasta}, species_filter=["hg38"]
        )
        assert entry["species_filter"] == ["hg38"]
        assert entry["target_to_track"] == {"L5_ET": None}

    def test_stage1_entry_defaults(self) -> None:
        entry = build_stage1_entry(model="a.ckpt", dataset="demo/single_species")
        assert entry == {
            "entry_type": "stage1",
            "model": "a.ckpt",
            "dataset": "demo/single_species",
            "splits": ["test"],
        }

    def test_stage1_entry_optional_fields(self) -> None:
        entry = build_stage1_entry(
            model="a.ckpt",
            dataset="toy",
            name="A",
            splits=["val"],
            metrics=["mae"],
            eval_species=["hg38"],
            eval_tracks=["b", "a"],
        )
        assert entry["name"] == "A"
        assert entry["splits"] == ["val"]
        assert entry["metrics"] == ["mae"]
        assert entry["eval_species"] == ["hg38"]
        assert entry["eval_tracks"] == ["b", "a"]

    def test_stage1_entry_track_selection_can_disable_inheritance(self) -> None:
        assert "eval_tracks" not in build_stage1_entry(dataset="toy")
        assert build_stage1_entry(dataset="toy", eval_tracks=None)["eval_tracks"] is None
        with pytest.raises(ValueError, match="eval_tracks"):
            build_stage1_entry(dataset="toy", eval_tracks=["a", "a"])

    def test_stage1_entry_omits_model_when_absent(self) -> None:
        entry = build_stage1_entry(dataset="toy")
        assert "model" not in entry
        assert entry["dataset"] == "toy"

    def test_stage1_entry_inverse_transform(self) -> None:
        assert "inverse_transform" not in build_stage1_entry(dataset="toy")
        assert build_stage1_entry(dataset="toy", inverse_transform="auto")["inverse_transform"] == "auto"
        mapping = build_stage1_entry(dataset="toy", inverse_transform={"name": "borzoi_squashed_scale"})[
            "inverse_transform"
        ]
        assert mapping == {"name": "borzoi_squashed_scale"}

    def test_stage1_entry_requires_dataset(self) -> None:
        with pytest.raises(ValueError, match="dataset"):
            build_stage1_entry(model="m", dataset="")

    def test_validated_entry_omits_model_when_absent(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        entry = build_validated_enhancer_entry(csv_path=csv, target_column="Primary TCP", sequence_column="Sequence")
        assert "model" not in entry

    def test_validated_entry_model_groups(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Primary TCP": "Sst"}, {"Enhancer ID": "e2", "Primary TCP": "Pvalb"}],
        )
        entry = build_validated_enhancer_entry(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"_default": fasta},
            model_groups=[["enf_a", "enf_b"], ["cnn_1"]],
        )
        assert "model" not in entry
        assert "target_to_track" not in entry
        groups = entry["model_groups"]
        assert [g["models"] for g in groups] == [["enf_a", "enf_b"], ["cnn_1"]]
        # Each group gets its own seeded null mapping to fill in.
        assert all(g["target_to_track"] == {"Pvalb": None, "Sst": None} for g in groups)

    def test_validated_entry_model_and_groups_raises(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(tmp_path, [{"Primary TCP": "Sst"}])
        with pytest.raises(ValueError, match="not both"):
            build_validated_enhancer_entry(
                csv_path=csv,
                target_column="Primary TCP",
                fasta_map={"_default": fasta},
                model="m",
                model_groups=[["a"]],
            )

    def test_class_column_autodetected_by_default(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT", "Class": "On_Target_strong"}],
        )
        entry = build_validated_enhancer_entry(csv_path=csv, target_column="Primary TCP", sequence_column="Sequence")
        assert entry["class_column"] == "Class"
        assert entry["positive_class_prefixes"] == ["On_Target"]

    def test_class_column_absent_when_no_class_column(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        entry = build_validated_enhancer_entry(csv_path=csv, target_column="Primary TCP", sequence_column="Sequence")
        assert "class_column" not in entry
        assert "positive_class_prefixes" not in entry

    def test_explicit_class_column_overrides_autodetect(self, tmp_path: Path) -> None:
        csv = _write_csv(
            tmp_path,
            [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT", "Class": "x", "Hit": "y"}],
        )
        entry = build_validated_enhancer_entry(
            csv_path=csv, target_column="Primary TCP", sequence_column="Sequence", class_column="Hit"
        )
        assert entry["class_column"] == "Hit"


class TestCombinedManifest:
    def test_round_trips_through_evaluation_manifest(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst"}])
        validated = build_validated_enhancer_entry(
            csv_path=csv, target_column="Primary TCP", model="b.ckpt", fasta_map={"_default": fasta}
        )
        stage1 = build_stage1_entry(model="a.ckpt", dataset="demo/single_species")
        out = tmp_path / "combined.manifest.yaml"

        prepare_evaluation_manifest([stage1, validated], output_yaml=out)
        assert out.exists()

        manifest = EvaluationManifest.from_config(OmegaConf.load(out))
        assert [type(e) for e in manifest.entries] == [EvalEntry, ValidatedEnhancerEntry]
        assert manifest.entries[0].dataset == "demo/single_species"
        # null target tracks normalize to empty lists ("skip this label") after parsing.
        assert manifest.entries[1].target_to_track == {"Sst": []}

    def test_shared_model_list_fans_out_across_entries(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        validated = build_validated_enhancer_entry(
            csv_path=csv, target_column="Primary TCP", sequence_column="Sequence"
        )
        stage1 = build_stage1_entry(dataset="demo/single_species")
        assert "model" not in validated and "model" not in stage1
        out = tmp_path / "shared.manifest.yaml"

        prepare_evaluation_manifest([stage1, validated], output_yaml=out, shared={"model": ["m1", "m2"]})

        manifest = EvaluationManifest.from_config(OmegaConf.load(out))
        # 2 entries x 2 shared models = 4 evaluations.
        assert len(manifest.entries) == 4
        assert {e.model for e in manifest.stage1_entries} == {"m1", "m2"}
        assert {e.model for e in manifest.validated_enhancer_entries} == {"m1", "m2"}

    def test_render_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="no entries"):
            render_manifest_yaml([])


class TestParseFastaArg:
    def test_keyed_entries(self) -> None:
        result = _parse_fasta_arg(["hg38=/path/hg38.fa", "mm10=/path/mm10.fa"])
        assert result == {"hg38": "/path/hg38.fa", "mm10": "/path/mm10.fa"}

    def test_bare_path_stored_as_default(self) -> None:
        result = _parse_fasta_arg(["/path/to/genome.fa"])
        assert result == {"_default": "/path/to/genome.fa"}

    def test_mixing_bare_and_keyed_raises(self) -> None:
        with pytest.raises(ValueError, match="Cannot mix"):
            _parse_fasta_arg(["/bare/path.fa", "hg38=/keyed.fa"])

    def test_mixing_keyed_then_bare_raises(self) -> None:
        with pytest.raises(ValueError, match="Cannot mix"):
            _parse_fasta_arg(["hg38=/keyed.fa", "/bare/path.fa"])


class TestGuideRecipesParse:
    """The Python recipes in docs/guides/validated_enhancers.md must yield manifests that parse."""

    @staticmethod
    def _parse(yaml_path: Path) -> EvaluationManifest:
        return EvaluationManifest.from_config(OmegaConf.load(yaml_path))

    def test_combined_recipe_fans_out_one_matched_cohort(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst"}])
        entries = [
            build_stage1_entry(dataset="demo/single_species", datamodule="demo/default", splits=["test"], name="bench"),
            build_validated_enhancer_entry(csv_path=csv, target_column="Primary TCP", fasta_map={"hg38": fasta}),
        ]
        output = tmp_path / "combined.manifest.yaml"
        prepare_evaluation_manifest(
            entries,
            output_yaml=output,
            shared={"model": ["model_a", "model_b"], "cohort": "motor_cortex", "restrict_to_shared_targets": True},
        )
        validated = self._parse(output).validated_enhancer_entries
        assert [e.name for e in validated] == ["model_a", "model_b"]
        assert {e.cohort for e in validated} == {"motor_cortex"}
        assert all(e.restrict_to_shared_targets for e in validated)

    def test_model_groups_recipe_fans_out_one_matched_cohort(self, tmp_path: Path, fasta: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst"}])
        entry = build_validated_enhancer_entry(
            csv_path=csv,
            target_column="Primary TCP",
            fasta_map={"hg38": fasta},
            cohort="motor_cortex",
            model_groups=[["enformer_a", "enformer_b"], ["dilatedcnn_1", "dilatedcnn_2"]],
        )
        assert entry["cohort"] == "motor_cortex"
        output = tmp_path / "grouped.manifest.yaml"
        prepare_evaluation_manifest([entry], output_yaml=output)
        validated = self._parse(output).validated_enhancer_entries
        assert [e.name for e in validated] == ["enformer_a", "enformer_b", "dilatedcnn_1", "dilatedcnn_2"]
        assert {e.cohort for e in validated} == {"motor_cortex"}
