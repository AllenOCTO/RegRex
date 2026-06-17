"""Tests for prepare_manifest helper."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pytest
from omegaconf import OmegaConf

from enhancerdesigner.evaluation.manifest import (
    EvalEntry,
    EvaluationManifest,
    ValidatedEnhancerEntry,
)
from enhancerdesigner.evaluation.prepare_manifest import (
    _parse_fasta_arg,
    _parse_group_tokens,
    _run_combined_cli,
    _split_list,
    _stage1_entry_from_tokens,
    _validated_entry_from_tokens,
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

    mod = importlib.import_module("enhancerdesigner.evaluation.prepare_manifest")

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

        ppe_module = importlib.import_module("enhancerdesigner.evaluation.prepare_manifest")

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
        entry = build_stage1_entry(model="a.ckpt", dataset="single_species_toy")
        assert entry == {
            "entry_type": "stage1",
            "model": "a.ckpt",
            "dataset": "single_species_toy",
            "splits": ["test"],
        }

    def test_stage1_entry_optional_fields(self) -> None:
        entry = build_stage1_entry(
            model="a.ckpt", dataset="toy", name="A", splits=["val"], metrics=["mae"], eval_species=["hg38"]
        )
        assert entry["name"] == "A"
        assert entry["splits"] == ["val"]
        assert entry["metrics"] == ["mae"]
        assert entry["eval_species"] == ["hg38"]

    def test_stage1_entry_omits_model_when_absent(self) -> None:
        entry = build_stage1_entry(dataset="toy")
        assert "model" not in entry
        assert entry["dataset"] == "toy"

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
        stage1 = build_stage1_entry(model="a.ckpt", dataset="single_species_toy")
        out = tmp_path / "combined.manifest.yaml"

        prepare_evaluation_manifest([stage1, validated], output_yaml=out)
        assert out.exists()

        manifest = EvaluationManifest.from_config(OmegaConf.load(out))
        assert [type(e) for e in manifest.entries] == [EvalEntry, ValidatedEnhancerEntry]
        assert manifest.entries[0].dataset == "single_species_toy"
        # null target tracks normalize to empty lists ("skip this label") after parsing.
        assert manifest.entries[1].target_to_track == {"Sst": []}

    def test_shared_model_list_fans_out_across_entries(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        validated = build_validated_enhancer_entry(
            csv_path=csv, target_column="Primary TCP", sequence_column="Sequence"
        )
        stage1 = build_stage1_entry(dataset="single_species_toy")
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


class TestCombinedCLITokens:
    def test_split_list(self) -> None:
        assert _split_list("a, b ,c") == ["a", "b", "c"]
        assert _split_list(None) is None

    def test_parse_group_tokens_unknown_key_raises(self) -> None:
        with pytest.raises(ValueError, match="unknown key"):
            _parse_group_tokens(["bogus=1"], {"model"}, "--stage1")

    def test_parse_group_tokens_missing_eq_raises(self) -> None:
        with pytest.raises(ValueError, match="key=value"):
            _parse_group_tokens(["modelnoeq"], {"model"}, "--stage1")

    def test_stage1_tokens(self) -> None:
        entry = _stage1_entry_from_tokens(["model=a.ckpt", "dataset=toy", "splits=val,test", "name=A"])
        assert entry == {
            "entry_type": "stage1",
            "name": "A",
            "model": "a.ckpt",
            "dataset": "toy",
            "splits": ["val", "test"],
        }

    def test_validated_tokens_sequence_column(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        entry = _validated_entry_from_tokens(
            [f"csv={csv}", "target_column=Primary TCP", "sequence_column=Sequence", "model=m.ckpt"]
        )
        assert entry["entry_type"] == "validated_enhancer_eval"
        assert entry["sequence_column"] == "Sequence"
        assert entry["model"] == "m.ckpt"
        assert entry["target_to_track"] == {"Sst": None}

    def test_validated_tokens_keyed_fasta(self, tmp_path: Path) -> None:
        hg38 = _make_fasta(tmp_path, "hg38")
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Species": "hg38"}])
        entry = _validated_entry_from_tokens([f"csv={csv}", "target_column=Primary TCP", f"fasta=hg38={hg38}"])
        assert entry["fasta"] == {"hg38": str(hg38)}

    def test_validated_tokens_model_optional(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        entry = _validated_entry_from_tokens([f"csv={csv}", "target_column=Primary TCP", "sequence_column=Sequence"])
        assert "model" not in entry


class TestRunCombinedCli:
    @staticmethod
    def _args(tmp_path: Path, **overrides: object) -> argparse.Namespace:
        base = {
            "csv": None,
            "output_yaml": tmp_path / "out.yaml",
            "model": None,
            "model_group": None,
            "restrict_to_shared_targets": True,  # mirrors the CLI default
            "validated": None,
            "stage1": None,
        }
        base.update(overrides)
        return argparse.Namespace(**base)

    def test_global_model_fans_out_across_groups(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        args = self._args(
            tmp_path,
            model=["m1", "m2"],
            validated=[[f"csv={csv}", "target_column=Primary TCP", "sequence_column=Sequence"]],
            stage1=[["dataset=single_species_toy", "splits=test"]],
        )
        _run_combined_cli(args)

        manifest = EvaluationManifest.from_config(OmegaConf.load(args.output_yaml))
        assert len(manifest.entries) == 4
        assert {e.model for e in manifest.stage1_entries} == {"m1", "m2"}
        assert {e.model for e in manifest.validated_enhancer_entries} == {"m1", "m2"}

    def test_no_model_emits_placeholder(self, tmp_path: Path) -> None:
        args = self._args(tmp_path, stage1=[["dataset=single_species_toy", "splits=test"]])
        _run_combined_cli(args)
        cfg = OmegaConf.load(args.output_yaml)
        assert cfg.manifest.model == ""

    def test_mixing_csv_with_groups_raises(self, tmp_path: Path) -> None:
        args = self._args(tmp_path, csv=tmp_path / "x.csv", stage1=[["dataset=toy"]])
        with pytest.raises(ValueError, match="not both"):
            _run_combined_cli(args)

    def test_model_group_scaffolds_grouped_validated_and_flat_stage1(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        args = self._args(
            tmp_path,
            model_group=["enf_a,enf_b", "cnn_1"],
            validated=[[f"csv={csv}", "target_column=Primary TCP", "sequence_column=Sequence"]],
            stage1=[["dataset=single_species_toy", "splits=test"]],
        )
        _run_combined_cli(args)

        manifest = EvaluationManifest.from_config(OmegaConf.load(args.output_yaml))
        # Validated entry fans across all grouped models; stage1 runs the flattened union.
        assert {e.model for e in manifest.validated_enhancer_entries} == {"enf_a", "enf_b", "cnn_1"}
        assert {e.model for e in manifest.stage1_entries} == {"enf_a", "enf_b", "cnn_1"}

    def test_model_and_model_group_conflict_raises(self, tmp_path: Path) -> None:
        args = self._args(tmp_path, model=["m"], model_group=["a,b"], stage1=[["dataset=toy"]])
        with pytest.raises(ValueError, match="not both"):
            _run_combined_cli(args)

    def test_restrict_to_shared_targets_emitted_by_default(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        args = self._args(
            tmp_path,
            model_group=["enf_a,enf_b", "cnn_1"],
            validated=[[f"csv={csv}", "target_column=Primary TCP", "sequence_column=Sequence"]],
        )
        _run_combined_cli(args)
        cfg = OmegaConf.load(args.output_yaml)
        assert cfg.manifest.restrict_to_shared_targets is True

    def test_no_restrict_to_shared_targets_omits_field(self, tmp_path: Path) -> None:
        csv = _write_csv(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "Sst", "Sequence": "ACGT"}])
        args = self._args(
            tmp_path,
            restrict_to_shared_targets=False,
            validated=[[f"csv={csv}", "target_column=Primary TCP", "sequence_column=Sequence", "model=m"]],
        )
        _run_combined_cli(args)
        cfg = OmegaConf.load(args.output_yaml)
        assert "restrict_to_shared_targets" not in cfg.manifest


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
