"""Tests for validated enhancer evaluation mode."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

import regrex.data.inputs.genomic_data as genomic_data_module
from regrex.evaluation.manifest import (
    EvaluationManifest,
    ValidatedEnhancerEntry,
    load_validated_enhancer_entry,
)
from regrex.evaluation.metrics_registry import (
    compute_validated_enhancer_per_row,
    validated_enhancer_specificity_ratio,
    validated_enhancer_target_rank,
    validated_enhancer_top1_accuracy,
    validated_enhancer_top1_top2_gap,
    validated_enhancer_topk_accuracy,
)
from regrex.evaluation.reporter import write_validated_enhancer_summary
from regrex.evaluation.validated_enhancers import (
    _ScoredEntry,
    _validate_scored_output,
    cohort_plot_subdirs,
    entry_plot_subdirs,
    finalize_validated_enhancer_entry,
    model_output_subdir,
    run_validated_enhancer_eval,
    supported_labels,
    validate_cohort_enhancer_ids,
)
from regrex.models.base import BaseModel


class _PresetScoreModel(BaseModel):
    def __init__(
        self, scores: torch.Tensor, target_names: list[str], input_length: int = 8, output_bins: int = 2
    ) -> None:
        super().__init__()
        self._scores = scores.float()
        self._target_names = target_names
        self._input_length = input_length
        self._output_bins = output_bins
        self._cursor = 0
        self._dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)

    def forward(
        self, x: torch.Tensor
    ) -> torch.Tensor:  # pragma: no cover - only forward_onehot is used in this eval mode
        batch_size = x.shape[0]
        return torch.zeros(batch_size, self._output_bins, len(self._target_names))

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        batch_size = x.shape[0]
        batch_scores = self._scores[self._cursor : self._cursor + batch_size]
        self._cursor += batch_size
        return batch_scores.unsqueeze(1).repeat(1, self._output_bins, 1)

    @property
    def target_names(self) -> list[str]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._input_length

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return self._output_bins


def _write_fasta(tmp_path, name: str = "genome", chrom_length: int = 1000) -> str:
    """Write a placeholder FASTA whose content is irrelevant to score-preset tests."""
    path = tmp_path / f"{name}.fa"
    path.write_text(f">chr1\n{'A' * chrom_length}\n")
    return str(path)


def _row_coord(index: int, region_length: int = 4) -> str:
    """Generate a non-overlapping coordinate for the i-th row."""
    start = index * region_length
    end = start + region_length
    return f"chr1:{start}-{end}"


def _write_table(tmp_path, rows: list[dict]) -> str:
    """Write rows to a CSV, auto-filling `Coordinates` when omitted."""
    enriched: list[dict] = []
    for i, row in enumerate(rows):
        enriched_row = dict(row)
        enriched_row.setdefault("Coordinates", _row_coord(i))
        enriched.append(enriched_row)
    path = tmp_path / "validated.csv"
    pd.DataFrame(enriched).to_csv(path, index=False)
    return str(path)


def _build_entry(
    table_path: str,
    mapping: dict[str, str | list[str] | None],
    fasta_path: str,
    metrics: list[str] | None = None,
) -> dict:
    return {
        "entry_type": "validated_enhancer_eval",
        "model": "dummy",
        "enhancer_table": table_path,
        "fasta": {"_default": fasta_path},
        "coord_column": "Coordinates",
        "species_column": "Species",
        "enhancer_id_column": "Enhancer ID",
        "target_column": "Primary TCP",
        "target_to_track": mapping,
        "batch_size": 2,
        "topk": 2,
        "metrics": metrics
        or [
            "validated_enhancer_top1_accuracy",
            "validated_enhancer_topk_accuracy",
            "validated_enhancer_target_rank",
            "validated_enhancer_specificity_ratio",
        ],
    }


class TestValidatedEnhancerEval:
    def test_synthetic_top1_accuracy(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "L0"},
                {"Enhancer ID": "e2", "Primary TCP": "L1"},
                {"Enhancer ID": "e3", "Primary TCP": "L2"},
                {"Enhancer ID": "e4", "Primary TCP": "L2"},
                {"Enhancer ID": "e5", "Primary TCP": "L1"},
            ],
        )
        scores = torch.tensor(
            [
                [0.9, 0.1, 0.0],
                [0.2, 0.8, 0.1],
                [0.1, 0.3, 0.7],
                [0.6, 0.2, 0.1],
                [0.2, 0.6, 0.4],
            ]
        )
        model = _PresetScoreModel(scores=scores, target_names=["track0", "track1", "track2"])
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"L0": "track0", "L1": "track1", "L2": "track2"}, fasta),
            model=model,
        )
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        top1 = result.summary_table[result.summary_table["metric"] == "validated_enhancer_top1_accuracy"]["value"].iloc[
            0
        ]
        assert top1 == pytest.approx(0.8)
        assert len(result.per_row_table) == 5

        plots_dir = tmp_path / "plots" / "dummy"
        expected = {"confusion_target_vs_predicted.png", "min_gap_per_celltype.png"}
        assert {p.name for p in plots_dir.iterdir()} == expected

        # run_validated_enhancer_eval no longer writes per-model tables; the
        # orchestrator concatenates and writes them at the top level.
        assert not list(tmp_path.glob("**/validated_enhancers__per_row.*"))

    @pytest.mark.parametrize("name", ["short", "entry_" * 20])
    def test_single_entry_figures_share_summary_directory(self, tmp_path: Path, name: str) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "L0"},
                {"Enhancer ID": "e2", "Primary TCP": "L1"},
            ],
        )
        model = _PresetScoreModel(scores=torch.tensor([[0.9, 0.1], [0.2, 0.8]]), target_names=["track0", "track1"])
        entry = load_validated_enhancer_entry(
            {**_build_entry(table_path, {"L0": "track0", "L1": "track1"}, fasta), "name": name},
            model=model,
        )
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)
        write_validated_enhancer_summary(result, tmp_path)

        plots_dir = tmp_path / "plots" / entry_plot_subdirs([name])[name]
        assert list((tmp_path / "plots").iterdir()) == [plots_dir]
        assert {path.name for path in plots_dir.iterdir()} == {
            "confusion_target_vs_predicted.png",
            "min_gap_per_celltype.png",
            "accuracy_per_celltype_by_model.png",
        }

    def test_model_output_subdir_slugifies_path_like_names(self) -> None:
        assert model_output_subdir("BG-human-enformer") == "BG-human-enformer"
        assert model_output_subdir("/data/model-zoo/M1/foo.ckpt") == "foo"
        assert model_output_subdir("relative/path/with spaces.ckpt") == "with_spaces"
        assert model_output_subdir("/data/foo.pt") == "foo.pt"
        assert model_output_subdir("") == "model"
        # A name made only of dots must not resolve to the plots directory or its parent.
        assert model_output_subdir("..") == "model"
        assert model_output_subdir("/data/..") == "model"

    def test_entry_plot_subdirs_keep_plain_names_without_collisions(self) -> None:
        names = ["BG-human-enformer", "/data/model-zoo/M1/foo.ckpt", "solo"]
        assert entry_plot_subdirs(names) == {name: model_output_subdir(name) for name in names}

    @pytest.mark.parametrize(
        ("names", "expected"),
        [
            # The same model in two cohorts, named by cohort.
            (["c1/m_full", "c2/m_full", "m_no_t1"], {"c1/m_full": "c1_m_full", "c2/m_full": "c2_m_full"}),
            # An unnamed fan-out over run directories.
            (["/runA/best.ckpt", "/runB/best.ckpt"], {"/runA/best.ckpt": "runA_best", "/runB/best.ckpt": "runB_best"}),
            # Same parent and basename: the whole reference is used.
            (
                ["/x/a/best.ckpt", "/y/a/best.ckpt"],
                {"/x/a/best.ckpt": "x_a_best.ckpt", "/y/a/best.ckpt": "y_a_best.ckpt"},
            ),
        ],
    )
    def test_entry_plot_subdirs_widen_only_colliding_names(self, names: list[str], expected: dict[str, str]) -> None:
        subdirs = entry_plot_subdirs(names)
        assert {name: subdirs[name] for name in expected} == expected
        for name in set(names) - set(expected):
            assert subdirs[name] == model_output_subdir(name)

    @pytest.mark.parametrize(
        "names",
        [
            ["m a", "m_a"],  # identical after sanitizing; a digest separates them
            ["Model", "model"],  # case-only difference collides on case-insensitive filesystems
            ["c1/m_full", "c2/m_full", "c1_m_full"],  # a widened name meets an existing plain one
        ],
    )
    def test_entry_plot_subdirs_are_distinct_and_order_independent(self, names: list[str]) -> None:
        subdirs = entry_plot_subdirs(names)
        assert len({subdir.casefold() for subdir in subdirs.values()}) == len(names)
        assert all(not subdir.startswith("_") and set(subdir) - {"."} for subdir in subdirs.values())
        assert entry_plot_subdirs(reversed(names)) == subdirs

    def test_cohort_plot_subdirs_sanitize_and_reject_clashes(self) -> None:
        assert cohort_plot_subdirs(["c1", "pair A", ".."]) == {"c1": "c1", "pair A": "pair_A", "..": "cohort"}
        with pytest.raises(
            ValueError, match=r"Cohorts \[\['pair A', 'pair_a'\]\] would share one comparison plot directory"
        ):
            cohort_plot_subdirs(["pair A", "pair_a", "c1"])

    def test_long_plot_subdirs_are_bounded_and_stay_distinct(self) -> None:
        deep = "/".join(f"experiment_{i:02d}_with_a_rather_long_directory_name" for i in range(6))
        names = [f"/{deep}/run_a/shared/best.ckpt", f"/{deep}/run_b/shared/best.ckpt"]
        subdirs = entry_plot_subdirs(names)
        # The full-name slugs exceed 300 characters and share their first 89; the digest separates them.
        assert [len(subdir) for subdir in subdirs.values()] == [100, 100]
        assert len(set(subdirs.values())) == 2
        assert entry_plot_subdirs(reversed(names)) == subdirs
        assert entry_plot_subdirs(["short/best.ckpt"]) == {"short/best.ckpt": "best"}

        (cohort_dir,) = cohort_plot_subdirs(["cohort " + "x" * 200]).values()
        assert len(cohort_dir) == 100 and cohort_dir.startswith("cohort_xxx")

    def test_manifest_validation_missing_and_extra_keys(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "Primary TCP": "B"},
            ],
        )
        model = _PresetScoreModel(scores=torch.ones((2, 2)), target_names=["track_a", "track_b"])

        with pytest.raises(ValueError, match="missing keys.*B"):
            load_validated_enhancer_entry(_build_entry(table_path, {"A": "track_a"}, fasta), model=model)

        with pytest.raises(ValueError, match="extra keys.*C"):
            load_validated_enhancer_entry(
                _build_entry(table_path, {"A": "track_a", "B": "track_b", "C": "track_a"}, fasta),
                model=model,
            )

    def test_manifest_validation_unknown_track_name(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "Primary TCP": "B"},
            ],
        )
        model = _PresetScoreModel(scores=torch.ones((2, 2)), target_names=["track_a", "track_b"])

        with pytest.raises(ValueError, match="not in model.target_names.*not_a_track"):
            load_validated_enhancer_entry(
                _build_entry(table_path, {"A": "track_a", "B": "not_a_track"}, fasta), model=model
            )

    def test_manifest_validation_missing_fasta(self, tmp_path) -> None:
        table_path = _write_table(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "A"}])
        model = _PresetScoreModel(scores=torch.ones((1, 1)), target_names=["track_a"])
        entry_cfg = _build_entry(table_path, {"A": "track_a"}, fasta_path=str(tmp_path / "does_not_exist.fa"))
        with pytest.raises(ValueError, match="FASTA paths"):
            load_validated_enhancer_entry(entry_cfg, model=model)

    def test_sequence_column_path(self, tmp_path) -> None:
        """When sequence_column is set, sequences come from the CSV directly (no fasta needed)."""
        input_length = 8
        seq_a = "ACGT" * (input_length // 4)
        seq_b = "TGCA" * (input_length // 4)
        path = tmp_path / "validated.csv"
        pd.DataFrame(
            [
                {"Enhancer ID": "e1", "Primary TCP": "A", "Sequence": seq_a},
                {"Enhancer ID": "e2", "Primary TCP": "B", "Sequence": seq_b},
            ]
        ).to_csv(path, index=False)

        scores = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
        model = _PresetScoreModel(scores=scores, target_names=["track_a", "track_b"], input_length=input_length)
        entry_cfg = {
            "entry_type": "validated_enhancer_eval",
            "model": "dummy",
            "enhancer_table": str(path),
            "sequence_column": "Sequence",
            "enhancer_id_column": "Enhancer ID",
            "target_column": "Primary TCP",
            "target_to_track": {"A": "track_a", "B": "track_b"},
            "batch_size": 2,
            "topk": 2,
            "metrics": ["validated_enhancer_top1_accuracy"],
        }
        entry = load_validated_enhancer_entry(entry_cfg, model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        top1 = result.summary_table[result.summary_table["metric"] == "validated_enhancer_top1_accuracy"]["value"].iloc[
            0
        ]
        assert top1 == pytest.approx(1.0)
        assert len(result.per_row_table) == 2

    def test_sequence_column_pads_or_crops_to_input_length(self, tmp_path) -> None:
        """Sequences off model.input_length are centre-cropped/padded and scored, not dropped."""
        input_length = 8
        path = tmp_path / "validated.csv"
        pd.DataFrame(
            [
                {"Enhancer ID": "e1", "Primary TCP": "A", "Sequence": "ACGTACGT"},  # exact length
                {"Enhancer ID": "e2", "Primary TCP": "A", "Sequence": "ACGT"},  # short -> padded
                {"Enhancer ID": "e3", "Primary TCP": "A", "Sequence": "ACGTACGTACGT"},  # long -> cropped
            ]
        ).to_csv(path, index=False)

        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]]),
            target_names=["track_a", "track_b"],
            input_length=input_length,
        )
        entry_cfg = {
            "entry_type": "validated_enhancer_eval",
            "model": "dummy",
            "enhancer_table": str(path),
            "sequence_column": "Sequence",
            "enhancer_id_column": "Enhancer ID",
            "target_column": "Primary TCP",
            "target_to_track": {"A": "track_a"},
            "batch_size": 4,
            "topk": 1,
            "metrics": ["validated_enhancer_top1_accuracy"],
        }
        entry = load_validated_enhancer_entry(entry_cfg, model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert len(result.per_row_table) == 3
        assert result.skipped_table.empty

    def test_sequence_column_invalid_dna_skipped(self, tmp_path) -> None:
        """Rows whose sequence_column value is not valid DNA are recorded as skipped."""
        input_length = 8
        path = tmp_path / "validated.csv"
        pd.DataFrame(
            [
                {"Enhancer ID": "e1", "Primary TCP": "A", "Sequence": "ACGTACGT"},
                {"Enhancer ID": "e2", "Primary TCP": "A", "Sequence": "ACGTZZZZ"},  # invalid bases
            ]
        ).to_csv(path, index=False)

        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0]]), target_names=["track_a", "track_b"], input_length=input_length
        )
        entry_cfg = {
            "entry_type": "validated_enhancer_eval",
            "model": "dummy",
            "enhancer_table": str(path),
            "sequence_column": "Sequence",
            "enhancer_id_column": "Enhancer ID",
            "target_column": "Primary TCP",
            "target_to_track": {"A": "track_a"},
            "batch_size": 2,
            "topk": 1,
            "metrics": ["validated_enhancer_top1_accuracy"],
        }
        entry = load_validated_enhancer_entry(entry_cfg, model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert len(result.per_row_table) == 1
        assert result.skipped_table["drop_reason"].tolist() == ["invalid_sequence"]

    def test_skip_behavior_for_null_mapping_and_missing_coordinate(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "Primary TCP": "A", "Coordinates": ""},
                {"Enhancer ID": "e3", "Primary TCP": "SKIP"},
                {"Enhancer ID": "e4", "Primary TCP": "B"},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0], [0.0, 1.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"A": "track_a", "B": "track_b", "SKIP": None}, fasta),
            model=model,
        )
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert len(result.per_row_table) == 2
        assert set(result.skipped_table["drop_reason"].tolist()) == {"missing_coordinate", "unmapped_target"}

    def test_blank_target_label_recorded_as_skip(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "Primary TCP": ""},
                {"Enhancer ID": "e3", "Primary TCP": None},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"A": "track_a"}, fasta),
            model=model,
        )
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert result.per_row_table["enhancer_id"].tolist() == ["e1"]
        assert result.skipped_table["drop_reason"].tolist() == ["missing_target", "missing_target"]

    def test_fetch_failure_recorded(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path, chrom_length=20)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A", "Coordinates": "chr1:0-6"},
                {"Enhancer ID": "e2", "Primary TCP": "B", "Coordinates": "chrUnknown:0-6"},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"A": "track_a", "B": "track_b"}, fasta), model=model
        )
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert len(result.per_row_table) == 1
        assert result.skipped_table["drop_reason"].tolist() == ["fetch_failed"]
        assert result.skipped_table["enhancer_id"].tolist() == ["e2"]

    def test_inverted_coordinate_recorded_as_fetch_failed_from_fasta(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path, chrom_length=20)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A", "Coordinates": "chr1:6-0"},
                {"Enhancer ID": "e2", "Primary TCP": "B", "Coordinates": "chr1:0-6"},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[0.0, 1.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"A": "track_a", "B": "track_b"}, fasta), model=model
        )
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert result.per_row_table["enhancer_id"].tolist() == ["e2"]
        assert result.skipped_table["drop_reason"].tolist() == ["fetch_failed"]
        assert result.skipped_table["enhancer_id"].tolist() == ["e1"]

    @pytest.mark.parametrize("failure", ["read_error", "short_read"])
    def test_fetch_time_failure_recorded_as_fetch_failed_with_valid_neighbours(
        self, tmp_path, monkeypatch, failure: str
    ) -> None:
        """A row that resolves but fails while the FASTA is read is skipped, not fatal."""
        fasta = _write_fasta(tmp_path, chrom_length=20)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A", "Coordinates": "chr1:0-6"},
                {"Enhancer ID": "e2", "Primary TCP": "B", "Coordinates": "chr1:6-12"},
                {"Enhancer ID": "e3", "Primary TCP": "A", "Coordinates": "chr1:12-18"},
            ],
        )
        real_fetch = genomic_data_module.fetch_sequence

        def fetch_failing_for_e2(genome, chrom, start, end):
            seq = real_fetch(genome, chrom, start, end)
            if start != 6:
                return seq
            if failure == "read_error":
                msg = "simulated read failure"
                raise OSError(msg)
            return seq[:-1]

        monkeypatch.setattr(genomic_data_module, "fetch_sequence", fetch_failing_for_e2)
        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0], [1.0, 0.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"A": "track_a", "B": "track_b"}, fasta), model=model
        )
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert result.per_row_table["enhancer_id"].tolist() == ["e1", "e3"]
        assert result.skipped_table["enhancer_id"].tolist() == ["e2"]
        assert result.skipped_table["drop_reason"].tolist() == ["fetch_failed"]

    def test_all_rows_unfetchable_raises(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path, chrom_length=20)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A", "Coordinates": "chrUnknown:0-6"},
                {"Enhancer ID": "e2", "Primary TCP": "B", "Coordinates": "chr1:60-66"},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"A": "track_a", "B": "track_b"}, fasta), model=model
        )
        with pytest.raises(ValueError, match="No enhancer rows could be fetched"):
            run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

    def test_multi_track_target_mapping(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "Pvalb"},
                {"Enhancer ID": "e2", "Primary TCP": "Vip"},
            ],
        )
        scores = torch.tensor(
            [
                [0.1, 0.7, 0.2, 0.6],
                [0.8, 0.1, 0.1, 0.1],
            ]
        )
        model = _PresetScoreModel(scores=scores, target_names=["other", "pvalb_a", "vip", "pvalb_b"], input_length=8)
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"Pvalb": ["pvalb_a", "pvalb_b"], "Vip": "vip"}, fasta),
            model=model,
        )
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        top1 = result.summary_table[result.summary_table["metric"] == "validated_enhancer_top1_accuracy"]["value"].iloc[
            0
        ]
        assert top1 == pytest.approx(0.5)

        per_row = result.per_row_table.set_index("enhancer_id")
        assert per_row.loc["e1", "target_tracks"] == ["pvalb_a", "pvalb_b"]
        assert per_row.loc["e2", "target_tracks"] == ["vip"]
        assert per_row.loc["e1", "best_target_score"] == pytest.approx(0.7)
        assert per_row.loc["e1", "target_rank_normalized"] == pytest.approx(1.0)

    def test_empty_list_treated_as_skip(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A"},
                {"Enhancer ID": "e2", "Primary TCP": "SKIP"},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[1.0, 0.0]]), target_names=["track_a", "track_b"], input_length=6
        )
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"A": "track_a", "SKIP": []}, fasta),
            model=model,
        )
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert len(result.per_row_table) == 1
        assert result.skipped_table["drop_reason"].tolist() == ["unmapped_target"]

    def test_list_mapping_validation_unknown_track(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "A"}])
        model = _PresetScoreModel(scores=torch.ones((1, 2)), target_names=["track_a", "track_b"])

        with pytest.raises(ValueError, match="not in model.target_names.*not_a_track"):
            load_validated_enhancer_entry(
                _build_entry(table_path, {"A": ["track_a", "not_a_track"]}, fasta), model=model
            )

    def test_class_column_auroc_and_plots(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "A", "Class": "On_Target_strong"},
                {"Enhancer ID": "e2", "Primary TCP": "A", "Class": "Off_Target_weak"},
                {"Enhancer ID": "e3", "Primary TCP": "B", "Class": "On_Target_weak"},
                {"Enhancer ID": "e4", "Primary TCP": "B", "Class": "No_Labeling_none"},
                {"Enhancer ID": "e5", "Primary TCP": "B", "Class": ""},
            ],
        )
        scores = torch.tensor(
            [
                [0.9, 0.1],
                [0.2, 0.4],
                [0.3, 0.8],
                [0.5, 0.2],
            ]
        )
        model = _PresetScoreModel(scores=scores, target_names=["track_a", "track_b"], input_length=8)
        entry_cfg = _build_entry(table_path, {"A": "track_a", "B": "track_b"}, fasta)
        entry_cfg["class_column"] = "Class"
        entry = load_validated_enhancer_entry(entry_cfg, model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert "missing_class" in result.skipped_table["drop_reason"].tolist()
        assert "is_positive" in result.per_row_table.columns
        assert "enhancer_class" in result.per_row_table.columns
        per_row = result.per_row_table.set_index("enhancer_id")
        assert per_row.loc["e1", "is_positive"] is True or per_row.loc["e1", "is_positive"] == True  # noqa: E712
        assert per_row.loc["e2", "is_positive"] is False or per_row.loc["e2", "is_positive"] == False  # noqa: E712

        auroc_row = result.summary_table[result.summary_table["metric"] == "validated_enhancer_auroc"]
        assert len(auroc_row) == 1
        assert auroc_row["value"].iloc[0] == pytest.approx(1.0)

        plots_dir = tmp_path / "plots" / "dummy"
        plot_names = {p.name for p in plots_dir.iterdir()}
        assert plot_names == {
            "confusion_target_vs_predicted.png",
            "min_gap_per_celltype.png",
            "roc_overall.png",
            "roc_per_celltype.png",
        }


class TestManifestSharedFieldsMerge:
    def test_shared_fields_merge_into_each_model(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "A"}])
        cfg = OmegaConf.create(
            {
                "eval": {
                    "manifest": {
                        "entry_type": "validated_enhancer_eval",
                        "enhancer_table": table_path,
                        "coord_column": "Coordinates",
                        "enhancer_id_column": "Enhancer ID",
                        "target_column": "Primary TCP",
                        "fasta": {"_default": fasta},
                        "batch_size": 8,
                        "entries": [
                            {"model": "model_a", "target_to_track": {"A": "track_a"}},
                            {"model": "model_b", "target_to_track": {"A": "track_b"}, "batch_size": 4},
                        ],
                    }
                }
            }
        )
        entries = EvaluationManifest.from_config(cfg.eval).validated_enhancer_entries
        assert len(entries) == 2
        assert entries[0].model == "model_a"
        assert entries[0].enhancer_table == Path(table_path)
        assert entries[0].batch_size == 8
        assert entries[0].target_to_track == {"A": ["track_a"]}
        assert entries[0].entry_type == "validated_enhancer_eval"
        assert entries[1].model == "model_b"
        assert entries[1].batch_size == 4
        assert entries[1].target_to_track == {"A": ["track_b"]}

    def test_missing_entries_section_raises(self) -> None:
        cfg = OmegaConf.create(
            {
                "eval": {
                    "manifest": {
                        "entry_type": "validated_enhancer_eval",
                    }
                }
            }
        )
        with pytest.raises(ValueError, match="at least one entry"):
            EvaluationManifest.from_config(cfg.eval)

    def test_model_list_expands_into_one_entry_per_checkpoint(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(tmp_path, [{"Enhancer ID": "e1", "Primary TCP": "A"}])
        cfg = OmegaConf.create(
            {
                "eval": {
                    "manifest": {
                        "entry_type": "validated_enhancer_eval",
                        "enhancer_table": table_path,
                        "coord_column": "Coordinates",
                        "enhancer_id_column": "Enhancer ID",
                        "target_column": "Primary TCP",
                        "fasta": {"_default": fasta},
                        "entries": [
                            {
                                "model": ["model_a", "model_b"],
                                "target_to_track": {"A": "shared_track"},
                            },
                            {"model": "model_c", "target_to_track": {"A": "track_c"}},
                        ],
                    }
                }
            }
        )
        entries = EvaluationManifest.from_config(cfg.eval).validated_enhancer_entries
        assert [e.model for e in entries] == ["model_a", "model_b", "model_c"]
        assert entries[0].target_to_track == {"A": ["shared_track"]}
        assert entries[1].target_to_track == {"A": ["shared_track"]}
        assert entries[2].target_to_track == {"A": ["track_c"]}


class TestPlotRocOverallMultiModel:
    def test_writes_one_curve_per_model_with_both_classes(self, tmp_path) -> None:
        from regrex.evaluation.plots import plot_roc_overall

        per_row = pd.DataFrame(
            {
                "model": ["m1"] * 4 + ["m2"] * 4,
                "best_target_score": [0.9, 0.1, 0.8, 0.2, 0.6, 0.4, 0.7, 0.3],
                "is_positive": [True, False, True, False, True, False, True, False],
            }
        )
        out = tmp_path / "roc_overall.png"
        plot_roc_overall(per_row, out)
        assert out.exists()
        assert out.stat().st_size > 0

    def test_skips_when_no_model_has_both_classes(self, tmp_path) -> None:
        from regrex.evaluation.plots import plot_roc_overall

        per_row = pd.DataFrame(
            {
                "model": ["m1", "m1", "m2", "m2"],
                "best_target_score": [0.5, 0.6, 0.7, 0.8],
                "is_positive": [True, True, False, False],
            }
        )
        out = tmp_path / "roc_overall.png"
        plot_roc_overall(per_row, out)
        assert not out.exists()

    def test_single_model_falls_back_to_overall_curve(self, tmp_path) -> None:
        from regrex.evaluation.plots import plot_roc_overall

        per_row = pd.DataFrame(
            {
                "model": ["m1"] * 4,
                "best_target_score": [0.9, 0.1, 0.8, 0.2],
                "is_positive": [True, False, True, False],
            }
        )
        out = tmp_path / "roc_overall.png"
        plot_roc_overall(per_row, out)
        assert out.exists()
        assert out.stat().st_size > 0


class TestValidatedEnhancerMetrics:
    def test_metric_correctness(self) -> None:
        scores = torch.tensor(
            [
                [0.9, 0.1, 0.0],
                [0.2, 0.8, 0.1],
                [0.4, 0.3, 0.5],
            ]
        )
        target_idx = torch.tensor([0, 2, 1])
        target_mask = torch.nn.functional.one_hot(target_idx, num_classes=3).bool()

        per_row = compute_validated_enhancer_per_row(scores, target_mask, topk=2)
        top1 = validated_enhancer_top1_accuracy(per_row)
        topk = validated_enhancer_topk_accuracy(per_row)
        rank = validated_enhancer_target_rank(per_row)
        spec = validated_enhancer_specificity_ratio(per_row)

        assert top1["validated_enhancer_top1_accuracy"] == pytest.approx(1.0 / 3.0)
        assert topk["validated_enhancer_topk_accuracy"] == pytest.approx(1.0 / 3.0)
        assert rank["validated_enhancer_target_rank_mean"] == pytest.approx(1.0 / 3.0)
        assert rank["validated_enhancer_target_rank_median"] == pytest.approx(0.0)
        expected_ratio_row_1 = 0.9 / ((0.1 + 0.0) / 2.0)
        expected_ratio_row_2 = 0.1 / ((0.2 + 0.8) / 2.0)
        expected_ratio_row_3 = 0.3 / ((0.4 + 0.5) / 2.0)
        expected_mean_ratio = (expected_ratio_row_1 + expected_ratio_row_2 + expected_ratio_row_3) / 3.0
        assert spec["validated_enhancer_specificity_ratio"] == pytest.approx(expected_mean_ratio)

    def test_metric_correctness_multi_track_target(self) -> None:
        scores = torch.tensor(
            [
                [0.6, 0.9, 0.4],
                [0.1, 0.7, 0.2],
            ]
        )
        target_mask = torch.tensor(
            [
                [True, False, True],
                [False, True, False],
            ]
        )

        per_row = compute_validated_enhancer_per_row(scores, target_mask, topk=2)
        top1 = validated_enhancer_top1_accuracy(per_row)
        topk = validated_enhancer_topk_accuracy(per_row)
        rank = validated_enhancer_target_rank(per_row)
        spec = validated_enhancer_specificity_ratio(per_row)

        assert top1["validated_enhancer_top1_accuracy"] == pytest.approx(0.5)
        assert topk["validated_enhancer_topk_accuracy"] == pytest.approx(1.0)
        assert rank["validated_enhancer_target_rank_mean"] == pytest.approx(0.75)
        expected_row0 = 0.6 / 0.9
        expected_row1 = 0.7 / ((0.1 + 0.2) / 2.0)
        assert spec["validated_enhancer_specificity_ratio"] == pytest.approx((expected_row0 + expected_row1) / 2.0)

    def test_top1_top2_gap_metric(self) -> None:
        scores = torch.tensor(
            [
                [0.9, 0.1, 0.0],
                [0.4, 0.5, 0.3],
                [0.2, 0.2, 0.7],
            ]
        )
        target_mask = torch.eye(3, dtype=torch.bool)

        per_row = compute_validated_enhancer_per_row(scores, target_mask)
        gap = validated_enhancer_top1_top2_gap(per_row)
        assert gap["validated_enhancer_top1_top2_gap_mean"] == pytest.approx((0.8 + 0.1 + 0.5) / 3.0)
        assert gap["validated_enhancer_top1_top2_gap_min"] == pytest.approx(0.1)


def _shared_entry(mapping: dict[str, list[str]]) -> ValidatedEnhancerEntry:
    return ValidatedEnhancerEntry(
        entry_type="validated_enhancer_eval",
        model="m",
        name="m",
        enhancer_id_column="Enhancer ID",
        target_column="Primary TCP",
        target_to_track=mapping,
        metrics=["validated_enhancer_top1_accuracy", "validated_enhancer_target_rank"],
        batch_size=2,
        topk=2,
        restrict_to_shared_targets=True,
    )


class TestSharedTargetRestriction:
    MAPPING = {"L0": ["track0"], "L1": ["track1"], "L2": ["track2"]}
    TRACKS = ["track0", "track1", "track2"]

    def test_supported_labels_from_track_names(self) -> None:
        entry = _shared_entry(self.MAPPING)
        assert supported_labels(entry, self.TRACKS) == {"L0", "L1", "L2"}
        # A model lacking track2 cannot predict L2.
        assert supported_labels(entry, ["track0", "track1"]) == {"L0", "L1"}

    def _scored(self) -> _ScoredEntry:
        table = pd.DataFrame(
            {
                "Enhancer ID": ["e1", "e2", "e3"],
                "Primary TCP": ["L0", "L1", "L2"],
            }
        )
        # e1's true label is L0, but the non-shared track2 has the highest score.
        scores = torch.tensor([[0.5, 0.1, 0.9], [0.1, 0.8, 0.2], [0.1, 0.2, 0.9]])
        return _ScoredEntry(
            entry=_shared_entry(self.MAPPING),
            table=table,
            scores=scores,
            track_names=self.TRACKS,
            skipped_rows=[],
            n_input_rows=len(table),
        )

    def test_unrestricted_ranks_over_all_tracks(self, tmp_path: Path) -> None:
        result = finalize_validated_enhancer_entry(self._scored(), output_dir=tmp_path, shared_labels=None)
        top1 = result.summary_table.set_index("metric").loc["validated_enhancer_top1_accuracy", "value"]
        # e1 loses to track2, e2 hits, e3 hits -> 2/3.
        assert top1 == pytest.approx(2 / 3)
        assert len(result.per_row_table) == 3

    def test_restriction_drops_rows_and_restricts_candidates(self, tmp_path: Path) -> None:
        result = finalize_validated_enhancer_entry(self._scored(), output_dir=tmp_path, shared_labels={"L0", "L1"})
        # L2 row dropped as non-shared; only L0/L1 remain.
        assert set(result.per_row_table["target_label"]) == {"L0", "L1"}
        dropped = result.skipped_table
        assert list(dropped["drop_reason"]) == ["not_shared_target"]
        assert list(dropped["target_label"]) == ["L2"]
        # track2 is no longer a candidate, so e1 now ranks track0 top -> both hit.
        top1 = result.summary_table.set_index("metric").loc["validated_enhancer_top1_accuracy", "value"]
        assert top1 == pytest.approx(1.0)
        assert "track2" not in set(result.per_row_table["predicted_top1_track"])

    def test_shared_enhancer_restriction_aligns_metric_rows(self, tmp_path: Path) -> None:
        result = finalize_validated_enhancer_entry(
            self._scored(),
            output_dir=tmp_path,
            shared_enhancer_ids={"e1", "e3"},
        )

        assert result.per_row_table["enhancer_id"].tolist() == ["e1", "e3"]
        skipped = result.skipped_table.set_index("enhancer_id")
        assert skipped.loc["e2", "drop_reason"] == "not_shared_enhancer"

    def test_run_eval_honors_restrict_to_shared_targets(self, tmp_path: Path) -> None:
        # restrict_to_shared_targets with a model missing track2: L2 is unsupported,
        # so its row is dropped and track2 is excluded from the ranking candidates.
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [
                {"Enhancer ID": "e1", "Primary TCP": "L0"},
                {"Enhancer ID": "e2", "Primary TCP": "L1"},
                {"Enhancer ID": "e3", "Primary TCP": "L2"},
            ],
        )
        model = _PresetScoreModel(
            scores=torch.tensor([[0.5, 0.1], [0.1, 0.8], [0.2, 0.3]]),
            target_names=["track0", "track1"],
            input_length=6,
        )
        cfg = _build_entry(table_path, {"L0": "track0", "L1": "track1", "L2": "track2"}, fasta)
        cfg["restrict_to_shared_targets"] = True
        cfg["metrics"] = ["validated_enhancer_top1_accuracy"]
        entry = load_validated_enhancer_entry(cfg, model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert set(result.per_row_table["target_label"]) == {"L0", "L1"}
        assert result.skipped_table["drop_reason"].tolist() == ["not_shared_target"]
        assert result.skipped_table["target_label"].tolist() == ["L2"]

    def test_predicted_label_resolves_to_most_specific_not_umbrella(self, tmp_path: Path) -> None:
        # A predicted fine track that also belongs to an umbrella label must be
        # reported under its fine label, not the umbrella (regression for the
        # confusion matrix collapsing fine predictions into coarse terms).
        entry = ValidatedEnhancerEntry(
            entry_type="validated_enhancer_eval",
            model="m",
            name="m",
            enhancer_id_column="Enhancer ID",
            target_column="Primary TCP",
            target_to_track={
                "Lamp5": ["Lamp5"],
                "Pvalb": ["Pvalb"],
                "GABAergic": ["Lamp5", "Pvalb"],  # umbrella overlapping the fine labels
            },
            metrics=["validated_enhancer_top1_accuracy"],
        )
        table = pd.DataFrame({"Enhancer ID": ["e1"], "Primary TCP": ["Lamp5"]})
        scores = torch.tensor([[0.9, 0.1, 0.0]])  # argmax -> Lamp5 track
        scored = _ScoredEntry(
            entry=entry,
            table=table,
            scores=scores,
            track_names=["Lamp5", "Pvalb", "Other"],
            skipped_rows=[],
            n_input_rows=len(table),
        )
        result = finalize_validated_enhancer_entry(scored, output_dir=tmp_path, shared_labels=None)
        assert result.per_row_table["predicted_top1_track"].iloc[0] == "Lamp5"
        assert result.per_row_table["predicted_top1_target_label"].iloc[0] == "Lamp5"

    def test_restriction_relaxes_unknown_track_validation(self, tmp_path) -> None:
        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [{"Enhancer ID": "e1", "Primary TCP": "A"}, {"Enhancer ID": "e2", "Primary TCP": "B"}],
        )
        model = _PresetScoreModel(scores=torch.ones((2, 2)), target_names=["track_a", "track_b"])
        cfg = _build_entry(table_path, {"A": "track_a", "B": "track_missing"}, fasta)

        with pytest.raises(ValueError, match="not in model.target_names"):
            load_validated_enhancer_entry(cfg, model=model)

        cfg["restrict_to_shared_targets"] = True
        entry = load_validated_enhancer_entry(cfg, model=model)
        assert entry.restrict_to_shared_targets is True


class TestZeroTrackResolution:
    def test_finalize_errors_when_no_label_resolves_to_a_track(self, tmp_path) -> None:
        """A mapping whose tracks are all absent should error clearly, not fail cryptically."""
        entry = _shared_entry({"L0": ["absent_track"]})
        table = pd.DataFrame({"Enhancer ID": ["e1"], "Primary TCP": ["L0"]})
        scored = _ScoredEntry(
            entry=entry,
            table=table,
            scores=torch.tensor([[0.5, 0.5]]),
            track_names=["track0", "track1"],
            skipped_rows=[],
            n_input_rows=len(table),
        )
        with pytest.raises(ValueError, match="resolves to a model track"):
            finalize_validated_enhancer_entry(scored, output_dir=tmp_path, shared_labels=None)


class TestScoreSourceOutputValidation:
    TABLE = pd.DataFrame({"Enhancer ID": ["e1", "e2"]})
    TRACKS = ["track_a", "track_b"]

    def test_accepts_finite_matching_score_matrix(self) -> None:
        _validate_scored_output(torch.ones((2, 2)), self.TABLE, self.TRACKS)

    @pytest.mark.parametrize("shape", [(2,), (1, 2), (2, 1), (2, 2, 1)])
    def test_rejects_shape_contract_violations(self, shape: tuple[int, ...]) -> None:
        with pytest.raises(ValueError, match=r"shape \(N, C\)"):
            _validate_scored_output(torch.ones(shape), self.TABLE, self.TRACKS)

    @pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
    def test_rejects_non_finite_scores(self, value: float) -> None:
        scores = torch.ones((2, 2))
        scores[0, 0] = value
        with pytest.raises(ValueError, match="non-finite"):
            _validate_scored_output(scores, self.TABLE, self.TRACKS)


class TestSingleTableLoad:
    def test_run_loads_enhancer_table_once(self, tmp_path, monkeypatch) -> None:
        """validate + score share one loaded table rather than reading the file twice."""
        import regrex.evaluation.validated_enhancers as ve

        fasta = _write_fasta(tmp_path)
        table_path = _write_table(
            tmp_path,
            [{"Enhancer ID": "e1", "Primary TCP": "L0"}, {"Enhancer ID": "e2", "Primary TCP": "L1"}],
        )
        model = _PresetScoreModel(scores=torch.tensor([[0.9, 0.1], [0.2, 0.8]]), target_names=["track0", "track1"])
        entry = load_validated_enhancer_entry(
            _build_entry(table_path, {"L0": "track0", "L1": "track1"}, fasta), model=model
        )

        real_load = ve.load_table
        calls = {"n": 0}

        def counting_load(path):
            calls["n"] += 1
            return real_load(path)

        monkeypatch.setattr(ve, "load_table", counting_load)
        run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)
        assert calls["n"] == 1


def _write_bigwig(path: Path, entries: list[tuple[int, int, float]], chrom_length: int = 1000) -> str:
    """Write a single-chromosome bigWig from ``(start, end, value)`` intervals on chr1."""
    import pyBigWig

    bw = pyBigWig.open(str(path), "w")
    bw.addHeader([("chr1", chrom_length)])
    bw.addEntries(
        ["chr1"] * len(entries),
        [e[0] for e in entries],
        ends=[e[1] for e in entries],
        values=[e[2] for e in entries],
    )
    bw.close()
    return str(path)


class TestBigWigSignalScoring:
    """End-to-end validated-enhancer scoring against a bigWig-signal oracle."""

    def _model(self, tmp_path: Path):
        from regrex.data.preparation.bigwig_signal import BigWigSignalReader
        from regrex.evaluation.score_source import BigWigScoreSource

        # track_a peaks on [10,20); track_b peaks on [100,110); flat 1.0 elsewhere.
        a = _write_bigwig(tmp_path / "track_a.bw", [(0, 10, 1.0), (10, 20, 5.0), (20, 1000, 1.0)])
        b = _write_bigwig(tmp_path / "track_b.bw", [(0, 100, 1.0), (100, 110, 5.0), (110, 1000, 1.0)])
        return BigWigScoreSource(BigWigSignalReader({"track_a": str(a), "track_b": str(b)}))

    def _table(self, tmp_path: Path) -> str:
        path = tmp_path / "enhancers.csv"
        pd.DataFrame(
            [
                {"Enhancer ID": "e1", "Primary TCP": "CellA", "Coordinates": "chr1:10-20"},
                {"Enhancer ID": "e2", "Primary TCP": "CellB", "Coordinates": "chr1:100-110"},
            ]
        ).to_csv(path, index=False)
        return str(path)

    def _cfg(self, table_path: str, **overrides: object) -> dict:
        cfg = {
            "entry_type": "validated_enhancer_eval",
            "model": "dummy",
            "enhancer_table": table_path,
            "coord_column": "Coordinates",
            "enhancer_id_column": "Enhancer ID",
            "target_column": "Primary TCP",
            "target_to_track": {"CellA": "track_a", "CellB": "track_b"},
            "batch_size": 2,
            "topk": 1,
            "metrics": ["validated_enhancer_top1_accuracy"],
        }
        cfg.update(overrides)
        return cfg

    def test_scores_each_enhancer_at_its_peak_track(self, tmp_path: Path) -> None:
        model = self._model(tmp_path)
        entry = load_validated_enhancer_entry(self._cfg(self._table(tmp_path)), model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        # Each enhancer's target track carries the highest signal -> perfect top-1.
        top1 = result.summary_table.set_index("metric").loc["validated_enhancer_top1_accuracy", "value"]
        assert top1 == pytest.approx(1.0)
        assert set(result.per_row_table["predicted_top1_track"]) == {"track_a", "track_b"}
        assert result.skipped_table.empty

    def test_no_fasta_or_sequence_required(self, tmp_path: Path) -> None:
        # Validation must not demand fasta/sequence_column for a bigWig oracle.
        model = self._model(tmp_path)
        entry = load_validated_enhancer_entry(self._cfg(self._table(tmp_path)), model=model)
        assert not entry.fasta
        assert entry.sequence_column is None

    def test_max_summary_selected(self, tmp_path: Path) -> None:
        model = self._model(tmp_path)
        entry = load_validated_enhancer_entry(self._cfg(self._table(tmp_path), signal_summary="max"), model=model)
        assert entry.signal_summary == "max"
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)
        assert len(result.per_row_table) == 2

    def test_offcontig_rows_recorded_as_fetch_failed(self, tmp_path: Path) -> None:
        model = self._model(tmp_path)
        path = tmp_path / "enhancers.csv"
        pd.DataFrame(
            [
                {"Enhancer ID": "e1", "Primary TCP": "CellA", "Coordinates": "chr1:10-20"},
                {"Enhancer ID": "e2", "Primary TCP": "CellB", "Coordinates": "chrZ:100-110"},
            ]
        ).to_csv(path, index=False)
        entry = load_validated_enhancer_entry(self._cfg(str(path)), model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert result.per_row_table["enhancer_id"].tolist() == ["e1"]
        assert result.skipped_table["drop_reason"].tolist() == ["fetch_failed"]
        assert result.skipped_table["enhancer_id"].tolist() == ["e2"]

    def test_coord_column_required_even_with_sequence_column(self, tmp_path: Path) -> None:
        # A bigWig oracle is always scored by coordinate lookup, so coord_column
        # must be validated even when sequence_column is set.
        model = self._model(tmp_path)
        path = tmp_path / "enhancers.csv"
        pd.DataFrame([{"Enhancer ID": "e1", "Primary TCP": "CellA", "Sequence": "ACGT"}]).to_csv(path, index=False)
        cfg = self._cfg(str(path), sequence_column="Sequence")
        with pytest.raises(ValueError, match="Coordinates"):
            load_validated_enhancer_entry(cfg, model=model)

    def test_inverted_coordinate_recorded_as_invalid_coordinate(self, tmp_path: Path) -> None:
        # A coordinate with end <= start is malformed, not a fetch failure.
        model = self._model(tmp_path)
        path = tmp_path / "enhancers.csv"
        pd.DataFrame(
            [
                {"Enhancer ID": "e1", "Primary TCP": "CellA", "Coordinates": "chr1:10-20"},
                {"Enhancer ID": "e2", "Primary TCP": "CellB", "Coordinates": "chr1:20-10"},
            ]
        ).to_csv(path, index=False)
        entry = load_validated_enhancer_entry(self._cfg(str(path)), model=model)
        result = run_validated_enhancer_eval(entry=entry, model=model, output_dir=tmp_path)

        assert result.per_row_table["enhancer_id"].tolist() == ["e1"]
        assert result.skipped_table["drop_reason"].tolist() == ["invalid_coordinate"]
        assert result.skipped_table["enhancer_id"].tolist() == ["e2"]


def test_as_score_source_rejects_non_score_source() -> None:
    from regrex.evaluation.score_source import as_score_source

    with pytest.raises(TypeError, match="ScoreSource or BaseModel"):
        as_score_source(object())


class TestValidateCohortEnhancerIds:
    """A matched cohort's input table must identify every row once, before any filtering."""

    @staticmethod
    def _check(table: pd.DataFrame) -> None:
        validate_cohort_enhancer_ids(table, cohort="pair", entry=_shared_entry({"L0": ["t0"]}))

    def test_unique_ids_pass(self) -> None:
        self._check(pd.DataFrame({"Enhancer ID": ["e1", "e2"], "Primary TCP": "L0"}))

    def test_missing_id_is_rejected(self) -> None:
        with pytest.raises(
            ValueError, match=r"Cohort 'pair': enhancer table .* has 1 row\(s\) with a missing 'Enhancer ID'"
        ):
            self._check(pd.DataFrame({"Enhancer ID": ["e1", None], "Primary TCP": "L0"}))

    def test_repeated_id_is_rejected_whatever_the_rows_hold(self) -> None:
        # Different labels on the two e1 rows do not disambiguate them: the ID is the match key.
        table = pd.DataFrame({"Enhancer ID": ["e1", "e1", "e2"], "Primary TCP": ["L0", "L1", "L0"]})
        with pytest.raises(ValueError, match=r"repeats 1 'Enhancer ID' value\(s\) \(\['e1'\]\)"):
            self._check(table)

    def test_missing_id_column_is_rejected(self) -> None:
        with pytest.raises(ValueError, match=r"has no 'Enhancer ID' column"):
            self._check(pd.DataFrame({"Primary TCP": ["L0"]}))
