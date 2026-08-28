"""Tests for JSON-safe provenance records."""

import json
from datetime import UTC, datetime
from pathlib import Path

from regrex.experiments.provenance import build_provenance, write_provenance


class TestBuildProvenance:
    def test_result_is_json_serializable(self):
        provenance = build_provenance(
            {"model": {"name": "dilated_cnn"}},
            "abc123",
            started_at=datetime(2024, 1, 1, tzinfo=UTC),
            seed=7,
            device="cpu",
        )
        json.dumps(provenance.to_json_dict())

    def test_captures_experiment_id_and_seed(self):
        provenance = build_provenance(
            {"a": 1},
            "abc123",
            started_at=datetime(2024, 1, 1, tzinfo=UTC),
            seed=7,
        )
        assert provenance.experiment_id == "abc123"
        assert provenance.seed == 7
        assert provenance.completed_at is None

    def test_serializes_single_and_grouped_artifact_paths(self):
        provenance = build_provenance(
            {"a": 1},
            "abc123",
            started_at=datetime(2024, 1, 1, tzinfo=UTC),
            artifacts={
                "summary": Path("summary.tsv"),
                "designed": [Path("first.fa"), Path("second.fa")],
            },
        )

        assert provenance.artifacts == {
            "summary": "summary.tsv",
            "designed": ["first.fa", "second.fa"],
        }


class TestWriteProvenance:
    def test_writes_json_file(self, tmp_path: Path):
        provenance = build_provenance(
            {"a": 1},
            "abc123",
            started_at=datetime(2024, 1, 1, tzinfo=UTC),
        )
        output_dir = tmp_path / "run"
        path = write_provenance(output_dir, provenance)
        assert path == output_dir / "provenance.json"
        loaded = json.loads(path.read_text())
        assert loaded["experiment_id"] == "abc123"
