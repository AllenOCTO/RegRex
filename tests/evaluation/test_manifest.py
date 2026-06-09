"""Tests for evaluation manifest parsing."""

import pytest

from enhancerdesigner.evaluation.manifest import DEFAULT_METRICS, EvalEntry, EvalManifest


class TestEvalEntry:
    def test_defaults(self) -> None:
        entry = EvalEntry(name="test", checkpoint="/tmp/x.ckpt", dataset="single_species_toy")
        assert entry.splits == ["test"]
        assert entry.metrics == list(DEFAULT_METRICS)
        assert entry.eval_species is None
        assert entry.model_species is None

    def test_custom_fields(self) -> None:
        entry = EvalEntry(
            name="custom",
            checkpoint="/tmp/y.ckpt",
            dataset="multi_species_toy",
            splits=["val", "test"],
            metrics=["mae", "mse"],
            eval_species=["Homo_sapiens"],
            model_species="Homo_sapiens",
        )
        assert entry.splits == ["val", "test"]
        assert entry.metrics == ["mae", "mse"]
        assert entry.eval_species == ["Homo_sapiens"]


class TestEvalManifest:
    def test_from_config_valid(self) -> None:
        cfg = {
            "entries": [
                {
                    "name": "model_a",
                    "checkpoint": "/tmp/a.ckpt",
                    "dataset": "single_species_toy",
                },
                {
                    "name": "model_b",
                    "checkpoint": "/tmp/b.ckpt",
                    "dataset": "single_species_toy",
                    "splits": ["val"],
                    "metrics": ["mae"],
                },
            ]
        }
        manifest = EvalManifest.from_config(cfg)
        assert len(manifest.entries) == 2
        assert manifest.entries[0].name == "model_a"
        assert manifest.entries[0].splits == ["test"]
        assert manifest.entries[1].splits == ["val"]
        assert manifest.entries[1].metrics == ["mae"]

    def test_from_config_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one entry"):
            EvalManifest.from_config({"entries": []})

    def test_from_config_missing_required_fields(self) -> None:
        cfg = {"entries": [{"name": "incomplete"}]}
        with pytest.raises(ValueError, match="missing required fields"):
            EvalManifest.from_config(cfg)

    def test_from_config_non_dict_entry_raises(self) -> None:
        cfg = {"entries": ["not_a_dict"]}
        with pytest.raises(ValueError, match="must be a dict"):
            EvalManifest.from_config(cfg)
