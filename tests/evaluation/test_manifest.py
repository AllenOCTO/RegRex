"""Tests for evaluation manifest parsing."""

import pytest

from regrex.evaluation.manifest import (
    DEFAULT_METRICS,
    EvalEntry,
    EvaluationManifest,
    ValidatedEnhancerEntry,
)


class TestEvalEntry:
    def test_defaults(self) -> None:
        entry = EvalEntry(name="test", model="/tmp/x.ckpt", dataset="single_species_toy")
        assert entry.splits == ["test"]
        assert entry.metrics == list(DEFAULT_METRICS)
        assert entry.eval_species is None
        assert entry.model_species is None

    def test_custom_fields(self) -> None:
        entry = EvalEntry(
            name="custom",
            model="/tmp/y.ckpt",
            dataset="multi_species_toy",
            splits=["val", "test"],
            metrics=["mae", "mse"],
            eval_species=["Homo_sapiens"],
            model_species="Homo_sapiens",
        )
        assert entry.splits == ["val", "test"]
        assert entry.metrics == ["mae", "mse"]
        assert entry.eval_species == ["Homo_sapiens"]


class TestStage1Manifest:
    """Stage 1 parsing via the unified :class:`EvaluationManifest`."""

    def test_from_config_valid(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    {
                        "name": "model_a",
                        "model": "/tmp/a.ckpt",
                        "dataset": "single_species_toy",
                    },
                    {
                        "name": "model_b",
                        "model": "/tmp/b.ckpt",
                        "dataset": "single_species_toy",
                        "splits": ["val"],
                        "metrics": ["mae"],
                    },
                ]
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        assert len(manifest.entries) == 2
        assert manifest.entries[0].name == "model_a"
        assert manifest.entries[0].splits == ["test"]
        assert manifest.entries[1].splits == ["val"]
        assert manifest.entries[1].metrics == ["mae"]

    def test_name_defaults_to_model(self) -> None:
        cfg = {"manifest": {"entries": [{"model": "/tmp/a.ckpt", "dataset": "single_species_toy"}]}}
        manifest = EvaluationManifest.from_config(cfg)
        assert manifest.entries[0].name == "/tmp/a.ckpt"

    def test_shared_fields_merge_into_each_entry(self) -> None:
        cfg = {
            "manifest": {
                "dataset": "single_species_toy",
                "metrics": ["mae"],
                "entries": [
                    {"name": "model_a", "model": "/tmp/a.ckpt"},
                    {"name": "model_b", "model": "/tmp/b.ckpt", "metrics": ["mse"]},
                ],
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        assert [e.dataset for e in manifest.entries] == ["single_species_toy", "single_species_toy"]
        assert manifest.entries[0].metrics == ["mae"]
        assert manifest.entries[1].metrics == ["mse"]

    def test_from_config_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one entry"):
            EvaluationManifest.from_config({"manifest": {"entries": []}})

    def test_from_config_missing_required_fields(self) -> None:
        cfg = {"manifest": {"entries": [{"name": "incomplete"}]}}
        with pytest.raises(ValueError, match="missing required fields"):
            EvaluationManifest.from_config(cfg)

    def test_from_config_non_dict_entry_raises(self) -> None:
        cfg = {"manifest": {"entries": ["not_a_dict"]}}
        with pytest.raises(ValueError, match="must be a dict"):
            EvaluationManifest.from_config(cfg)


def _validated_entry_cfg(**overrides: object) -> dict:
    base = {
        "entry_type": "validated_enhancer_eval",
        "model": "/tmp/b.ckpt",
        "enhancer_table": "/tmp/e.csv",
        "enhancer_id_column": "Enhancer ID",
        "target_column": "Primary TCP",
        "sequence_column": "Sequence",
        "target_to_track": {"L5_ET": "L5ET"},
    }
    base.update(overrides)
    return base


class TestEvaluationManifest:
    def test_absent_entry_type_defaults_to_stage1(self) -> None:
        cfg = {"manifest": {"entries": [{"model": "/tmp/a.ckpt", "dataset": "single_species_toy"}]}}
        manifest = EvaluationManifest.from_config(cfg)
        assert len(manifest.entries) == 1
        assert isinstance(manifest.entries[0], EvalEntry)
        assert manifest.stage1_entries and not manifest.validated_enhancer_entries

    def test_mixed_entries_dispatch_by_entry_type(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    {"entry_type": "stage1", "model": "/tmp/a.ckpt", "dataset": "single_species_toy"},
                    _validated_entry_cfg(),
                ]
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        assert [type(e) for e in manifest.entries] == [EvalEntry, ValidatedEnhancerEntry]
        assert len(manifest.stage1_entries) == 1
        assert len(manifest.validated_enhancer_entries) == 1

    def test_shared_entry_type_applies_to_every_entry(self) -> None:
        cfg = {
            "manifest": {
                "entry_type": "validated_enhancer_eval",
                "enhancer_table": "/tmp/e.csv",
                "enhancer_id_column": "Enhancer ID",
                "target_column": "Primary TCP",
                "sequence_column": "Sequence",
                "entries": [
                    {"model": "/tmp/a.ckpt", "target_to_track": {"L5_ET": "x"}},
                    {"model": "/tmp/b.ckpt", "target_to_track": {"L5_ET": "y"}},
                ],
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        assert all(isinstance(e, ValidatedEnhancerEntry) for e in manifest.entries)
        assert len(manifest.validated_enhancer_entries) == 2

    def test_unknown_entry_type_raises(self) -> None:
        cfg = {"manifest": {"entries": [{"entry_type": "bogus", "model": "m"}]}}
        with pytest.raises(ValueError, match="unknown entry_type"):
            EvaluationManifest.from_config(cfg)

    def test_empty_raises(self) -> None:
        with pytest.raises(ValueError, match="at least one entry"):
            EvaluationManifest.from_config({"manifest": {"entries": []}})

    def test_shared_model_string_applies_to_each_entry(self) -> None:
        cfg = {
            "manifest": {
                "model": "m1",
                "entries": [
                    {"entry_type": "stage1", "dataset": "toy"},
                    {"entry_type": "stage1", "dataset": "toy2"},
                ],
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        assert [e.model for e in manifest.entries] == ["m1", "m1"]
        assert [e.dataset for e in manifest.entries] == ["toy", "toy2"]

    def test_shared_model_list_fans_out_across_all_entries(self) -> None:
        cfg = {
            "manifest": {
                "model": ["m1", "m2"],
                "enhancer_table": "/tmp/e.csv",
                "enhancer_id_column": "Enhancer ID",
                "target_column": "Primary TCP",
                "sequence_column": "Sequence",
                "entries": [
                    {"entry_type": "stage1", "dataset": "single_species_toy"},
                    {"entry_type": "validated_enhancer_eval", "target_to_track": {"L5_ET": "x"}},
                ],
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        # 2 eval methods x 2 models = 4 evaluations.
        assert len(manifest.entries) == 4
        assert {e.model for e in manifest.stage1_entries} == {"m1", "m2"}
        assert {e.model for e in manifest.validated_enhancer_entries} == {"m1", "m2"}

    def test_entry_model_overrides_shared_model(self) -> None:
        cfg = {
            "manifest": {
                "model": ["m1", "m2"],
                "entries": [{"entry_type": "stage1", "dataset": "toy", "model": "override"}],
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        assert len(manifest.entries) == 1
        assert manifest.entries[0].model == "override"


def _validated_groups_cfg(**overrides: object) -> dict:
    base = {
        "entry_type": "validated_enhancer_eval",
        "enhancer_table": "/tmp/e.csv",
        "enhancer_id_column": "Enhancer ID",
        "target_column": "Primary TCP",
        "sequence_column": "Sequence",
    }
    base.update(overrides)
    return base


class TestModelGroups:
    def test_groups_expand_per_model_with_group_mapping(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    _validated_groups_cfg(
                        model_groups=[
                            {"models": ["enf_a", "enf_b"], "target_to_track": {"L5_ET": "ENF_X"}},
                            {"models": ["cnn_1"], "target_to_track": {"L5_ET": "L5_ET"}},
                        ]
                    )
                ]
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        entries = manifest.validated_enhancer_entries
        assert len(entries) == 3
        by_model = {e.model: e.target_to_track for e in entries}
        # String track values normalize to single-element lists at parse time.
        assert by_model["enf_a"] == {"L5_ET": ["ENF_X"]}
        assert by_model["enf_b"] == {"L5_ET": ["ENF_X"]}
        assert by_model["cnn_1"] == {"L5_ET": ["L5_ET"]}

    def test_shared_model_feeds_stage1_while_validated_uses_groups(self) -> None:
        cfg = {
            "manifest": {
                "model": ["m1", "m2"],
                "entries": [
                    {"entry_type": "stage1", "dataset": "toy"},
                    _validated_groups_cfg(model_groups=[{"models": ["enf"], "target_to_track": {"L5_ET": "X"}}]),
                ],
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        assert {e.model for e in manifest.stage1_entries} == {"m1", "m2"}
        assert [e.model for e in manifest.validated_enhancer_entries] == ["enf"]

    def test_groups_on_stage1_entry_raises(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    {
                        "entry_type": "stage1",
                        "dataset": "toy",
                        "model_groups": [{"models": ["m"], "target_to_track": {"a": "b"}}],
                    }
                ]
            }
        }
        with pytest.raises(ValueError, match="only valid for"):
            EvaluationManifest.from_config(cfg)

    def test_model_and_model_groups_together_raises(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    _validated_groups_cfg(model="m", model_groups=[{"models": ["m"], "target_to_track": {"a": "b"}}])
                ]
            }
        }
        with pytest.raises(ValueError, match="not both"):
            EvaluationManifest.from_config(cfg)

    def test_group_missing_target_to_track_raises(self) -> None:
        cfg = {"manifest": {"entries": [_validated_groups_cfg(model_groups=[{"models": ["m"]}])]}}
        with pytest.raises(ValueError, match="target_to_track"):
            EvaluationManifest.from_config(cfg)

    def test_group_missing_models_raises(self) -> None:
        cfg = {"manifest": {"entries": [_validated_groups_cfg(model_groups=[{"target_to_track": {"a": "b"}}])]}}
        with pytest.raises(ValueError, match="'models'"):
            EvaluationManifest.from_config(cfg)

    def test_restrict_to_shared_targets_parsed(self) -> None:
        cfg = {
            "manifest": {
                "restrict_to_shared_targets": True,
                "entries": [_validated_entry_cfg(), _validated_entry_cfg(model="/tmp/c.ckpt")],
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        assert all(e.restrict_to_shared_targets for e in manifest.validated_enhancer_entries)

    def test_restrict_to_shared_targets_defaults_false(self) -> None:
        manifest = EvaluationManifest.from_config({"manifest": {"entries": [_validated_entry_cfg()]}})
        assert manifest.validated_enhancer_entries[0].restrict_to_shared_targets is False

    def test_auroc_score_defaults_best_target(self) -> None:
        manifest = EvaluationManifest.from_config({"manifest": {"entries": [_validated_entry_cfg()]}})
        assert manifest.validated_enhancer_entries[0].auroc_score == "best_target_score"

    def test_auroc_score_parsed(self) -> None:
        cfg = {"manifest": {"entries": [_validated_entry_cfg(auroc_score="specificity_ratio")]}}
        manifest = EvaluationManifest.from_config(cfg)
        assert manifest.validated_enhancer_entries[0].auroc_score == "specificity_ratio"

    def test_auroc_score_invalid_raises(self) -> None:
        cfg = {"manifest": {"entries": [_validated_entry_cfg(auroc_score="bogus")]}}
        with pytest.raises(ValueError, match="auroc_score"):
            EvaluationManifest.from_config(cfg)
