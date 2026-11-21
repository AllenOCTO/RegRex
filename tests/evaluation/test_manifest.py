"""Tests for evaluation manifest parsing."""

import pytest

from regrex.evaluation.manifest import (
    DEFAULT_METRICS,
    EvalEntry,
    EvaluationManifest,
    ValidatedEnhancerEntry,
    validate_validated_enhancer_cohorts,
)


class TestEvalEntry:
    def test_defaults(self) -> None:
        entry = EvalEntry(name="test", model="/tmp/x.ckpt", dataset="demo/single_species")
        assert entry.splits == ["test"]
        assert entry.metrics == list(DEFAULT_METRICS)
        assert entry.eval_species is None
        assert entry.model_species is None
        assert entry.eval_tracks is None

    def test_custom_fields(self) -> None:
        entry = EvalEntry(
            name="custom",
            model="/tmp/y.ckpt",
            dataset="demo/multi_species",
            splits=["val", "test"],
            metrics=["mae", "mse"],
            eval_species=["Homo_sapiens"],
            model_species="Homo_sapiens",
        )
        assert entry.splits == ["val", "test"]
        assert entry.metrics == ["mae", "mse"]
        assert entry.eval_species == ["Homo_sapiens"]

    def test_direct_entry_rejects_duplicate_eval_tracks(self) -> None:
        with pytest.raises(ValueError, match="eval_tracks"):
            EvalEntry(name="test", model="model.ckpt", dataset="toy", eval_tracks=["a", "a"])


class TestStage1Manifest:
    """Stage 1 parsing via the unified :class:`EvaluationManifest`."""

    def test_from_config_valid(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    {
                        "name": "model_a",
                        "model": "/tmp/a.ckpt",
                        "dataset": "demo/single_species",
                    },
                    {
                        "name": "model_b",
                        "model": "/tmp/b.ckpt",
                        "dataset": "demo/single_species",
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
        cfg = {"manifest": {"entries": [{"model": "/tmp/a.ckpt", "dataset": "demo/single_species"}]}}
        manifest = EvaluationManifest.from_config(cfg)
        assert manifest.entries[0].name == "/tmp/a.ckpt"

    def test_shared_fields_merge_into_each_entry(self) -> None:
        cfg = {
            "manifest": {
                "dataset": "demo/single_species",
                "metrics": ["mae"],
                "entries": [
                    {"name": "model_a", "model": "/tmp/a.ckpt"},
                    {"name": "model_b", "model": "/tmp/b.ckpt", "metrics": ["mse"]},
                ],
            }
        }
        manifest = EvaluationManifest.from_config(cfg)
        assert [e.dataset for e in manifest.entries] == ["demo/single_species", "demo/single_species"]
        assert manifest.entries[0].metrics == ["mae"]
        assert manifest.entries[1].metrics == ["mse"]

    def test_eval_tracks_inherit_and_can_be_overridden(self) -> None:
        cfg = {
            "manifest": {
                "model": "/tmp/a.ckpt",
                "dataset": "demo/single_species",
                "eval_tracks": ["b", "a"],
                "entries": [{}, {"eval_tracks": None}, {"eval_tracks": ["c"]}],
            }
        }
        entries = EvaluationManifest.from_config(cfg).stage1_entries
        assert [entry.eval_tracks for entry in entries] == [["b", "a"], None, ["c"]]

    @pytest.mark.parametrize("tracks", [[], "a", ["a", "a"], [""], ["a", 1]])
    def test_invalid_eval_tracks_are_rejected(self, tracks: object) -> None:
        cfg = {
            "manifest": {"entries": [{"model": "/tmp/a.ckpt", "dataset": "demo/single_species", "eval_tracks": tracks}]}
        }
        with pytest.raises(ValueError, match="eval_tracks"):
            EvaluationManifest.from_config(cfg)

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
        cfg = {"manifest": {"entries": [{"model": "/tmp/a.ckpt", "dataset": "demo/single_species"}]}}
        manifest = EvaluationManifest.from_config(cfg)
        assert len(manifest.entries) == 1
        assert isinstance(manifest.entries[0], EvalEntry)
        assert manifest.stage1_entries and not manifest.validated_enhancer_entries

    def test_mixed_entries_dispatch_by_entry_type(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    {"entry_type": "stage1", "model": "/tmp/a.ckpt", "dataset": "demo/single_species"},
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
                    {"entry_type": "stage1", "dataset": "demo/single_species"},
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

    def test_signal_summary_defaults_mean(self) -> None:
        manifest = EvaluationManifest.from_config({"manifest": {"entries": [_validated_entry_cfg()]}})
        assert manifest.validated_enhancer_entries[0].signal_summary == "mean"

    def test_signal_summary_parsed(self) -> None:
        cfg = {"manifest": {"entries": [_validated_entry_cfg(signal_summary="max")]}}
        manifest = EvaluationManifest.from_config(cfg)
        assert manifest.validated_enhancer_entries[0].signal_summary == "max"

    def test_signal_summary_invalid_raises(self) -> None:
        cfg = {"manifest": {"entries": [_validated_entry_cfg(signal_summary="median")]}}
        with pytest.raises(ValueError, match="signal_summary"):
            EvaluationManifest.from_config(cfg)


class TestValidatedEnhancerCohortDeclarations:
    """Config-time checks of the ``cohort`` field (issue #345)."""

    def test_cohort_defaults_to_none_and_is_inherited_by_a_model_fan_out(self) -> None:
        cfg = {
            "manifest": {
                "cohort": "paper",
                "entries": [
                    _validated_groups_cfg(model=["m1", "m2"], target_to_track={"L5_ET": "X"}),
                    _validated_groups_cfg(model="m3", target_to_track={"L5_ET": "X"}, cohort=None),
                ],
            }
        }
        entries = EvaluationManifest.from_config(cfg).validated_enhancer_entries
        assert [(e.model, e.cohort) for e in entries] == [("m1", "paper"), ("m2", "paper"), ("m3", None)]

    def test_model_groups_inherit_the_entry_cohort(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    _validated_groups_cfg(
                        cohort="vocab",
                        model_groups=[
                            {"models": ["enf_a"], "target_to_track": {"L5_ET": "ENF_X"}},
                            {"models": ["cnn_1"], "target_to_track": {"L5_ET": "L5_ET"}},
                        ],
                    )
                ]
            }
        }
        entries = EvaluationManifest.from_config(cfg).validated_enhancer_entries
        assert {e.cohort for e in entries} == {"vocab"}

    @pytest.mark.parametrize("bad", ["", "   ", 3, ["a"]])
    def test_cohort_must_be_a_non_blank_string(self, bad: object) -> None:
        cfg = {"manifest": {"entries": [_validated_groups_cfg(model="m1", target_to_track={"L5_ET": "X"}, cohort=bad)]}}
        with pytest.raises(ValueError, match="'cohort' must be a non-blank string"):
            EvaluationManifest.from_config(cfg)

    def test_duplicate_entry_names_are_rejected(self) -> None:
        cfg = {
            "manifest": {
                "model": ["m1", "m2"],
                "entries": [_validated_groups_cfg(name="motor_cortex", target_to_track={"L5_ET": "X"})],
            }
        }
        with pytest.raises(ValueError, match=r"share the name\(s\) \['motor_cortex'\]"):
            EvaluationManifest.from_config(cfg)

    def test_independent_entries_may_differ_in_everything(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    _validated_groups_cfg(model="m1", target_to_track={"L5_ET": "X"}),
                    _validated_groups_cfg(
                        model="m2",
                        enhancer_table="/tmp/other.csv",
                        target_column="Label",
                        restrict_to_shared_targets=True,
                        target_to_track={"L5_ET": "X"},
                    ),
                ]
            }
        }
        entries = EvaluationManifest.from_config(cfg).validated_enhancer_entries
        assert [e.cohort for e in entries] == [None, None]

    @pytest.mark.parametrize(
        ("field", "other"),
        [
            ("enhancer_table", "/tmp/other.csv"),
            ("enhancer_id_column", "ID"),
            ("target_column", "Label"),
            ("restrict_to_shared_targets", True),
        ],
    )
    def test_cohort_members_must_agree_on_row_identity_fields(self, field: str, other: object) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    _validated_groups_cfg(model="m1", cohort="pair", target_to_track={"L5_ET": "X"}),
                    _validated_groups_cfg(model="m2", cohort="pair", target_to_track={"L5_ET": "X"}, **{field: other}),
                ]
            }
        }
        with pytest.raises(ValueError, match=rf"Cohort 'pair' members disagree on '{field}' \(m1=.*, m2=.*\)"):
            EvaluationManifest.from_config(cfg)

    def test_separate_cohorts_are_independent_of_each_other(self) -> None:
        cfg = {
            "manifest": {
                "entries": [
                    _validated_groups_cfg(model="m1", cohort="a", target_to_track={"L5_ET": "X"}),
                    _validated_groups_cfg(model="m2", cohort="a", target_to_track={"L5_ET": "X"}),
                    _validated_groups_cfg(
                        model="m3", cohort="b", enhancer_table="/tmp/other.csv", target_to_track={"L5_ET": "X"}
                    ),
                ]
            }
        }
        entries = EvaluationManifest.from_config(cfg).validated_enhancer_entries
        assert [e.cohort for e in entries] == ["a", "a", "b"]

    def test_directly_constructed_entries_normalize_cohort_like_config(self) -> None:
        def entry(name: str, cohort: str, **overrides: object) -> ValidatedEnhancerEntry:
            return ValidatedEnhancerEntry(
                entry_type="validated_enhancer_eval", model=name, name=name, cohort=cohort, **overrides
            )

        assert entry("a", " pair ").cohort == "pair"
        with pytest.raises(ValueError, match=r"Entry 'a': 'cohort' must be a non-blank string"):
            entry("a", "   ")
        # Padded and unpadded spellings name one cohort, so its shared-field check applies.
        with pytest.raises(ValueError, match=r"Cohort 'pair' members disagree on 'target_column'"):
            validate_validated_enhancer_cohorts(
                [entry("a", "pair", target_column="x"), entry("b", " pair ", target_column="y")]
            )
