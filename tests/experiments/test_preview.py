"""Tests for metadata-only preview primitives and serializability reporting."""

import dataclasses
from pathlib import Path

import pytest
import torch

from regrex.experiments.preview import (
    CompatibilityIssue,
    ExperimentPreview,
    check_serializability,
    describe_serializability,
    is_json_safe,
)


class TestIsJsonSafe:
    @pytest.mark.parametrize(
        "value",
        [None, True, 1, 1.5, "a", Path("x"), {"a": [1, 2, {"b": None}]}, [1, "a", None]],
    )
    def test_json_safe_values(self, value):
        assert is_json_safe(value)

    def test_live_object_is_not_json_safe(self):
        assert not is_json_safe(torch.nn.Linear(4, 4))

    def test_non_string_keys_are_not_json_safe(self):
        assert not is_json_safe({1: "a"})


class TestDescribeSerializability:
    def test_json_safe_value_returns_none(self):
        assert describe_serializability("seed", 1) is None

    def test_live_object_is_reported(self):
        finding = describe_serializability("model", torch.nn.Linear(4, 4))
        assert finding is not None
        assert finding.name == "model"
        assert "Linear" in finding.type_name


class TestCheckSerializability:
    def test_reports_only_non_serializable_inputs(self):
        findings = check_serializability({"seed": 1, "model": torch.nn.Linear(4, 4)})
        assert [item.name for item in findings] == ["model"]


class TestExperimentPreview:
    def test_is_frozen(self):
        preview = ExperimentPreview(experiment_id="abc", output_dir=Path("out"))
        with pytest.raises(dataclasses.FrozenInstanceError):
            preview.experiment_id = "changed"  # type: ignore[misc]

    def test_headless_safe_when_clean(self):
        preview = ExperimentPreview(experiment_id="abc", output_dir=Path("out"))
        assert preview.is_headless_safe

    def test_not_headless_safe_with_non_serializable_input(self):
        finding = describe_serializability("model", torch.nn.Linear(4, 4))
        preview = ExperimentPreview(experiment_id="abc", output_dir=Path("out"), non_serializable=(finding,))
        assert not preview.is_headless_safe

    def test_not_headless_safe_with_error_compatibility_issue(self):
        issue = CompatibilityIssue(severity="error", code="length_mismatch", message="bad")
        preview = ExperimentPreview(experiment_id="abc", output_dir=Path("out"), compatibility=(issue,))
        assert not preview.is_headless_safe

    def test_warning_only_is_headless_safe(self):
        issue = CompatibilityIssue(severity="warning", code="slow", message="slow")
        preview = ExperimentPreview(experiment_id="abc", output_dir=Path("out"), compatibility=(issue,))
        assert preview.is_headless_safe

    def test_to_json_dict_is_json_serializable(self):
        import json

        preview = ExperimentPreview(experiment_id="abc", output_dir=Path("out"), resolved_choices={"model": "enformer"})
        json.dumps(preview.to_json_dict())
