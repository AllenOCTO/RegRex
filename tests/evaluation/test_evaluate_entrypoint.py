"""Tests for the evaluate.py entry-point helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
from omegaconf import OmegaConf

from enhancerdesigner.evaluate import _build_manifest, _report_results
from enhancerdesigner.evaluation.evaluator import EvaluationResults
from enhancerdesigner.evaluation.manifest import EvalEntry, EvaluationManifest, ValidatedEnhancerEntry


def test_build_manifest_returns_unified_mixed_manifest() -> None:
    cfg = OmegaConf.create(
        {
            "eval": {
                "manifest": {
                    "entries": [
                        {"entry_type": "stage1", "model": "/tmp/a.ckpt", "dataset": "single_species_toy"},
                        {
                            "entry_type": "validated_enhancer_eval",
                            "model": "/tmp/b.ckpt",
                            "enhancer_table": "/tmp/e.csv",
                            "enhancer_id_column": "Enhancer ID",
                            "target_column": "Primary TCP",
                            "sequence_column": "Sequence",
                            "target_to_track": {"L5_ET": "x"},
                        },
                    ]
                }
            }
        }
    )
    manifest = _build_manifest(cfg)
    assert isinstance(manifest, EvaluationManifest)
    assert isinstance(manifest.entries[0], EvalEntry)
    assert isinstance(manifest.entries[1], ValidatedEnhancerEntry)


def test_report_results_writes_both_artifact_sets(tmp_path: Path) -> None:
    cfg = OmegaConf.create({"output_dir": str(tmp_path), "wandb": {"enabled": False}})
    result = EvaluationResults(
        stage1=pd.DataFrame([{"model": "m", "metric": "mae", "mean": 1.0}]),
        validated_enhancer=MagicMock(),
    )
    with (
        patch("enhancerdesigner.evaluate.write_summary") as mock_summary,
        patch("enhancerdesigner.evaluate.write_validated_enhancer_summary") as mock_ve_summary,
    ):
        _report_results(result, cfg)
    mock_summary.assert_called_once()
    mock_ve_summary.assert_called_once()


def test_report_results_no_output_skips_writers(tmp_path: Path) -> None:
    cfg = OmegaConf.create({"output_dir": str(tmp_path), "wandb": {"enabled": False}})
    result = EvaluationResults(stage1=pd.DataFrame(), validated_enhancer=None)
    with (
        patch("enhancerdesigner.evaluate.write_summary") as mock_summary,
        patch("enhancerdesigner.evaluate.write_validated_enhancer_summary") as mock_ve_summary,
    ):
        _report_results(result, cfg)
    mock_summary.assert_not_called()
    mock_ve_summary.assert_not_called()
