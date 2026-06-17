"""Tests for the evaluate.py entry-point helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from enhancerdesigner.evaluate import _build_manifest, _report_results
from enhancerdesigner.evaluation.evaluator import EvaluationResults, _load_eval_model
from enhancerdesigner.evaluation.manifest import EvalEntry, EvaluationManifest, ValidatedEnhancerEntry
from enhancerdesigner.models.base import BaseModel


class _DummyModel(BaseModel):
    def __init__(self) -> None:
        super().__init__()
        self._param = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover
        return torch.zeros(x.shape[0], 1, 1)

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:  # pragma: no cover
        return torch.zeros(x.shape[0], 1, 1)

    @property
    def target_names(self) -> list[str]:
        return ["t"]

    @property
    def input_length(self) -> int:
        return 4

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return 1


def test_load_eval_model_dispatches_to_zoo_for_unknown_name() -> None:
    with patch("enhancerdesigner.evaluation.evaluator.load_model", return_value=_DummyModel()) as mock_load:
        model = _load_eval_model("BG-human-enformer", device="cpu")
    mock_load.assert_called_once_with("BG-human-enformer", device="cpu")
    assert isinstance(model, _DummyModel)


def test_load_eval_model_dispatches_to_local_checkpoint(tmp_path: Path) -> None:
    fake_ckpt = tmp_path / "model.ckpt"
    fake_ckpt.write_bytes(b"")  # only existence is checked before mocked load

    fake_hparams = {"hyper_parameters": {"model_config": {"_target_": "enhancerdesigner.models.dilated_cnn.create"}}}

    with (
        patch("torch.load", return_value=fake_hparams) as mock_torch_load,
        patch("enhancerdesigner.models.model_zoo._load_from_checkpoint", return_value=_DummyModel()) as mock_loader,
    ):
        model = _load_eval_model(str(fake_ckpt), device="cpu")

    mock_torch_load.assert_called_once()
    mock_loader.assert_called_once()
    _, kwargs = mock_loader.call_args
    assert kwargs["architecture"] == "dilated_cnn"
    assert Path(kwargs["checkpoint_path"]) == fake_ckpt
    assert isinstance(model, _DummyModel)


def test_load_eval_model_raises_when_architecture_undetectable(tmp_path: Path) -> None:
    fake_ckpt = tmp_path / "model.ckpt"
    fake_ckpt.write_bytes(b"")

    with patch("torch.load", return_value={"hyper_parameters": {}}):
        with pytest.raises(ValueError, match="Cannot determine architecture"):
            _load_eval_model(str(fake_ckpt), device="cpu")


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
