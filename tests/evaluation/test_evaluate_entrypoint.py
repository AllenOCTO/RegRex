"""Tests for the evaluate.py entry-point helpers."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from enhancerdesigner.evaluation.evaluator import _load_eval_model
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
