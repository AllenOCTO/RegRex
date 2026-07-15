"""Tests for :class:`regrex.losses.PoissonMultinomial`.

The load-bearing guarantee is parity: the loss must recover baskerville's
``poisson_multinomial`` exactly on an unpadded window. The
reference is transcribed to numpy below (baskerville is Apache-2.0, (c) 2023 Calico
LLC; https://github.com/calico/baskerville/blob/main/src/baskerville/metrics.py).
"""

from pathlib import Path

import hydra
import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from regrex.losses import PoissonMultinomial

CONF_LOSS_DIR = Path(__file__).parents[2] / "conf" / "loss"


def baskerville_poisson_multinomial(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    total_weight: float = 0.2,
    weight_range: float = 1.0,
    weight_exp: int = 4,
    epsilon: float = 1e-7,
    rescale: bool = False,
) -> float:
    """Numpy transcription of baskerville ``poisson_multinomial`` (mean-reduced).

    Signature matches the reference (``y_true`` first). Tensors are ``B x L x T``.
    """
    seq_len = y_true.shape[1]
    if weight_range == 1:
        position_weights = np.ones((1, seq_len, 1))
    else:
        pos_start = -(seq_len / 2 - 0.5)
        positions = np.arange(pos_start, seq_len / 2 + 0.5, dtype=np.float64)
        sigma = -pos_start / (np.log(weight_range)) ** (1 / weight_exp)
        position_weights = np.exp(-((positions / sigma) ** weight_exp))
        position_weights /= position_weights.max()
        position_weights = position_weights[None, :, None]

    y_true = y_true * position_weights
    y_pred = y_pred * position_weights

    s_true = y_true.sum(axis=-2)  # B x T
    s_pred = y_pred.sum(axis=-2)  # B x T

    poisson_term = s_pred - s_true * np.log(s_pred + epsilon)  # poisson(yt, yp)
    poisson_term /= position_weights.sum()

    y_true = y_true + epsilon
    y_pred = y_pred + epsilon

    p_pred = y_pred / np.expand_dims(s_pred, axis=-2)
    multinomial_dot = -(y_true * np.log(p_pred))
    multinomial_term = multinomial_dot.sum(axis=-2)
    multinomial_term /= position_weights.sum()

    loss_raw = multinomial_term + total_weight * poisson_term
    if rescale:
        loss_raw = loss_raw * 2 / (1 + total_weight)
    return float(loss_raw.mean())


@pytest.fixture
def signal() -> tuple[torch.Tensor, torch.Tensor]:
    """Non-negative ``(B, bins, C)`` targets and predictions with distinct structure."""
    torch.manual_seed(0)
    y_true = torch.rand(3, 16, 4).abs() * 5.0
    y_pred = (y_true + torch.rand(3, 16, 4) * 0.5).abs()
    return y_pred, y_true


class TestParity:
    def test_matches_baskerville_reference(self, signal):
        """Full mask == baskerville numpy reference."""
        y_pred, y_true = signal
        loss_fn = PoissonMultinomial(total_weight=0.2)
        got = loss_fn(y_pred, y_true).item()
        expected = baskerville_poisson_multinomial(y_true.double().numpy(), y_pred.double().numpy(), total_weight=0.2)
        assert got == pytest.approx(expected, abs=1e-4)

    def test_matches_reference_with_position_weighting(self, signal):
        """Parity also holds with non-uniform position weights (weight_range > 1)."""
        y_pred, y_true = signal
        loss_fn = PoissonMultinomial(total_weight=0.2, weight_range=2.0)
        got = loss_fn(y_pred, y_true).item()
        expected = baskerville_poisson_multinomial(
            y_true.double().numpy(), y_pred.double().numpy(), total_weight=0.2, weight_range=2.0
        )
        assert got == pytest.approx(expected, abs=1e-4)

    def test_total_weight_one_equals_poisson_nll(self, signal):
        """At total_weight=1 the loss collapses to plain elementwise Poisson NLL."""
        y_pred, y_true = signal
        loss_fn = PoissonMultinomial(total_weight=1.0)
        poisson_nll = torch.nn.PoissonNLLLoss(log_input=False, full=False, reduction="mean")
        torch.testing.assert_close(loss_fn(y_pred, y_true), poisson_nll(y_pred, y_true), atol=1e-4, rtol=1e-4)


class TestMaskNeutrality:
    def test_masked_junk_positions_do_not_change_loss(self, signal):
        """Appending masked-out junk bins leaves the loss unchanged."""
        y_pred, y_true = signal
        loss_fn = PoissonMultinomial()
        full_mask = torch.ones_like(y_pred, dtype=torch.bool)
        base = loss_fn(y_pred, y_true, mask=full_mask)

        junk_pred = torch.rand(3, 5, 4) * 1000.0
        junk_true = torch.rand(3, 5, 4) * 1000.0
        y_pred_ext = torch.cat([y_pred, junk_pred], dim=1)
        y_true_ext = torch.cat([y_true, junk_true], dim=1)
        mask_ext = torch.cat([full_mask, torch.zeros_like(junk_pred, dtype=torch.bool)], dim=1)

        extended = loss_fn(y_pred_ext, y_true_ext, mask=mask_ext)
        torch.testing.assert_close(base, extended, atol=1e-5, rtol=1e-5)

    def test_fully_masked_window_excluded_and_finite(self, signal):
        """A fully-masked window contributes nothing and yields no NaN/Inf."""
        y_pred, y_true = signal  # (3, 16, 4)
        loss_fn = PoissonMultinomial()

        mask = torch.ones_like(y_pred, dtype=torch.bool)
        mask[0] = False  # window 0 fully masked

        loss_full = loss_fn(y_pred, y_true, mask=mask)
        loss_rest = loss_fn(y_pred[1:], y_true[1:])  # only the valid windows

        assert torch.isfinite(loss_full)
        torch.testing.assert_close(loss_full, loss_rest, atol=1e-5, rtol=1e-5)


class TestGuards:
    def test_2d_input_raises(self):
        loss_fn = PoissonMultinomial()
        with pytest.raises(ValueError, match=r"\(B, bins, C\)"):
            loss_fn(torch.rand(10, 4), torch.rand(10, 4))

    def test_weight_range_below_one_raises(self):
        with pytest.raises(ValueError, match="weight_range"):
            PoissonMultinomial(weight_range=0.5)

    def test_gradients_flow(self, signal):
        y_pred, y_true = signal
        y_pred = y_pred.clone().requires_grad_(True)
        PoissonMultinomial()(y_pred, y_true).backward()
        assert y_pred.grad is not None
        assert torch.isfinite(y_pred.grad).all()


class TestConfigs:
    @staticmethod
    def _instantiate(name):
        return hydra.utils.instantiate(OmegaConf.load(CONF_LOSS_DIR / f"{name}.yaml"))

    def test_parity_config(self):
        loss_fn = self._instantiate("poisson_multinomial")
        assert isinstance(loss_fn, PoissonMultinomial)
        assert loss_fn.total_weight == 0.2
