"""Tests for the MPRA Lightning module helpers."""

import numpy as np
import torch

from regrex.mpra.lightning_mpra import _pearson


class TestPearson:
    """`_pearson` backs both val__corr and test__corr logging."""

    def test_perfect_positive_correlation(self):
        x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        torch.testing.assert_close(_pearson(x, 2 * x + 3), torch.tensor(1.0), atol=1e-5, rtol=0)

    def test_perfect_negative_correlation(self):
        x = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        torch.testing.assert_close(_pearson(x, -x), torch.tensor(-1.0), atol=1e-5, rtol=0)

    def test_matches_numpy_corrcoef(self):
        rng = np.random.default_rng(0)
        a = rng.normal(size=128).astype("float32")
        b = (0.5 * a + rng.normal(size=128)).astype("float32")
        expected = float(np.corrcoef(a, b)[0, 1])
        got = float(_pearson(torch.from_numpy(a), torch.from_numpy(b)))
        assert abs(got - expected) < 1e-4
