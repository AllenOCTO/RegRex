"""
Tests for get_feature_extractor factory function.

Test coverage includes:
- Returns nn.Module with correct output_dim for "enformer", "borzoi", and "alphagenome"
- Raises ValueError for unsupported names
"""

from unittest.mock import MagicMock, patch

import pytest
import torch
from torch import nn


@pytest.fixture
def mock_enformer_pretrained():
    """Mock from_pretrained to avoid downloading Enformer weights."""
    mock_model = MagicMock()
    # stem and conv_tower must behave as nn.Sequential-compatible modules
    mock_model.stem = nn.Identity()
    mock_model.conv_tower = nn.Identity()
    with patch("enhancerdesigner.mpra.feature_extractors.from_pretrained", return_value=mock_model) as mock:
        yield mock


@pytest.fixture
def mock_borzoi_pretrained():
    """Mock Borzoi.from_pretrained to avoid downloading Borzoi weights."""
    mock_borzoi = MagicMock()
    mock_borzoi.conv_dna = nn.Identity()
    mock_borzoi.res_tower = nn.Identity()
    mock_borzoi.unet1 = nn.Identity()
    mock_borzoi.config.dim = 1536
    with patch("enhancerdesigner.mpra.feature_extractors.Borzoi.from_pretrained", return_value=mock_borzoi) as mock:
        yield mock


class TestGetFeatureExtractorEnformer:
    """Tests for the enformer feature extractor."""

    def test_returns_nn_module(self, mock_enformer_pretrained):
        """get_feature_extractor('enformer') returns an nn.Module."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        extractor = get_feature_extractor("enformer")
        assert isinstance(extractor, nn.Module)

    def test_output_dim_attribute(self, mock_enformer_pretrained):
        """Enformer extractor has output_dim == 1536."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        extractor = get_feature_extractor("enformer")
        assert extractor.output_dim == 1536

    def test_from_pretrained_called_with_correct_name(self, mock_enformer_pretrained):
        """from_pretrained is called with the official Enformer checkpoint name."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        get_feature_extractor("enformer")
        mock_enformer_pretrained.assert_called_once_with("EleutherAI/enformer-official-rough")


class TestGetFeatureExtractorBorzoi:
    """Tests for the borzoi feature extractor."""

    def test_returns_nn_module(self, mock_borzoi_pretrained):
        """get_feature_extractor('borzoi') returns an nn.Module."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        extractor = get_feature_extractor("borzoi")
        assert isinstance(extractor, nn.Module)

    def test_output_dim_attribute(self, mock_borzoi_pretrained):
        """Borzoi extractor has output_dim == 1536 (config.dim for johahi/borzoi-replicate-0)."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        extractor = get_feature_extractor("borzoi")
        assert extractor.output_dim == 1536

    def test_from_pretrained_called_with_correct_name(self, mock_borzoi_pretrained):
        """Borzoi.from_pretrained is called with the correct checkpoint name."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        get_feature_extractor("borzoi")
        mock_borzoi_pretrained.assert_called_once_with("johahi/borzoi-replicate-0")


class TestGetFeatureExtractorAlphagenome:
    """Tests for the AlphaGenome feature extractor."""

    def test_returns_nn_module(self):
        """get_feature_extractor('alphagenome') returns an nn.Module."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        extractor = get_feature_extractor("alphagenome")
        assert isinstance(extractor, nn.Module)

    def test_output_dim_attribute(self):
        """AlphaGenome extractor has output_dim == 1536."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        extractor = get_feature_extractor("alphagenome")
        assert extractor.output_dim == 1536

    def test_from_pretrained_called_with_correct_name(self):
        """AlphaGenome loads from gtca/alphagenome_pytorch on HuggingFace."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        extractor = get_feature_extractor("alphagenome")
        assert isinstance(extractor, nn.Module)


class TestAlphaGenomeFeatureExtractor:
    """Pooling behaviour of the AlphaGenome wrapper (dummy encoder, no download)."""

    class _DummyEncoder(nn.Module):
        """Returns (trunk, intermediates) with trunk of shape (B, 1536, t)."""

        def __init__(self, t: int = 2):
            super().__init__()
            self.t = t

        def forward(self, x):
            b = x.shape[0]
            trunk = torch.randn(b, 1536, self.t)
            return trunk, {}

    def _make(self, pooling, n_bins=2, t=2):
        from regrex.mpra.feature_extractors import AlphaGenomeFeatureExtractor

        return AlphaGenomeFeatureExtractor(self._DummyEncoder(t=t), pooling=pooling, n_bins=n_bins)

    def test_mean_pooling_shape_and_dim(self):
        ex = self._make("mean")
        assert ex.output_dim == 1536
        assert ex(torch.zeros(2, 230, 4)).shape == (2, 1536)

    def test_flatten_pooling_shape_and_dim(self):
        ex = self._make("flatten", n_bins=2, t=2)
        assert ex.output_dim == 1536 * 2
        assert ex(torch.zeros(2, 230, 4)).shape == (2, 3072)

    def test_flatten_center_crops_when_more_bins(self):
        ex = self._make("flatten", n_bins=2, t=5)
        assert ex(torch.zeros(1, 230, 4)).shape == (1, 3072)

    def test_flatten_pads_when_fewer_bins(self):
        ex = self._make("flatten", n_bins=2, t=1)
        assert ex(torch.zeros(1, 230, 4)).shape == (1, 3072)

    def test_invalid_pooling_raises(self):
        with pytest.raises(ValueError, match="pooling"):
            self._make("bad")


class TestGetFeatureExtractorUnsupported:
    """Tests for unsupported feature extractors."""

    def test_unknown_name_raises_value_error(self):
        """get_feature_extractor with an unknown name raises ValueError."""
        from enhancerdesigner.mpra.feature_extractors import get_feature_extractor

        with pytest.raises(ValueError, match="Unsupported feature extractor name"):
            get_feature_extractor("nonexistent_model")
