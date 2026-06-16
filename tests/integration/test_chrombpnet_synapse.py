"""Integration tests for loading pretrained ChromBPNet models from Synapse.

These tests download ``models.GSE267154.tar.gz`` (Synapse entity syn63862585,
~723 MB) and verify that the PyTorch ``ChromBPNetModel`` loads each fold
correctly and produces sensible outputs.

Requirements
------------
- ``synapseclient`` + ``h5py`` installed: ``uv sync --group synapse``
- Synapse credentials configured: ``synapse login``

Markers
-------
All tests are marked ``@pytest.mark.integration`` so they are excluded from
the standard ``uv run pytest`` run.  Run them explicitly with::

    uv run --group synapse pytest tests/integration/test_chrombpnet_synapse.py -m integration -v

The archive is downloaded once and cached in
``~/.cache/enhancerdesigner/model_zoo/synapse/syn63862585/``.  Individual
h5 files are extracted from it on first use; subsequent runs are instant.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from enhancerdesigner.models.model_zoo import DEFAULT_CACHE_DIR, _download_from_synapse

CACHE_DIR = DEFAULT_CACHE_DIR

# Synapse entity ID for models.GSE267154.tar.gz
GSE267154_ENTITY_ID = "syn63862585"

# The 5 fold nobias h5 paths inside the archive
FOLD_ARCHIVE_MEMBERS = [f"fold_{n}/model.chrombpnet_nobias.fold_{n}.GSE267154.h5" for n in range(5)]

# Registry paths (entity_id:archive_member format)
FOLD_REGISTRY_PATHS = [f"{GSE267154_ENTITY_ID}:{member}" for member in FOLD_ARCHIVE_MEMBERS]

# ---------------------------------------------------------------------------
# Synapse availability guard
# ---------------------------------------------------------------------------

try:
    import synapseclient  # noqa: F401

    _SYNAPSE_AVAILABLE = True
except ImportError:
    _SYNAPSE_AVAILABLE = False

try:
    import h5py  # noqa: F401

    _H5PY_AVAILABLE = True
except ImportError:
    _H5PY_AVAILABLE = False

_SKIP_REASON = "Requires synapseclient + h5py (uv sync --group synapse) and Synapse credentials (synapse login)"
requires_synapse = pytest.mark.skipif(
    not (_SYNAPSE_AVAILABLE and _H5PY_AVAILABLE),
    reason=_SKIP_REASON,
)


# ---------------------------------------------------------------------------
# Session-scoped download fixture — archive downloaded at most once per run
# ---------------------------------------------------------------------------


@pytest.fixture(scope="session")
def gse267154_fold0_h5() -> Path:
    """Download fold 0 from Synapse; return local path to the h5 file.

    Skips if authentication fails. Uses the real cache dir so subsequent
    runs are instant.
    """
    registry_path = FOLD_REGISTRY_PATHS[0]
    try:
        return _download_from_synapse(registry_path, CACHE_DIR)
    except Exception as exc:
        pytest.skip(f"Could not download fold 0 from Synapse: {exc}")


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _load_fold(h5_path: Path, fold_n: int):
    from enhancerdesigner.models.chrombpnet import ChromBPNetModel

    return ChromBPNetModel.from_keras_h5(h5_path, target_names=[f"H1ESC-ATAC-fold{fold_n}"], nobias=True)


# ---------------------------------------------------------------------------
# Tests — fold 0 (single archive download)
# ---------------------------------------------------------------------------


@requires_synapse
@pytest.mark.integration
class TestChrombpnetFold0:
    """Load fold 0 and verify the basic BaseModel contract."""

    def test_loads_without_error(self, gse267154_fold0_h5):
        model = _load_fold(gse267154_fold0_h5, 0)
        assert model is not None

    def test_architecture_params(self, gse267154_fold0_h5):
        model = _load_fold(gse267154_fold0_h5, 0)
        assert model.input_length == 2114
        assert model.output_bins == 1000
        assert model.bin_size == 1

    def test_forward_profile_shape(self, gse267154_fold0_h5):
        model = _load_fold(gse267154_fold0_h5, 0)
        model.eval()
        x = torch.randint(0, 4, (2, model.input_length))
        with torch.no_grad():
            out = model.forward(x)
        assert out.shape == (2, 1000, 1)

    def test_forward_counts_shape(self, gse267154_fold0_h5):
        model = _load_fold(gse267154_fold0_h5, 0)
        model.eval()
        x = torch.rand(2, model.input_length, 4)
        with torch.no_grad():
            counts = model.forward_counts(x)
        assert counts.shape == (2, 1)

    def test_gradient_flows_through_forward_onehot(self, gse267154_fold0_h5):
        """forward_onehot must preserve gradients for gradient-based design."""
        model = _load_fold(gse267154_fold0_h5, 0)
        x = torch.rand(1, model.input_length, 4, requires_grad=True)
        profile = model.forward_onehot(x)
        profile.sum().backward()
        assert x.grad is not None
        assert not torch.all(x.grad == 0)

    def test_outputs_are_finite(self, gse267154_fold0_h5):
        model = _load_fold(gse267154_fold0_h5, 0)
        model.eval()
        x = torch.randint(0, 4, (2, model.input_length))
        x_onehot = torch.nn.functional.one_hot(x, 4).float()
        with torch.no_grad():
            profile, counts = model.forward_full(x_onehot)
        assert torch.isfinite(profile).all(), "Profile contains NaN or Inf"
        assert torch.isfinite(counts).all(), "Counts contain NaN or Inf"

    def test_different_sequences_give_different_outputs(self, gse267154_fold0_h5):
        model = _load_fold(gse267154_fold0_h5, 0)
        model.eval()
        torch.manual_seed(0)
        x1 = torch.randint(0, 4, (1, model.input_length))
        x2 = torch.randint(0, 4, (1, model.input_length))
        with torch.no_grad():
            out1 = model.forward(x1)
            out2 = model.forward(x2)
        assert not torch.allclose(out1, out2)


# ---------------------------------------------------------------------------
# Tests — all 5 folds (slow, extracts from cached archive)
# ---------------------------------------------------------------------------


@requires_synapse
@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("fold_n", list(range(5)))
class TestChrombpnetAllFolds:
    """Verify each of the 5 GSE267154 folds loads and produces correct shapes."""

    def test_loads_and_correct_shape(self, fold_n: int):
        registry_path = FOLD_REGISTRY_PATHS[fold_n]
        try:
            h5_path = _download_from_synapse(registry_path, CACHE_DIR)
        except Exception as exc:
            pytest.skip(f"Could not download fold {fold_n}: {exc}")

        model = _load_fold(h5_path, fold_n)
        model.eval()

        x = torch.randint(0, 4, (1, model.input_length))
        with torch.no_grad():
            out = model.forward(x)

        assert out.shape == (1, 1000, 1), f"fold {fold_n}: unexpected shape {out.shape}"
        assert torch.isfinite(out).all(), f"fold {fold_n}: output contains NaN/Inf"


# ---------------------------------------------------------------------------
# Zoo entry point test
# ---------------------------------------------------------------------------


@requires_synapse
@pytest.mark.integration
class TestChrombpnetZooLoad:
    """Test loading via load_model() zoo entry point."""

    def test_load_model_h1esc_atac_fold0(self, gse267154_fold0_h5):
        """load_model('chrombpnet-H1ESC-ATAC-fold0') returns a ChromBPNetModel in eval mode."""
        from enhancerdesigner.models import load_model
        from enhancerdesigner.models.chrombpnet import ChromBPNetModel

        model = load_model("chrombpnet-H1ESC-ATAC-fold0")
        assert isinstance(model, ChromBPNetModel)
        assert not model.training
