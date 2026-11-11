"""Regression tests for :func:`regrex.interpretation.tangermeme.deep_lift_shap`.

Contract under test (RegRex #343): the Tangermeme adapter must

* adapt Tangermeme's ``(B, 4, L)`` input to the canonical ``(B, L, 4)``
  :meth:`~regrex.models.base.BaseModel.forward_onehot` path, so real models run;
* keep the explained input and its references faithful to the canonical encoding:
  N stays ``ONEHOT_N`` and padding stays ``ONEHOT_PAD``, never a guessed base;
* hand the caller's ``content_mask`` to models that consume one;
* resolve species and track explicitly;
* run the actual DeepLIFT rescale rule, which Tangermeme can only apply when the
  model's nonlinear modules are visible to its hooks.
"""

import warnings
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

from regrex.interpretation import deep_lift_shap
from regrex.utils.sequence_encoding import N_INDEX, NUM_BASES, ONEHOT_N, ONEHOT_PAD, indices_to_onehot
from tests.interpretation.conftest import MultiSpeciesModel

from .conftest import SEQ_LEN, assert_rows_keep_their_own_sequence

N_SHUFFLES = 4


def _reference_rows(seen: torch.Tensor, explained: torch.Tensor) -> torch.Tensor:
    """Rows the model evaluated that are not the explained sequence itself: the references."""
    is_input = (seen == explained).flatten(1).all(dim=1)
    return torch.unique(seen[~is_input], dim=0)


class TestRealModels:
    """Real BaseModels expose integer ``forward`` and one-hot ``forward_onehot``; only the latter fits."""

    def test_runs_on_dilated_cnn(self, small_cnn, acgt_onehot):
        attributions = deep_lift_shap(small_cnn, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")
        assert attributions.shape == acgt_onehot.shape
        assert torch.isfinite(attributions).all()
        assert attributions.abs().sum() > 0, "gradient did not reach the input"

    def test_runs_on_alphagenome_wrapper(self):
        from regrex.models.alphagenome import AlphaGenomeWrapper

        input_length, bin_size = 1024, 128
        bins = input_length // bin_size

        def _differentiable_backend(dna_sequence, organism_index, resolutions=None, heads=None, **_):
            # Nonlinear, asymmetric function of the channels-last one-hot ``(B, L, 4)`` input.
            assert dna_sequence.shape[1:] == (input_length, NUM_BASES), dna_sequence.shape
            weights = torch.arange(1, NUM_BASES + 1, dtype=dna_sequence.dtype)
            signal = (
                (dna_sequence * weights).sum(-1).reshape(dna_sequence.size(0), bins, bin_size).mean(-1, keepdim=True)
            )
            out = torch.cat([F.softplus(signal), torch.tanh(signal), signal * signal], dim=-1)
            return {heads[0]: {resolutions[0]: out}}

        backend = MagicMock(side_effect=_differentiable_backend)
        with patch("regrex.models.alphagenome.AlphaGenome", return_value=backend):
            model = AlphaGenomeWrapper(input_length=input_length, bin_size=bin_size, output_bins=bins)
        model.target_names = ["softplus", "tanh", "square"]

        indices = torch.randint(0, NUM_BASES, (1, input_length), generator=torch.Generator().manual_seed(3))
        X = indices_to_onehot(indices).permute(0, 2, 1).contiguous()

        attributions = deep_lift_shap(model, X, target=1, n_shuffles=2, random_state=0, device="cpu")
        assert attributions.shape == X.shape
        assert torch.isfinite(attributions).all()
        assert attributions.abs().sum() > 0


class TestAmbiguousPositions:
    """N and padding are preserved, never substituted; the content mask reaches the model."""

    def test_model_sees_canonical_n_and_padding_rows(self, recording_conv_model, padded_sequence):
        X = padded_sequence.one_hot.permute(0, 2, 1).contiguous()
        fill = ~padded_sequence.content_mask[0]
        is_n = padded_sequence.integer_encoded[0] == N_INDEX
        assert fill.any() and is_n.any(), "fixture must contain both padding and an interior N"

        attributions = deep_lift_shap(recording_conv_model, X, target=0, n_shuffles=2, random_state=0, device="cpu")

        seen = torch.cat(recording_conv_model.seen_inputs)  # (rows, L, 4), channels-last
        assert seen.shape[0] >= 1 + 2, "model saw neither the input nor its references"
        pad_rows = torch.tensor(ONEHOT_PAD).expand(seen.shape[0], int(fill.sum()), NUM_BASES)
        n_rows = torch.tensor(ONEHOT_N).expand(seen.shape[0], int(is_n.sum()), NUM_BASES)
        torch.testing.assert_close(seen[:, fill], pad_rows, msg="padding was rewritten before reaching the model")
        torch.testing.assert_close(seen[:, is_n], n_rows, msg="N was rewritten before reaching the model")

        assert attributions.shape == X.shape
        assert torch.all(attributions[0][:, fill] == 0), "padding positions must score zero"
        assert torch.all(attributions[0][:, is_n] == 0), "N positions must score zero"
        assert attributions[0][:, padded_sequence.content_mask[0] & ~is_n].abs().sum() > 0

    def test_content_mask_reaches_consuming_model(self, recording_cnn, padded_sequence):
        X = padded_sequence.one_hot.permute(0, 2, 1).contiguous()
        content_mask = padded_sequence.content_mask

        deep_lift_shap(
            recording_cnn,
            X,
            target=0,
            n_shuffles=2,
            random_state=0,
            device="cpu",
            content_mask=content_mask,
        )

        assert recording_cnn.seen_masks, "model was never called through forward_onehot"
        for seen in recording_cnn.seen_masks:
            assert seen is not None, "content_mask was dropped on the way to the model"
            # Every evaluated row (input or reference) keeps the explained input's mask.
            assert torch.equal(seen, content_mask[0].expand(seen.shape[0], -1))

    def test_each_row_keeps_its_own_n_and_padding(self, recording_conv_model, padded_pair):
        """Two sequences with different fill patterns, batched so Tangermeme mixes their pairs."""
        X = padded_pair.one_hot.permute(0, 2, 1).contiguous()

        attributions = deep_lift_shap(
            recording_conv_model, X, target=0, n_shuffles=2, batch_size=3, random_state=0, device="cpu"
        )

        seen = torch.cat(recording_conv_model.seen_inputs)  # (rows, L, 4)
        assert_rows_keep_their_own_sequence(seen, padded_pair)

        fill = ~padded_pair.content_mask
        is_n = padded_pair.integer_encoded == N_INDEX
        for i in range(X.shape[0]):
            assert torch.all(attributions[i][:, fill[i]] == 0), f"sequence {i}: padding must score zero"
            assert torch.all(attributions[i][:, is_n[i]] == 0), f"sequence {i}: N must score zero"
            assert attributions[i][:, ~fill[i] & ~is_n[i]].abs().sum() > 0

    def test_each_row_gets_its_own_content_mask(self, recording_cnn, padded_pair):
        """The mask handed to the model must belong to the sequence each row came from."""
        X = padded_pair.one_hot.permute(0, 2, 1).contiguous()
        content_mask = padded_pair.content_mask
        assert not torch.equal(content_mask[0], content_mask[1])

        deep_lift_shap(
            recording_cnn,
            X,
            target=0,
            n_shuffles=2,
            batch_size=3,
            random_state=0,
            device="cpu",
            content_mask=content_mask,
        )

        assert recording_cnn.seen_inputs, "model was never called through forward_onehot"
        for x, mask in zip(recording_cnn.seen_inputs, recording_cnn.seen_masks, strict=True):
            assert mask is not None, "content_mask was dropped on the way to the model"
            owner = assert_rows_keep_their_own_sequence(x, padded_pair, require_all=False)
            assert torch.equal(mask, content_mask[owner]), "a row travelled with another sequence's mask"
        assert_rows_keep_their_own_sequence(torch.cat(recording_cnn.seen_inputs), padded_pair)


class TestTargetNone:
    def test_target_none_explains_the_sum_over_tracks(self, recording_conv_model, acgt_onehot):
        """``target=None`` sums the species' tracks; it must work when a batch holds several pairs."""
        X = acgt_onehot[:1]

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Convergence deltas too high", category=RuntimeWarning)
            attributions = deep_lift_shap(
                recording_conv_model, X, target=None, n_shuffles=N_SHUFFLES, batch_size=2, random_state=0, device="cpu"
            )
        assert attributions.shape == X.shape

        explained = X.transpose(1, 2)
        references = _reference_rows(torch.cat(recording_conv_model.seen_inputs), explained)
        assert references.shape[0] == N_SHUFFLES

        def f(x: torch.Tensor) -> torch.Tensor:
            return recording_conv_model.forward_onehot(x).sum(dim=(1, 2))

        with torch.no_grad():
            expected = f(explained)[0] - f(references).mean()
        torch.testing.assert_close(attributions.sum(), expected, atol=1e-3, rtol=1e-3)


class TestSpeciesAndTracks:
    def test_species_selects_head_and_target_is_validated(self, acgt_onehot):
        torch.manual_seed(0)
        model = MultiSpeciesModel(seq_len=SEQ_LEN).eval()
        kwargs = {"n_shuffles": 2, "random_state": 0, "device": "cpu"}

        mouse = deep_lift_shap(model, acgt_onehot, target=1, species="mouse", **kwargs)
        human = deep_lift_shap(model, acgt_onehot, target=1, species="human", **kwargs)
        assert mouse.shape == acgt_onehot.shape
        assert not torch.allclose(mouse, human), "species selection did not change the explained head"

        n_mouse_tracks = model.num_tracks["mouse"]
        with pytest.raises((IndexError, ValueError)):
            deep_lift_shap(model, acgt_onehot, target=n_mouse_tracks, species="mouse", **kwargs)


class TestDeepLiftRescaleRule:
    def test_attributions_satisfy_completeness(self, recording_conv_model, acgt_onehot):
        """sum(attributions) == f(x) - mean_j f(reference_j), which plain gradient x input violates."""
        X = acgt_onehot[:1]
        target = 1

        with warnings.catch_warnings():
            # Tangermeme's own convergence check; it fires when its rescale hooks never ran.
            warnings.filterwarnings("error", message="Convergence deltas too high", category=RuntimeWarning)
            attributions = deep_lift_shap(
                recording_conv_model, X, target=target, n_shuffles=N_SHUFFLES, random_state=0, device="cpu"
            )

        explained = X.transpose(1, 2)  # (1, L, 4)
        seen = torch.cat(recording_conv_model.seen_inputs)
        references = _reference_rows(seen, explained)
        assert references.shape[0] == N_SHUFFLES

        def f(x: torch.Tensor) -> torch.Tensor:
            return recording_conv_model.forward_onehot(x).sum(dim=1)[:, target]

        with torch.no_grad():
            expected = f(explained)[0] - f(references).mean()
        torch.testing.assert_close(attributions.sum(), expected, atol=1e-3, rtol=1e-3)
