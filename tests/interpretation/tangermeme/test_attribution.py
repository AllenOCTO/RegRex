"""Regression tests for :func:`regrex.interpretation.tangermeme.deep_lift_shap`.

Contract under test (RegRex #343): the Tangermeme adapter must

* adapt Tangermeme's ``(B, 4, L)`` input to the canonical ``(B, L, 4)``
  :meth:`~regrex.models.base.BaseModel.forward_onehot` path, so real models run;
* keep N and padding as encoded, hold them fixed in the references and score them zero,
  instead of rewriting them to a guessed base;
* hand the caller's ``content_mask`` to models that consume one, row by row, and hold
  fill positions fixed in the references and at zero in the scores;
* resolve species and track explicitly, and explain the summed tracks for ``target=None``;
* run the actual DeepLIFT rescale rule, which Tangermeme can only apply when the
  model's nonlinear modules are visible to its hooks.
"""

import re
import warnings
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn.functional as F

from regrex.interpretation import deep_lift_shap
from regrex.interpretation.tangermeme import attribution as attribution_module
from regrex.interpretation.tangermeme.attribution import (
    completeness_residuals,
    sequences_per_chunk,
    unsupported_nonlinear_modules,
)
from regrex.utils.sequence_encoding import N_INDEX, NUM_BASES, ONEHOT_N, ONEHOT_PAD, PADDING_INDEX, indices_to_onehot
from tests.interpretation.conftest import ConvScalarModel, MultiSpeciesModel

from .conftest import SEQ_LEN, owner_of_rows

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
        assert attributions.dtype == torch.float32
        assert torch.isfinite(attributions).all()
        assert attributions.abs().sum() > 0, "gradient did not reach the input"

    @staticmethod
    def _mock_alphagenome(input_length: int = 1024, bin_size: int = 128):
        """An AlphaGenomeWrapper over a differentiable stand-in backend with three unnamed tracks."""
        from regrex.models.alphagenome import AlphaGenomeWrapper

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
        indices = torch.randint(0, NUM_BASES, (1, input_length), generator=torch.Generator().manual_seed(3))
        return model, indices_to_onehot(indices).permute(0, 2, 1).contiguous()

    def test_runs_on_alphagenome_wrapper(self):
        model, X = self._mock_alphagenome()
        model.target_names = ["softplus", "tanh", "square"]

        attributions = deep_lift_shap(model, X, target=1, n_shuffles=2, random_state=0, device="cpu")
        assert attributions.shape == X.shape
        assert torch.isfinite(attributions).all()
        assert attributions.abs().sum() > 0

    def test_alphagenome_without_track_names_validates_target_against_its_output(self):
        """The unmodified load path names no tracks; the head's width still bounds the target."""
        model, X = self._mock_alphagenome()
        assert model.target_names == []

        attributions = deep_lift_shap(model, X, target=2, n_shuffles=2, random_state=0, device="cpu")
        assert attributions.shape == X.shape
        assert attributions.abs().sum() > 0

        with pytest.raises(IndexError, match="3 output tracks"):
            deep_lift_shap(model, X, target=3, n_shuffles=2, random_state=0, device="cpu")


class TestPaddedInput:
    """Padding is accepted: the model sees it as encoded, references keep it, and it scores zero."""

    def test_padding_reaches_the_model_as_encoded_and_scores_zero(self, recording_conv_model, padded_sequence):
        X = padded_sequence.one_hot.permute(0, 2, 1).contiguous()
        integer = padded_sequence.integer_encoded[0]
        is_pad = integer == PADDING_INDEX
        is_n = integer == N_INDEX
        assert is_pad.any() and is_n.any()

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Convergence deltas too high", category=RuntimeWarning)
            attributions = deep_lift_shap(
                recording_conv_model, X, target=0, n_shuffles=N_SHUFFLES, random_state=0, device="cpu"
            )

        seen = torch.cat(recording_conv_model.seen_inputs)  # (rows, L, 4)
        assert seen.shape[0] >= 1 + N_SHUFFLES
        pad_rows = torch.tensor(ONEHOT_PAD).expand(seen.shape[0], int(is_pad.sum()), NUM_BASES)
        torch.testing.assert_close(seen[:, is_pad], pad_rows, msg="padding was rewritten before reaching the model")
        n_rows = torch.tensor(ONEHOT_N).expand(seen.shape[0], int(is_n.sum()), NUM_BASES)
        torch.testing.assert_close(seen[:, is_n], n_rows, msg="N was rewritten before reaching the model")
        assert _reference_rows(seen, X.transpose(1, 2)).shape[0] == N_SHUFFLES, "references were not shuffled"

        fixed = is_pad | is_n
        assert torch.all(attributions[0][:, fixed] == 0), "N and padding must score zero"
        assert attributions[0][:, ~fixed].abs().sum() > 0

    def test_padded_input_travels_with_its_mask_to_a_mask_aware_model(self, recording_cnn, padded_sequence):
        X = padded_sequence.one_hot.permute(0, 2, 1).contiguous()
        content_mask = padded_sequence.content_mask
        is_pad = padded_sequence.integer_encoded[0] == PADDING_INDEX

        attributions = deep_lift_shap(
            recording_cnn, X, target=0, n_shuffles=2, random_state=0, device="cpu", content_mask=content_mask
        )

        assert recording_cnn.seen_masks, "model was never called through forward_onehot"
        for x, mask in zip(recording_cnn.seen_inputs, recording_cnn.seen_masks, strict=True):
            assert mask is not None and torch.equal(mask, content_mask[0].expand(x.shape[0], -1))
            torch.testing.assert_close(
                x[:, is_pad], torch.tensor(ONEHOT_PAD).expand(x.shape[0], int(is_pad.sum()), NUM_BASES)
            )
        assert torch.all(attributions[0][:, ~content_mask[0]] == 0), "fill positions must score zero"
        assert attributions[0][:, content_mask[0]].abs().sum() > 0

    def test_non_canonical_rows_are_rejected_before_calling_the_model(self, recording_conv_model, acgt_onehot):
        X = acgt_onehot.clone()
        X[1, :, 5] = torch.tensor([0.5, 0.5, 0.0, 0.0])

        with pytest.raises(ValueError, match=r"1 row\(s\) in sequence\(s\) 1\b"):
            deep_lift_shap(recording_conv_model, X, target=0, n_shuffles=2, random_state=0, device="cpu")
        assert not recording_conv_model.seen_inputs, "the model was called on refused input"


class TestN:
    """N reaches the model as ``ONEHOT_N``, is never shuffled, and scores zero."""

    def test_n_is_kept_held_fixed_and_scored_zero(self, recording_conv_model, n_sequence, capsys):
        X = n_sequence.one_hot.permute(0, 2, 1).contiguous()
        is_n = n_sequence.integer_encoded[0] == N_INDEX
        assert is_n.any() and n_sequence.content_mask.all()

        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Convergence deltas too high", category=RuntimeWarning)
            attributions = deep_lift_shap(
                recording_conv_model, X, target=0, n_shuffles=N_SHUFFLES, random_state=0, device="cpu"
            )

        seen = torch.cat(recording_conv_model.seen_inputs)  # (rows, L, 4)
        assert seen.shape[0] >= 1 + N_SHUFFLES
        n_rows = torch.tensor(ONEHOT_N).expand(seen.shape[0], int(is_n.sum()), NUM_BASES)
        torch.testing.assert_close(seen[:, is_n], n_rows, msg="N was rewritten or shuffled before reaching the model")
        assert _reference_rows(seen, X.transpose(1, 2)).shape[0] == N_SHUFFLES, "references were not shuffled"

        assert torch.all(attributions[0][:, is_n] == 0), "N positions must score zero"
        assert attributions[0][:, ~is_n].abs().sum() > 0
        assert "must be one-hot" not in capsys.readouterr().out, "tangermeme's validation print leaked to stdout"


class TestContentMask:
    """A mask over real-base flanks is accepted; fill is held fixed, scored zero, and reaches the model."""

    def test_content_mask_reaches_consuming_model(self, recording_cnn, masked_sequence):
        attributions = deep_lift_shap(
            recording_cnn,
            masked_sequence.X,
            target=0,
            n_shuffles=2,
            random_state=0,
            device="cpu",
            content_mask=masked_sequence.content_mask,
        )

        assert recording_cnn.seen_masks, "model was never called through forward_onehot"
        for seen in recording_cnn.seen_masks:
            assert seen is not None, "content_mask was dropped on the way to the model"
            # Every evaluated row (input or reference) keeps the explained input's mask.
            assert torch.equal(seen, masked_sequence.content_mask[0].expand(seen.shape[0], -1))

        fill = ~masked_sequence.content_mask[0]
        assert torch.all(attributions[0][:, fill] == 0), "fill positions must score zero"
        assert attributions[0][:, ~fill].abs().sum() > 0

    def test_fill_positions_are_held_fixed_in_references(self, recording_conv_model, masked_sequence):
        deep_lift_shap(
            recording_conv_model,
            masked_sequence.X,
            target=0,
            n_shuffles=N_SHUFFLES,
            random_state=0,
            device="cpu",
            content_mask=masked_sequence.content_mask,
        )

        seen = torch.cat(recording_conv_model.seen_inputs)  # (rows, L, 4)
        explained = masked_sequence.X.transpose(1, 2)
        references = _reference_rows(seen, explained)
        assert references.shape[0] == N_SHUFFLES, "references were not shuffled"
        fill = ~masked_sequence.content_mask[0]
        torch.testing.assert_close(
            references[:, fill], explained[:, fill].expand(N_SHUFFLES, -1, -1), msg="fill was shuffled"
        )

    def test_mask_a_base_model_does_not_consume_is_reported(self, recording_conv_model, masked_sequence, caplog):
        """A BaseModel that takes no mask runs without it; the log must say so."""
        assert not recording_conv_model.consumes_content_mask
        with caplog.at_level("WARNING", logger="regrex.interpretation.tangermeme.attribution"):
            deep_lift_shap(
                recording_conv_model,
                masked_sequence.X,
                target=0,
                n_shuffles=2,
                random_state=0,
                device="cpu",
                content_mask=masked_sequence.content_mask,
            )
        assert any("does not consume a content mask" in record.getMessage() for record in caplog.records)

    def test_mask_a_consuming_model_receives_is_not_reported_as_dropped(self, recording_cnn, masked_sequence, caplog):
        with caplog.at_level("WARNING", logger="regrex.interpretation.tangermeme.attribution"):
            deep_lift_shap(
                recording_cnn,
                masked_sequence.X,
                target=0,
                n_shuffles=2,
                random_state=0,
                device="cpu",
                content_mask=masked_sequence.content_mask,
            )
        assert not any("content mask" in record.getMessage() for record in caplog.records)

    def test_plain_module_keeps_fill_fixed_and_scored_zero(self, masked_sequence):
        """A plain module cannot take the mask, but fill still shapes the references and the scores."""

        class PlainRecordingModule(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = torch.nn.Conv1d(NUM_BASES, 4, kernel_size=3, padding=1)
                self.activation = torch.nn.ReLU()
                self.head = torch.nn.Linear(4, 2)
                self.seen_inputs: list[torch.Tensor] = []

            def forward(self, x: torch.Tensor) -> torch.Tensor:  # (B, 4, L) -> (B, 2)
                self.seen_inputs.append(x.detach().cpu().clone())
                return self.head(self.activation(self.conv(x)).mean(dim=-1))

        torch.manual_seed(0)
        model = PlainRecordingModule().eval()

        attributions = deep_lift_shap(
            model,
            masked_sequence.X,
            target=0,
            n_shuffles=N_SHUFFLES,
            random_state=0,
            device="cpu",
            content_mask=masked_sequence.content_mask,
        )

        fill = ~masked_sequence.content_mask[0]
        references = _reference_rows(torch.cat(model.seen_inputs), masked_sequence.X)  # (R, 4, L)
        assert references.shape[0] == N_SHUFFLES, "references were not shuffled"
        torch.testing.assert_close(
            references[:, :, fill], masked_sequence.X[:, :, fill].expand(N_SHUFFLES, -1, -1), msg="fill was shuffled"
        )
        assert torch.all(attributions[0][:, fill] == 0), "fill positions must score zero"
        assert attributions[0][:, ~fill].abs().sum() > 0

    def test_content_mask_travels_through_a_max_pooled_model(self, pooled_cnn, masked_sequence):
        """tangermeme hooks MaxPool1d; downsampling the mask must not disturb those hooks."""
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message="Convergence deltas too high", category=RuntimeWarning)
            attributions = deep_lift_shap(
                pooled_cnn,
                masked_sequence.X,
                target=0,
                n_shuffles=N_SHUFFLES,
                random_state=0,
                device="cpu",
                content_mask=masked_sequence.content_mask,
            )

        assert attributions.shape == masked_sequence.X.shape
        assert torch.isfinite(attributions).all()
        fill = ~masked_sequence.content_mask[0]
        assert torch.all(attributions[0][:, fill] == 0)
        assert attributions[0][:, ~fill].abs().sum() > 0

    def test_each_row_gets_its_own_content_mask(self, recording_cnn, masked_pair):
        """Two sequences with different masks, batched so Tangermeme mixes their pairs."""
        content_mask = masked_pair.content_mask
        assert not torch.equal(content_mask[0], content_mask[1])

        deep_lift_shap(
            recording_cnn,
            masked_pair.X,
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
            owner = owner_of_rows(x, masked_pair)
            assert torch.equal(mask, content_mask[owner]), "a row travelled with another sequence's mask"
        owners = owner_of_rows(torch.cat(recording_cnn.seen_inputs), masked_pair)
        assert set(owners.tolist()) == {0, 1}, "some sequence was never evaluated"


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


class TestDtype:
    def test_half_precision_model_yields_finite_float32_attributions(self, acgt_onehot):
        """tangermeme follows the model's dtype; the returned scores are float32 regardless.

        Characterisation, not regression: it pins the contract that callers never receive
        half-precision or non-finite attributions from a bfloat16 checkpoint.
        """
        from regrex.models.dilated_cnn import DilatedCNN

        from .conftest import _dilated_cnn_kwargs

        torch.manual_seed(0)
        model = DilatedCNN(**_dilated_cnn_kwargs()).to(torch.bfloat16).eval()
        assert next(model.parameters()).dtype == torch.bfloat16

        attributions = deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")

        assert attributions.dtype == torch.float32
        assert attributions.shape == acgt_onehot.shape
        assert torch.isfinite(attributions).all()
        assert attributions.abs().sum() > 0

    def test_unnamed_track_probe_follows_the_model_dtype(self, acgt_onehot):
        """The probe that sizes an unnamed head must run in the model's dtype, like tangermeme's own passes."""
        torch.manual_seed(0)
        model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=3).to(torch.bfloat16).eval()
        model._target_names = []

        attributions = deep_lift_shap(model, acgt_onehot, target=2, n_shuffles=2, random_state=0, device="cpu")
        assert attributions.dtype == torch.float32
        assert torch.isfinite(attributions).all()
        assert attributions.abs().sum() > 0

        with pytest.raises(IndexError, match="3 output tracks"):
            deep_lift_shap(model, acgt_onehot, target=3, n_shuffles=2, random_state=0, device="cpu")


class _EnformerStyleGELU(torch.nn.Module):
    """enformer-pytorch's GELU: ``x * sigmoid(1.702 x)``, a module tangermeme has no rescale rule for."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(1.702 * x) * x


class _ScaledOutputModel(ConvScalarModel):
    """ConvScalarModel whose output is multiplied by ``scale``: the same function at another output scale."""

    def __init__(self, *args, scale: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.scale = scale

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        return super()._forward_impl(x) * self.scale


class _NonFiniteForARichModel(ConvScalarModel):
    """ConvScalarModel whose prediction is NaN for rows with more than ``max_a_count`` A bases.

    Shuffled references keep the base composition of their sequence, so a sequence above the
    threshold is NaN together with all of its references and the other sequences stay finite.
    """

    def __init__(self, *args, max_a_count: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.max_a_count = max_a_count

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        out = super()._forward_impl(x)  # (B, 1, C)
        a_rich = x[:, :, 0].sum(dim=1) > self.max_a_count  # (B,)
        return out + torch.where(a_rich, torch.nan, 0.0).to(out.dtype).view(-1, 1, 1)


def _non_finite_model(acgt_onehot: torch.Tensor) -> tuple[_NonFiniteForARichModel, int]:
    """A model that is NaN on exactly one of the two sequences, and that sequence's batch index."""
    a_counts = acgt_onehot[:, 0].sum(dim=1)  # (B,)
    assert a_counts[0] != a_counts[1], "the fixture sequences must differ in A count"
    torch.manual_seed(0)
    model = _NonFiniteForARichModel(seq_len=SEQ_LEN, num_tracks=3, max_a_count=float(a_counts.mean())).eval()
    return model, int(a_counts.argmax())


class TestNonFiniteCompleteness:
    """A NaN or infinite residual is never reported as passing: strict raises and report warns."""

    def test_strict_raises_on_a_non_finite_prediction(self, acgt_onehot, caplog):
        model, affected = _non_finite_model(acgt_onehot)

        with (
            caplog.at_level("ERROR", logger="regrex.interpretation.tangermeme.attribution"),
            pytest.raises(ValueError, match=r"not finite for 1 of 2 sequence\(s\)") as raised,
        ):
            deep_lift_shap(
                model, acgt_onehot, target=0, n_shuffles=N_SHUFFLES, random_state=0, device="cpu", completeness="strict"
            )

        message = str(raised.value)
        assert f"(batch index {affected})" in message
        assert "Check the model output" in message
        assert any(r.levelname == "ERROR" and r.getMessage() == message for r in caplog.records)

    def test_report_warns_on_a_non_finite_prediction(self, acgt_onehot, caplog):
        model, affected = _non_finite_model(acgt_onehot)

        with caplog.at_level("INFO", logger="regrex.interpretation.tangermeme.attribution"):
            attributions = deep_lift_shap(
                model, acgt_onehot, target=0, n_shuffles=N_SHUFFLES, random_state=0, device="cpu"
            )

        reports = [r for r in caplog.records if r.getMessage().startswith("Completeness residuals")]
        assert len(reports) == 1 and reports[0].levelname == "WARNING", [r.getMessage() for r in caplog.records]
        assert f"not finite for 1 of 2 sequence(s) (batch index {affected})" in reports[0].getMessage()
        assert "0 sequence(s) exceed the tolerance" in reports[0].getMessage()
        assert torch.isfinite(attributions[1 - affected]).all()

    @pytest.mark.parametrize("bad", [torch.nan, torch.inf])
    def test_non_finite_residual_does_not_hide_finite_ones_above_tolerance(self, bad, caplog):
        residuals = torch.tensor([0.0, bad, 0.5, bad])
        relative = torch.tensor([0.0, bad, 0.5, bad])
        expected = r"not finite for 2 of 4 sequence\(s\) \(batch index 1, 3\).*1 sequence\(s\) exceed the tolerance"

        with pytest.raises(ValueError, match=expected):
            attribution_module._report_completeness(residuals, relative, "strict", 1e-3)

        caplog.clear()
        with caplog.at_level("INFO", logger="regrex.interpretation.tangermeme.attribution"):
            attribution_module._report_completeness(residuals, relative, "report", 1e-3)
        assert [r.levelname for r in caplog.records] == ["WARNING"]
        assert re.search(expected, caplog.records[0].getMessage())

    def test_relative_residual_of_a_non_finite_gap_is_not_zero(self):
        from regrex.interpretation.tangermeme.attribution import relative_completeness_residuals

        gap = torch.tensor([torch.nan, torch.inf, 0.0])
        relative = relative_completeness_residuals(gap, torch.ones(3), torch.ones(3, NUM_BASES, SEQ_LEN))
        assert not torch.isfinite(relative[:2]).any()
        assert relative[2] == 0


class TestCompleteness:
    """Residuals are reported by default, strict raises, and uncovered modules are named up front."""

    def test_relu_conv_model_is_covered_and_residuals_are_small(self, recording_conv_model, acgt_onehot, caplog):
        assert not unsupported_nonlinear_modules(recording_conv_model)

        with caplog.at_level("INFO", logger="regrex.interpretation.tangermeme.attribution"):
            deep_lift_shap(
                recording_conv_model, acgt_onehot, target=0, n_shuffles=N_SHUFFLES, random_state=0, device="cpu"
            )

        reports = [r for r in caplog.records if r.getMessage().startswith("Completeness residuals")]
        assert len(reports) == 1 and reports[0].levelname == "INFO"
        assert not any("rescale rule does not cover" in r.getMessage() for r in caplog.records)

    def test_custom_gelu_is_named_and_breaks_completeness(self, acgt_onehot, caplog):
        torch.manual_seed(0)
        model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=3).eval()
        model.activation = _EnformerStyleGELU()
        assert unsupported_nonlinear_modules(model) == {"_EnformerStyleGELU": 1}

        with caplog.at_level("WARNING", logger="regrex.interpretation.tangermeme.attribution"):
            deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=N_SHUFFLES, random_state=0, device="cpu")
        warnings_seen = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
        assert any("_EnformerStyleGELU x1" in m for m in warnings_seen), warnings_seen

        with pytest.raises(ValueError, match="Completeness residuals"):
            deep_lift_shap(
                model,
                acgt_onehot,
                target=0,
                n_shuffles=N_SHUFFLES,
                random_state=0,
                device="cpu",
                completeness="strict",
                completeness_tolerance=1e-6,
            )

    def test_subclass_of_a_covered_activation_is_rejected_before_tangermeme_fails(self, acgt_onehot):
        """tangermeme hooks a subclass of a rescale-rule module but has no rule for it, and fails in the backward pass."""

        class _MyReLU(torch.nn.ReLU):
            pass

        torch.manual_seed(0)
        model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=3).eval()
        model.activation = _MyReLU()
        before = _module_state(model)

        with pytest.raises(
            ValueError, match=r"tangermeme will fail on this model: activation \(_MyReLU, a subclass of ReLU\)"
        ):
            deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")
        assert _module_state(model) == before

    @pytest.mark.parametrize("completeness", ["report", "strict"])
    def test_incompleteness_hidden_by_a_small_output_scale_is_warned_about(self, acgt_onehot, caplog, completeness):
        """The residual is an absolute gap below a prediction difference of 1, so small outputs always pass it.

        The same uncovered activation that fails the tolerance at output scale 1 passes it at
        scale 0.01. The gap relative to the size of the attributions does not change with the
        scale, and is what the warning reports.
        """
        torch.manual_seed(0)
        model = _ScaledOutputModel(seq_len=SEQ_LEN, num_tracks=3, scale=0.01).eval()
        model.activation = _EnformerStyleGELU()

        with caplog.at_level("INFO", logger="regrex.interpretation.tangermeme.attribution"):
            deep_lift_shap(
                model,
                acgt_onehot,
                target=0,
                n_shuffles=N_SHUFFLES,
                random_state=0,
                device="cpu",
                completeness=completeness,
            )

        reports = [r for r in caplog.records if r.getMessage().startswith("Completeness residuals")]
        assert len(reports) == 1 and reports[0].levelname == "WARNING", [r.getMessage() for r in caplog.records]
        assert "relative to the size of the attributions" in reports[0].getMessage()

    @pytest.mark.parametrize("scale", [0.01, 1.0, 100.0])
    def test_covered_model_is_not_warned_about_at_any_output_scale(self, acgt_onehot, caplog, scale):
        torch.manual_seed(0)
        model = _ScaledOutputModel(seq_len=SEQ_LEN, num_tracks=3, scale=scale).eval()

        with caplog.at_level("INFO", logger="regrex.interpretation.tangermeme.attribution"):
            deep_lift_shap(
                model, acgt_onehot, target=0, n_shuffles=N_SHUFFLES, random_state=0, device="cpu", completeness="strict"
            )

        reports = [r for r in caplog.records if r.getMessage().startswith("Completeness residuals")]
        assert len(reports) == 1 and reports[0].levelname == "INFO", [r.getMessage() for r in caplog.records]

    def test_relative_residual_does_not_depend_on_the_output_scale(self, acgt_onehot):
        from regrex.interpretation.tangermeme.attribution import relative_completeness_residuals

        relative = {}
        for scale in (0.01, 1.0, 100.0):
            torch.manual_seed(0)
            model = _ScaledOutputModel(seq_len=SEQ_LEN, num_tracks=3, scale=scale).eval()
            model.activation = _EnformerStyleGELU()
            attributions = deep_lift_shap(
                model, acgt_onehot, target=0, n_shuffles=N_SHUFFLES, random_state=0, device="cpu", completeness="off"
            )
            gap = torch.full((attributions.shape[0],), 0.5 * scale)
            relative[scale] = relative_completeness_residuals(gap, torch.zeros_like(gap), attributions)

        torch.testing.assert_close(relative[0.01], relative[1.0], rtol=1e-4, atol=0)
        torch.testing.assert_close(relative[100.0], relative[1.0], rtol=1e-4, atol=0)

    def test_relative_residual_of_all_zero_attributions(self):
        """No attribution and no gap is complete; no attribution with a gap is entirely unexplained."""
        from regrex.interpretation.tangermeme.attribution import relative_completeness_residuals

        zeros = torch.zeros(2, NUM_BASES, SEQ_LEN)
        relative = relative_completeness_residuals(torch.tensor([0.0, 0.3]), torch.tensor([0.0, 0.3]), zeros)
        torch.testing.assert_close(relative, torch.tensor([0.0, 1.0]))

    def test_residuals_separate_covered_from_uncovered_activations(self, acgt_onehot):
        """Direct residuals: a ReLU model closes to float precision; the custom GELU does not."""
        from regrex.interpretation.tangermeme.wrappers import TangermemeWrapper

        residuals = {}
        for name, activation in (("relu", torch.nn.ReLU()), ("gelu", _EnformerStyleGELU())):
            torch.manual_seed(0)
            model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=3).eval()
            model.activation = activation
            attributions = deep_lift_shap(
                model, acgt_onehot, target=1, n_shuffles=N_SHUFFLES, random_state=0, device="cpu", completeness="off"
            )
            # Rebuild the exact references deep_lift_shap used (same seed and shuffles).
            from regrex.interpretation.utils import make_baselines
            from regrex.utils.sequence_encoding import one_hot_to_indices

            integer = torch.from_numpy(one_hot_to_indices(acgt_onehot.transpose(1, 2))).long()
            references = torch.stack(
                [make_baselines(integer[b], "dinucleotide_shuffle", N_SHUFFLES, seed=b) for b in range(2)]
            ).permute(0, 1, 3, 2)
            wrapped = TangermemeWrapper(model, None, sum_bins=True)
            residuals[name] = completeness_residuals(
                wrapped, acgt_onehot, references, attributions, target=1, args=None, batch_size=8, device="cpu"
            )

        assert residuals["relu"].shape == (2,)
        assert float(residuals["relu"].max()) < 1e-4
        assert float(residuals["gelu"].max()) > float(residuals["relu"].max())

    def test_completeness_off_skips_the_extra_forward_passes(self, acgt_onehot):
        from tests.interpretation.tangermeme.conftest import RecordingConvModel

        rows = {}
        for mode in ("report", "off"):
            torch.manual_seed(0)
            model = RecordingConvModel(seq_len=SEQ_LEN, num_tracks=3).eval()
            deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu", completeness=mode)
            rows[mode] = sum(x.shape[0] for x in model.seen_inputs)
        assert rows["off"] < rows["report"]

    def test_unknown_completeness_mode_is_rejected(self, recording_conv_model, acgt_onehot):
        with pytest.raises(ValueError, match="completeness must be one of"):
            deep_lift_shap(recording_conv_model, acgt_onehot, target=0, device="cpu", completeness="maybe")
        assert not recording_conv_model.seen_inputs


class TestReferenceMemory:
    """References are built per chunk sized by batch_size, with identical results to one pass."""

    @pytest.mark.parametrize(
        ("batch_size", "n_shuffles", "expected"), [(32, 20, 2), (1, 20, 1), (40, 20, 2), (41, 20, 3)]
    )
    def test_sequences_per_chunk(self, batch_size, n_shuffles, expected):
        assert sequences_per_chunk(batch_size, n_shuffles) == expected

    def test_chunked_runs_match_a_single_pass_and_bound_references(self, masked_pair, monkeypatch):
        """Three sequences with masks and padding, explained in chunks of one, equal the one-chunk result."""
        from regrex.data.inputs.sequence_data import SequenceData
        from regrex.utils.sequence_encoding import indices_to_seq

        # Two masked full-length sequences plus a padded one, so masks and codes are both sliced per chunk.
        padded = SequenceData([indices_to_seq(masked_pair.indices[0, :40].numpy())], input_length=SEQ_LEN)
        X = torch.cat([masked_pair.X, padded.one_hot.permute(0, 2, 1)])
        content_mask = torch.cat([masked_pair.content_mask, padded.content_mask])

        seen_chunks: list[int] = []
        real = attribution_module._tangermeme_deep_lift_shap

        def _spy(*args, **kwargs):
            seen_chunks.append(kwargs["references"].shape[0])
            return real(*args, **kwargs)

        monkeypatch.setattr(attribution_module, "_tangermeme_deep_lift_shap", _spy)

        def _run(batch_size):
            torch.manual_seed(0)
            model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=3).eval()
            return deep_lift_shap(
                model,
                X,
                target=0,
                n_shuffles=2,
                batch_size=batch_size,
                random_state=0,
                device="cpu",
                content_mask=content_mask,
            )

        one_pass = _run(batch_size=6)  # 3 sequences x 2 shuffles: everything in one chunk
        assert seen_chunks == [3]
        seen_chunks.clear()
        chunked = _run(batch_size=2)  # one sequence per chunk
        assert seen_chunks == [1, 1, 1], "references must be materialised per chunk of ceil(batch_size / n_shuffles)"

        torch.testing.assert_close(chunked, one_pass)
        assert torch.all(chunked[2][:, ~padded.content_mask[0]] == 0)
        assert chunked.abs().sum() > 0


class _UnnamedBatchNormModel(ConvScalarModel):
    """ConvScalarModel with BatchNorm after the convolution and, unless ``named``, no track names."""

    def __init__(self, seq_len: int, num_tracks: int = 3, *, named: bool = False) -> None:
        super().__init__(seq_len=seq_len, num_tracks=num_tracks)
        self.norm = torch.nn.BatchNorm1d(self.conv.out_channels)
        if not named:
            self._target_names = []

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        h = self.activation(self.norm(self.conv(x.transpose(1, 2))))
        return self.head(self.pool(h).squeeze(-1)).unsqueeze(1)


class TestModelMode:
    """Attribution evaluates the model; it must not train BatchNorm or flip the caller's mode on the way."""

    def test_unnamed_track_probe_does_not_update_batch_norm_of_a_training_model(self, acgt_onehot):
        torch.manual_seed(0)
        model = _UnnamedBatchNormModel(seq_len=SEQ_LEN).train()
        before = model.norm.running_mean.clone()

        deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")

        torch.testing.assert_close(model.norm.running_mean, before)

    @staticmethod
    def _partially_frozen(model: torch.nn.Module) -> dict[str, bool]:
        """Freeze conv and norm, keep the head trainable, and return the per-module modes that layout sets."""
        from regrex.training.freezing import set_train_modes

        for parameter in [*model.conv.parameters(), *model.norm.parameters()]:
            parameter.requires_grad_(False)
        set_train_modes(model)
        modes = {name: module.training for name, module in model.named_modules()}
        assert model.training and model.head.training and not model.norm.training, "not a mixed layout"
        return modes

    def test_deep_lift_shap_keeps_the_module_modes_of_a_partially_frozen_model(self, acgt_onehot):
        """Restoring only the root flag would put frozen BatchNorm back into training mode."""
        torch.manual_seed(0)
        model = _UnnamedBatchNormModel(seq_len=SEQ_LEN)  # unnamed: the probe runs too
        before = self._partially_frozen(model)

        deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")

        assert {name: module.training for name, module in model.named_modules()} == before

    def test_marginalize_keeps_the_module_modes_of_a_partially_frozen_model(self, acgt_onehot):
        from regrex.interpretation import marginalize

        torch.manual_seed(0)
        model = _UnnamedBatchNormModel(seq_len=SEQ_LEN, named=True)
        before = self._partially_frozen(model)

        marginalize(model, acgt_onehot, motif="ACGT", device="cpu")

        assert {name: module.training for name, module in model.named_modules()} == before


class _TwoPoolModel(ConvScalarModel):
    """conv → max-pool → ReLU → max-pool → mean → head, with the two pools one module or two."""

    def __init__(self, seq_len: int, *, shared: bool) -> None:
        super().__init__(seq_len=seq_len, num_tracks=3)
        self.pool_a = torch.nn.MaxPool1d(2)
        self.pool_b = self.pool_a if shared else torch.nn.MaxPool1d(2)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pool_a(self.conv(x.transpose(1, 2)))
        h = self.pool_b(self.activation(h))
        return self.head(h.mean(dim=-1)).unsqueeze(1)


class _TwoActivationModel(ConvScalarModel):
    """conv → ReLU → conv → ReLU → mean → head, with the two ReLU calls one module or two.

    ``reuse_for_batches`` makes the choice depend on the input: two modules for one row, one for a batch.
    """

    def __init__(self, seq_len: int, *, reused: bool, reuse_for_batches: bool = False) -> None:
        super().__init__(seq_len=seq_len, num_tracks=3)
        self.second_conv = torch.nn.Conv1d(8, 8, kernel_size=3, padding=1)
        self.reuse_for_batches = reuse_for_batches  # one row keeps two ReLUs, a batch reuses the first
        if not reused:
            self.second_activation = torch.nn.ReLU()

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        second_activation = getattr(self, "second_activation", self.activation)
        if self.reuse_for_batches and x.shape[0] > 1:
            second_activation = self.activation
        h = self.activation(self.conv(x.transpose(1, 2)))
        h = second_activation(self.second_conv(h))
        return self.head(h.mean(dim=-1)).unsqueeze(1)


class TestSeed:
    def test_seed_drawn_for_random_state_none_is_logged_and_reproduces_the_run(
        self, recording_conv_model, acgt_onehot, caplog
    ):
        with caplog.at_level("INFO", logger="regrex.interpretation.tangermeme.attribution"):
            unseeded = deep_lift_shap(recording_conv_model, acgt_onehot, target=0, n_shuffles=4, device="cpu")

        drawn = [
            re.fullmatch(r"random_state=None was chosen, using seed (\d+)\.", r.getMessage()) for r in caplog.records
        ]
        seeds = [int(match.group(1)) for match in drawn if match]
        assert len(seeds) == 1, "the drawn seed must be logged once"
        reseeded = deep_lift_shap(
            recording_conv_model, acgt_onehot, target=0, n_shuffles=4, random_state=seeds[0], device="cpu"
        )
        torch.testing.assert_close(reseeded, unseeded)

    def test_a_given_random_state_is_not_reported_as_drawn(self, recording_conv_model, acgt_onehot, caplog):
        with caplog.at_level("INFO", logger="regrex.interpretation.tangermeme.attribution"):
            deep_lift_shap(recording_conv_model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")
        assert not any("random_state=None" in r.getMessage() for r in caplog.records)


class _DeviceRecordingModel(ConvScalarModel):
    """ConvScalarModel that records the device of every batch it evaluates."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.seen_devices: list[str] = []

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        self.seen_devices.append(x.device.type)
        return super()._forward_impl(x)


class TestDevice:
    def test_validation_forwards_run_on_the_requested_device(self, acgt_onehot: torch.Tensor):
        """Runs without a GPU: torch's data-free ``meta`` device stands in for a device that is not the CPU.

        tangermeme cannot score on ``meta``, so the run is stopped where tangermeme takes over;
        every forward before that point is one of the adapter's own validation forwards. The
        model names no tracks, so the target is validated with a forward pass.
        """

        class _ReachedTangermeme(Exception):
            pass

        def stop(**_kwargs):
            raise _ReachedTangermeme

        torch.manual_seed(0)
        model = _DeviceRecordingModel(seq_len=SEQ_LEN, num_tracks=3).eval()
        model._target_names = []

        with patch.object(attribution_module, "_tangermeme_deep_lift_shap", stop), pytest.raises(_ReachedTangermeme):
            deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="meta")

        assert model.seen_devices, "no validation forward ran"
        assert set(model.seen_devices) == {"meta"}

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
    def test_cpu_model_is_never_run_on_the_cpu_when_cuda_is_requested(self, acgt_onehot: torch.Tensor):
        """The validation probes run after the move to the requested device, not before it."""
        torch.manual_seed(0)
        model = _DeviceRecordingModel(seq_len=SEQ_LEN, num_tracks=3).eval()

        deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cuda")

        assert model.seen_devices, "the model was never evaluated"
        assert set(model.seen_devices) == {"cuda"}


class TestSharedModules:
    """One stateless module registered twice, as Borzoi's trunk max-pool is, must not corrupt the per-module hooks."""

    def test_shared_pool_matches_separate_pools_and_is_restored(self, acgt_onehot):
        torch.manual_seed(0)
        shared = _TwoPoolModel(SEQ_LEN, shared=True).eval()
        separate = _TwoPoolModel(SEQ_LEN, shared=False).eval()
        separate.load_state_dict(shared.state_dict())

        expected = deep_lift_shap(separate, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")
        attributions = deep_lift_shap(shared, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")

        torch.testing.assert_close(attributions, expected)
        assert expected.abs().sum() > 0
        assert shared.pool_b is shared.pool_a, "the caller's module graph was not restored"

    def test_runs_on_borzoi_whose_trunk_reuses_one_max_pool(self):
        """borzoi-pytorch registers one MaxPool1d in ``res_tower``, ``unet1`` and the trunk."""
        from regrex.models.borzoi import create_borzoi

        torch.manual_seed(0)
        input_length = 8192  # 256 bins at 32 bp; the crop keeps the central 7
        model = create_borzoi(["a", "b"], input_length=input_length, output_bins=7, dim=32, depth=1, heads=1).eval()
        indices = torch.randint(0, NUM_BASES, (1, input_length), generator=torch.Generator().manual_seed(0))
        X = indices_to_onehot(indices).permute(0, 2, 1).contiguous()

        attributions = deep_lift_shap(model, X, target=0, n_shuffles=2, random_state=0, device="cpu")

        assert attributions.shape == X.shape
        assert torch.isfinite(attributions).all()
        assert attributions.abs().sum() > 0

    def test_one_activation_called_twice_is_rejected_before_scores_are_returned(self, acgt_onehot):
        """One registration called twice keeps one activation pair, so its scores would be wrong.

        The same weights, inputs and references through two distinct ReLUs give the scores the
        reused model would have to match; the adapter rejects it instead and names the module.
        """
        torch.manual_seed(0)
        reused = _TwoActivationModel(SEQ_LEN, reused=True).eval()
        distinct = _TwoActivationModel(SEQ_LEN, reused=False).eval()
        distinct.load_state_dict(reused.state_dict())
        with torch.no_grad():
            torch.testing.assert_close(reused(acgt_onehot), distinct(acgt_onehot))

        expected = deep_lift_shap(distinct, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")
        assert expected.abs().sum() > 0

        with pytest.raises(ValueError, match="activation ran a second time"):
            deep_lift_shap(reused, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")

    def test_activation_reused_only_for_a_batch_is_rejected_in_the_scored_forward(self, acgt_onehot):
        """Reuse that depends on the batch size is caught in the forward passes that are scored.

        The model keeps two ReLUs for a single row and reuses one for a batch, so a one-row
        forward does not show the reuse; tangermeme always scores the row with its references,
        a batch. Predictions do not depend on which ReLU runs, the scores would.
        """
        torch.manual_seed(0)
        conditional = _TwoActivationModel(SEQ_LEN, reused=False, reuse_for_batches=True).eval()
        distinct = _TwoActivationModel(SEQ_LEN, reused=False).eval()
        distinct.load_state_dict(conditional.state_dict())
        batch = acgt_onehot.repeat(2, 1, 1)
        with torch.no_grad():
            torch.testing.assert_close(conditional(acgt_onehot), distinct(acgt_onehot))
            torch.testing.assert_close(conditional(batch), distinct(batch))
        hooks_before = _module_state(conditional)

        with pytest.raises(ValueError, match="activation ran a second time"):
            deep_lift_shap(conditional, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")

        assert _module_state(conditional) == hooks_before, "the counting hooks outlived the run"

    def test_separate_activations_are_accepted_across_several_forward_passes(self, acgt_onehot):
        """Calls are counted per forward pass: one call in each of many passes is not reuse."""
        torch.manual_seed(0)
        model = _TwoActivationModel(SEQ_LEN, reused=False).eval()
        X = acgt_onehot.repeat(3, 1, 1)

        attributions = deep_lift_shap(model, X, target=0, n_shuffles=2, batch_size=2, random_state=0, device="cpu")

        assert attributions.shape == X.shape
        assert attributions.abs().sum() > 0


class _FailsUnderGrad(torch.nn.Module):
    """Identity that raises once gradients are enabled, i.e. inside tangermeme's attribution pass."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            raise RuntimeError("model failed during attribution")
        return x


class _OptionallyFailingModel(ConvScalarModel):
    def __init__(self, seq_len: int, *, fails: bool) -> None:
        super().__init__(seq_len=seq_len, num_tracks=3)
        self.gate = _FailsUnderGrad() if fails else torch.nn.Identity()

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        return super()._forward_impl(self.gate(x))


def _module_state(model: torch.nn.Module) -> dict[str, tuple[frozenset[str], int, int, int]]:
    """Per module: its instance attribute names and how many forward, pre-forward and backward hooks it holds."""
    return {
        name: (
            frozenset(vars(module)),
            len(module._forward_hooks),
            len(module._forward_pre_hooks),
            len(module._backward_hooks),
        )
        for name, module in model.named_modules()
    }


class TestCallerState:
    """tangermeme tracks its hooks in ``module.handles`` and saves activations on the modules it hooks.

    Neither may touch what the caller keeps on the model: a caller's own ``handles`` and the
    hooks behind them survive, and no saved activation outlives the call.
    """

    @pytest.mark.parametrize("fails", [False, True], ids=["success", "failure"])
    def test_caller_hooks_survive_and_no_activations_are_left(self, acgt_onehot, fails):
        torch.manual_seed(0)
        model = _OptionallyFailingModel(SEQ_LEN, fails=fails).eval()
        fired: list[tuple[int, ...]] = []
        # The caller keeps its own hook handles under the attribute name tangermeme also uses,
        # on the root and on the activation tangermeme hooks.
        model.handles = [model.activation.register_forward_hook(lambda _m, _i, out: fired.append(tuple(out.shape)))]
        model.activation.handles = list(model.handles)
        caller_handles, activation_handles = model.handles, model.activation.handles
        before = _module_state(model)

        def run() -> torch.Tensor:
            return deep_lift_shap(model, acgt_onehot, target=0, n_shuffles=2, random_state=0, device="cpu")

        if fails:
            with pytest.raises(RuntimeError, match="model failed during attribution"):
                run()
        else:
            assert run().abs().sum() > 0

        assert _module_state(model) == before, "attribution left hooks or saved activations on the model"
        assert model.handles is caller_handles and model.activation.handles is activation_handles
        fired.clear()
        with torch.no_grad():
            model(acgt_onehot)
        assert fired == [(acgt_onehot.shape[0], 8, SEQ_LEN)], "the caller's forward hook no longer fires"

    def test_model_can_read_its_own_input_and_output_attributes_during_attribution(self, acgt_onehot):
        """tangermeme writes ``input`` and ``output`` only on the modules it hooks; elsewhere they are the model's."""

        class _ScaledModel(ConvScalarModel):
            def __init__(self, *args, **kwargs) -> None:
                super().__init__(*args, **kwargs)
                self.input = 1.0  # plain attributes the forward pass reads, under tangermeme's names
                self.output = 2.0

            def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
                return super()._forward_impl(x * self.input) * self.output

        torch.manual_seed(0)
        model = _ScaledModel(seq_len=SEQ_LEN, num_tracks=3).eval()
        torch.manual_seed(0)
        unscaled = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=3).eval()
        kwargs = {"target": 0, "n_shuffles": 2, "random_state": 0, "device": "cpu"}

        attributions = deep_lift_shap(model, acgt_onehot, **kwargs)

        torch.testing.assert_close(attributions, 2.0 * deep_lift_shap(unscaled, acgt_onehot, **kwargs))
        assert (model.input, model.output) == (1.0, 2.0)
