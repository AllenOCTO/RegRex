"""Correctness of attribution scores against slow reference implementations."""

import pytest
import torch

from regrex.data.sequence_data import SequenceData
from regrex.interpretation import (
    center_ism,
    contribution_scores,
    in_silico_mutagenesis,
    integrated_gradients,
    integrated_gradients_with_residual,
    observed_scores,
    saliency_map,
)
from regrex.interpretation.utils import concrete_base_mask, make_baselines, reduce_output
from regrex.utils.sequence_encoding import NUM_BASES, PADDING_INDEX, indices_to_onehot, indices_to_seq
from tests.interpretation.conftest import ConvScalarModel

SEQ_LEN = 64
NUM_TRACKS = 3


@pytest.fixture()
def conv_model():
    torch.manual_seed(0)
    model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
    model.eval()
    return model


@pytest.fixture()
def padded_sequences(conv_model):
    """Two sequences with an interior N; the shorter one is centre-padded."""
    generator = torch.Generator().manual_seed(1)
    raw = torch.randint(0, NUM_BASES, (2, SEQ_LEN), generator=generator)
    first = indices_to_seq(raw[0].numpy())
    second = indices_to_seq(raw[1, :48].numpy())
    first = first[:20] + "N" + first[21:]
    return SequenceData.from_model([first, second], model=conv_model)


class _SumModel(ConvScalarModel):
    """f(x) = sum of the one-hot input; autograd returns an expanded gradient of ones."""

    def _forward_impl(self, x):
        return x.sum(dim=(1, 2)).reshape(-1, 1, 1)


class _ReturningPathModel(ConvScalarModel):
    """f = t^2 (1 - t), t the input's one-hot mass fraction: equal at the zero baseline and the input."""

    def _forward_impl(self, x):
        t = x.sum(dim=(1, 2)) / x.shape[1]
        return (t**2 * (1 - t)).reshape(-1, 1, 1)


def _target(model, onehot, target):
    return reduce_output(model.forward_onehot(onehot), target)


def _slow_raw_ig(model, onehot, references, target, num_steps):
    """Per-reference, per-step trapezoid IG; returns mean raw (x - r) * g, shape (L, 4)."""
    raw = torch.zeros_like(onehot)
    for reference in references:
        grads = []
        for alpha in torch.linspace(0, 1, num_steps + 1):
            point = (reference + alpha * (onehot - reference)).unsqueeze(0).requires_grad_(True)
            (grad,) = torch.autograd.grad(_target(model, point, target).sum(), point)
            grads.append(grad[0])
        grads = torch.stack(grads)
        integrated = ((grads[:-1] + grads[1:]) / 2).mean(dim=0)
        raw += integrated * (onehot - reference)
    return raw / len(references)


class TestReferences:
    @pytest.mark.parametrize("baseline_type", ["zeros", "shuffle", "dinucleotide_shuffle"])
    def test_fixed_positions_equal_input(self, padded_sequences, baseline_type):
        integer_encoded = padded_sequences.integer_encoded[1]
        integer_encoded[30] = 4  # an interior N as well as the padding flanks
        references = make_baselines(integer_encoded, baseline_type, num_baselines=4, seed=0)
        fixed = ~concrete_base_mask(integer_encoded)
        onehot = indices_to_onehot(integer_encoded).float()
        assert fixed.sum() > 1
        torch.testing.assert_close(references[:, fixed], onehot[fixed].expand(len(references), -1, -1))

    def test_shuffles_preserve_composition(self, padded_sequences):
        integer_encoded = padded_sequences.integer_encoded[0]
        concrete = concrete_base_mask(integer_encoded)
        counts = indices_to_onehot(integer_encoded).float()[concrete].sum(dim=0)
        for baseline_type in ("shuffle", "dinucleotide_shuffle"):
            references = make_baselines(integer_encoded, baseline_type, num_baselines=3, seed=0)
            torch.testing.assert_close(references[:, concrete].sum(dim=1), counts.expand(3, -1))
            assert not torch.equal(references[0], indices_to_onehot(integer_encoded).float())

    def test_dinucleotide_shuffle_preserves_dinucleotides(self):
        integer_encoded = torch.randint(0, NUM_BASES, (200,), generator=torch.Generator().manual_seed(2))
        references = make_baselines(integer_encoded, "dinucleotide_shuffle", num_baselines=2, seed=0)

        def dinucleotides(seq):
            return torch.bincount(seq[:-1] * NUM_BASES + seq[1:], minlength=NUM_BASES**2)

        for reference in references:
            assert torch.equal(dinucleotides(reference.argmax(dim=-1)), dinucleotides(integer_encoded))

    def test_seeded(self, padded_sequences):
        integer_encoded = padded_sequences.integer_encoded[0]
        first = make_baselines(integer_encoded, "dinucleotide_shuffle", 3, seed=5)
        torch.testing.assert_close(first, make_baselines(integer_encoded, "dinucleotide_shuffle", 3, seed=5))
        assert not torch.equal(first, make_baselines(integer_encoded, "dinucleotide_shuffle", 3, seed=6))

    def test_unknown_baseline_type_raises(self, padded_sequences):
        with pytest.raises(ValueError, match="Unknown baseline type"):
            make_baselines(padded_sequences.integer_encoded[0], "random")


class TestIntegratedGradients:
    @pytest.mark.parametrize("baseline_type", ["zeros", "dinucleotide_shuffle"])
    def test_observed_scores_equal_slow_raw_ig_per_position(self, conv_model, padded_sequences, baseline_type):
        """Batched projected IG keeps each position's raw IG sum on the observed base."""
        num_steps, num_baselines, seed = 8, 3, 7
        scores = integrated_gradients(
            conv_model,
            padded_sequences,
            target_idx=[0, 2],
            baseline_type=baseline_type,
            num_baselines=num_baselines,
            num_steps=num_steps,
            batch_size=5,
            seed=seed,
        )
        observed = observed_scores(scores, padded_sequences.integer_encoded)
        for row in range(len(padded_sequences)):
            integer_encoded = padded_sequences.integer_encoded[row]
            onehot = indices_to_onehot(integer_encoded).float()
            references = make_baselines(integer_encoded, baseline_type, num_baselines, seed + row)
            for ci, target in enumerate([0, 2]):
                raw = _slow_raw_ig(conv_model, onehot, references, target, num_steps)
                torch.testing.assert_close(observed[row, ci].sum(dim=-1), raw.sum(dim=-1), atol=1e-5, rtol=1e-4)

    def test_fixed_positions_score_zero(self, conv_model, padded_sequences):
        scores = integrated_gradients(conv_model, padded_sequences, target_idx=0, num_baselines=2, num_steps=4)
        fixed = ~concrete_base_mask(padded_sequences.integer_encoded)
        assert (padded_sequences.integer_encoded == PADDING_INDEX).any()
        assert scores[:, 0][fixed].abs().sum() == 0

    def test_completeness_residual(self, conv_model, padded_sequences):
        """Residual = sum(observed) - (f(x) - mean f(r)), and shrinks with more steps."""
        kwargs = {"target_idx": [0, 1], "num_baselines": 3, "seed": 3}
        coarse_scores, coarse = integrated_gradients_with_residual(conv_model, padded_sequences, num_steps=2, **kwargs)
        fine_scores, fine = integrated_gradients_with_residual(conv_model, padded_sequences, num_steps=64, **kwargs)
        with torch.no_grad():
            for row in range(len(padded_sequences)):
                integer_encoded = padded_sequences.integer_encoded[row]
                references = make_baselines(integer_encoded, "dinucleotide_shuffle", 3, 3 + row)
                onehot = indices_to_onehot(integer_encoded).float().unsqueeze(0)
                for ci in range(2):
                    delta = _target(conv_model, onehot, ci) - _target(conv_model, references, ci).mean()
                    total = observed_scores(fine_scores, padded_sequences.integer_encoded)[row, ci].sum()
                    torch.testing.assert_close(fine[row, ci], (total - delta)[0], atol=1e-5, rtol=1e-4)
        assert fine.abs().max() < coarse.abs().max()
        assert fine.abs().max() < 1e-3

    def test_warns_when_steps_are_too_coarse(self, conv_model, padded_sequences, caplog):
        kwargs = {"target_idx": [0, 1], "num_baselines": 3, "seed": 3}
        integrated_gradients_with_residual(conv_model, padded_sequences, num_steps=64, **kwargs)
        assert "increase num_steps" not in caplog.text
        integrated_gradients_with_residual(conv_model, padded_sequences, num_steps=1, **kwargs)
        assert "increase num_steps" in caplog.text

    def test_warns_when_the_error_has_no_prediction_change(self, caplog):
        model = _ReturningPathModel(seq_len=SEQ_LEN, num_tracks=1)
        sequences = SequenceData.from_model(["ACGT" * (SEQ_LEN // 4)], model=model)
        _, residual = integrated_gradients_with_residual(
            model, sequences, target_idx=0, baseline_type="zeros", num_steps=1
        )
        # Trapezoid over one interval: (f'(0) + f'(1)) / 2 = (0 - 1) / 2, while f(x) - f(0) = 0.
        torch.testing.assert_close(residual, torch.tensor([[-0.5]]))
        assert "increase num_steps" in caplog.text

    def test_batch_size_does_not_change_scores(self, conv_model, padded_sequences):
        kwargs = {"target_idx": [0, 1], "num_baselines": 3, "num_steps": 4}
        small = integrated_gradients(conv_model, padded_sequences, batch_size=1, **kwargs)
        large = integrated_gradients(conv_model, padded_sequences, batch_size=64, **kwargs)
        torch.testing.assert_close(small, large)

    def test_restores_training_mode(self, conv_model, padded_sequences):
        conv_model.train()
        integrated_gradients(conv_model, padded_sequences, target_idx=0, num_baselines=1, num_steps=2)
        assert conv_model.training


class TestSaliency:
    def test_observed_scores_are_gradient_times_input(self, conv_model, padded_sequences):
        scores = saliency_map(conv_model, padded_sequences, target_idx=1)
        onehot = padded_sequences.one_hot.requires_grad_(True)
        (grad,) = torch.autograd.grad(_target(conv_model, onehot, 1).sum(), onehot)
        concrete = concrete_base_mask(padded_sequences.integer_encoded)
        expected = grad * onehot.detach() * concrete[..., None]
        torch.testing.assert_close(observed_scores(scores, padded_sequences.integer_encoded)[:, 0], expected)
        assert scores[:, 0][~concrete].abs().sum() == 0

    def test_masks_fixed_positions_without_touching_shared_gradients(self, padded_sequences):
        scores = saliency_map(_SumModel(seq_len=SEQ_LEN, num_tracks=1), padded_sequences, target_idx=0)[:, 0]
        concrete = concrete_base_mask(padded_sequences.integer_encoded)
        assert torch.all(scores[concrete] == 1)
        assert torch.all(scores[~concrete] == 0)


class TestISM:
    def test_matches_brute_force(self, conv_model, padded_sequences):
        scores = in_silico_mutagenesis(conv_model, padded_sequences, target_idx=[0, 2], batch_size=7)
        with torch.no_grad():
            for row in range(len(padded_sequences)):
                integer_encoded = padded_sequences.integer_encoded[row]
                wild_type = _target_and_all(conv_model, integer_encoded)
                for pos in range(SEQ_LEN):
                    for base in range(NUM_BASES):
                        expected = torch.zeros(2)
                        if 0 <= integer_encoded[pos] < NUM_BASES and base != integer_encoded[pos]:
                            mutant = integer_encoded.clone()
                            mutant[pos] = base
                            expected = _target_and_all(conv_model, mutant) - wild_type
                        torch.testing.assert_close(scores[row, :, pos, base], expected, atol=1e-6, rtol=1e-5)

    def test_window_only_mutates_inside(self, conv_model, padded_sequences):
        full = in_silico_mutagenesis(conv_model, padded_sequences, target_idx=0)
        window = in_silico_mutagenesis(conv_model, padded_sequences, target_idx=0, positions=(10, 30))
        torch.testing.assert_close(window[..., 10:30, :], full[..., 10:30, :])
        assert window[..., :10, :].abs().sum() == 0
        assert window[..., 30:, :].abs().sum() == 0

    @pytest.mark.parametrize("positions", [(5, 5), (-1, 3), (0, SEQ_LEN + 1)])
    def test_invalid_window_raises(self, conv_model, padded_sequences, positions):
        with pytest.raises(ValueError, match="positions"):
            in_silico_mutagenesis(conv_model, padded_sequences, target_idx=0, positions=positions)

    def test_center_ism_keeps_base_differences(self, conv_model, padded_sequences):
        deltas = in_silico_mutagenesis(conv_model, padded_sequences, target_idx=0)
        centred = center_ism(deltas)
        torch.testing.assert_close(centred.sum(dim=-1), torch.zeros(centred.shape[:-1]), atol=1e-6, rtol=0)
        torch.testing.assert_close(centred[..., 1] - centred[..., 0], deltas[..., 1] - deltas[..., 0])

    def test_dispatcher_logo_is_not_empty(self, conv_model, padded_sequences):
        """Raw deltas are zero at the observed base; the dispatcher centres them for logos."""
        scores, _ = contribution_scores(conv_model, padded_sequences, target_idx=0, method="mutagenesis")
        assert observed_scores(scores, padded_sequences.integer_encoded).abs().sum() > 0


def _target_and_all(model, integer_encoded):
    """Targets 0 and 2 for one integer-encoded sequence, shape (2,)."""
    onehot = indices_to_onehot(integer_encoded).float().unsqueeze(0)
    return torch.stack([_target(model, onehot, 0)[0], _target(model, onehot, 2)[0]])


class TestOutputBins:
    """A bin window explains only those bins of a profile output."""

    class _Profile(ConvScalarModel):
        output_bins = 4  # type: ignore[assignment]

        def _forward_impl(self, x):
            hidden = self.activation(self.conv(x.transpose(1, 2)))  # (B, filters, L)
            pooled = torch.nn.functional.adaptive_avg_pool1d(hidden, 4).transpose(1, 2)  # (B, 4, filters)
            return self.head(pooled)  # (B, 4, C)

    def test_bins_match_a_sliced_model(self, padded_sequences):
        torch.manual_seed(0)
        model = self._Profile(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS).eval()
        windowed = saliency_map(model, padded_sequences, target_idx=1, bins=(1, 3))
        onehot = padded_sequences.one_hot.requires_grad_(True)
        (grad,) = torch.autograd.grad(model.forward_onehot(onehot)[:, 1:3, 1].sum(), onehot)
        grad[~concrete_base_mask(padded_sequences.integer_encoded)] = 0
        torch.testing.assert_close(windowed[:, 0], grad)
        ism = in_silico_mutagenesis(model, padded_sequences, target_idx=1, bins=(1, 3))
        assert not torch.equal(ism, in_silico_mutagenesis(model, padded_sequences, target_idx=1))

    def test_invalid_bins_raise(self, conv_model, padded_sequences):
        with pytest.raises(ValueError, match="bins must satisfy"):
            saliency_map(conv_model, padded_sequences, target_idx=0, bins=(0, 2))
