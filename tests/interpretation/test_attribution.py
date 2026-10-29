"""Tests for attribution / contribution-score methods."""

import pytest
import torch

from regrex.data.inputs.sequence_data import SequenceData
from regrex.interpretation import (
    contribution_scores,
    in_silico_mutagenesis,
    integrated_gradients,
    saliency_map,
)
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_seq
from tests.interpretation.conftest import ConvScalarModel, LinearScalarModel, MultiSpeciesModel

SEQ_LEN = 64
NUM_TRACKS = 3
BATCH = 2


@pytest.fixture()
def linear_model():
    m = LinearScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
    m.eval()
    return m


@pytest.fixture()
def conv_model():
    m = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
    m.eval()
    return m


@pytest.fixture()
def sequences(linear_model):
    """Random SequenceData (B sequences of length SEQ_LEN), bound to ``linear_model``."""
    raw = torch.randint(0, NUM_BASES, (BATCH, SEQ_LEN))
    seqs = [indices_to_seq(raw[i].numpy()) for i in range(BATCH)]
    return SequenceData.from_model(seqs, model=linear_model)


# ── saliency_map ──────────────────────────────────────────────────────────


class TestSaliencyMap:
    def test_shape_single_target(self, linear_model, sequences):
        scores = saliency_map(linear_model, sequences, target_idx=0)
        assert scores.shape == (BATCH, 1, SEQ_LEN, NUM_BASES)

    def test_shape_multiple_targets(self, linear_model, sequences):
        scores = saliency_map(linear_model, sequences, target_idx=[0, 2])
        assert scores.shape == (BATCH, 2, SEQ_LEN, NUM_BASES)

    def test_shape_all_targets(self, linear_model, sequences):
        scores = saliency_map(linear_model, sequences, target_idx=None)
        assert scores.shape == (BATCH, 1, SEQ_LEN, NUM_BASES)

    def test_nonzero_gradients(self, linear_model, sequences):
        """Linear model with ones-init should produce non-zero saliency."""
        scores = saliency_map(linear_model, sequences, target_idx=0)
        assert scores.abs().sum() > 0

    def test_deterministic(self, linear_model, sequences):
        s1 = saliency_map(linear_model, sequences, target_idx=0)
        s2 = saliency_map(linear_model, sequences, target_idx=0)
        torch.testing.assert_close(s1, s2)


# ── integrated_gradients ──────────────────────────────────────────────────


class TestIntegratedGradients:
    def test_shape_zeros_baseline(self, linear_model, sequences):
        scores = integrated_gradients(
            linear_model,
            sequences,
            target_idx=0,
            baseline_type="zeros",
            num_steps=5,
        )
        assert scores.shape == (BATCH, 1, SEQ_LEN, NUM_BASES)

    def test_shape_random_baseline(self, linear_model, sequences):
        scores = integrated_gradients(
            linear_model,
            sequences,
            target_idx=0,
            baseline_type="random",
            num_baselines=3,
            num_steps=5,
        )
        assert scores.shape == (BATCH, 1, SEQ_LEN, NUM_BASES)

    def test_nonzero(self, linear_model, sequences):
        scores = integrated_gradients(
            linear_model,
            sequences,
            target_idx=0,
            baseline_type="zeros",
            num_steps=5,
        )
        assert scores.abs().sum() > 0

    def test_multiple_targets(self, linear_model, sequences):
        scores = integrated_gradients(
            linear_model,
            sequences,
            target_idx=[0, 1],
            baseline_type="zeros",
            num_steps=3,
        )
        assert scores.shape == (BATCH, 2, SEQ_LEN, NUM_BASES)

    def test_reproducible_with_seed(self, linear_model, sequences):
        kwargs = {"target_idx": 0, "baseline_type": "random", "num_baselines": 3, "num_steps": 3, "seed": 123}
        s1 = integrated_gradients(linear_model, sequences, **kwargs)
        s2 = integrated_gradients(linear_model, sequences, **kwargs)
        torch.testing.assert_close(s1, s2)

    def test_microbatch_matches_full_path_batch(self, linear_model, sequences):
        kwargs = {
            "target_idx": 0,
            "baseline_type": "zeros",
            "num_steps": 5,
        }
        microbatched = integrated_gradients(linear_model, sequences, batch_size=1, **kwargs)
        full_batch = integrated_gradients(linear_model, sequences, batch_size=6, **kwargs)
        torch.testing.assert_close(microbatched, full_batch)

    def test_analytical_ig_on_linear_model(self, linear_model):
        """For f(x) = sum(x) (all-ones weights), standard IG with zero baseline equals x.

        The gradient of a linear function is constant, so the path integral
        ∫₀¹ ∇f(0 + α·x) dα = ∇f = 1 everywhere.
        IG = (x - 0) · 1 = x, i.e. the one-hot encoding.
        """
        seq_tensor = torch.randint(0, NUM_BASES, (1, SEQ_LEN))
        seq = SequenceData.from_model([indices_to_seq(seq_tensor[0].numpy())], model=linear_model)
        scores = integrated_gradients(
            linear_model,
            seq,
            target_idx=0,
            baseline_type="zeros",
            num_steps=50,
        )
        expected = seq.prepare_onehot().detach()  # (1, L, NUM_BASES)
        # scores shape: (1, 1, L, NUM_BASES)
        torch.testing.assert_close(scores[0, 0], expected[0], atol=1e-4, rtol=1e-4)


# ── in_silico_mutagenesis ────────────────────────────────────────────────


class TestISM:
    def test_shape_single_target(self, conv_model, sequences):
        scores = in_silico_mutagenesis(conv_model, sequences, target_idx=0)
        assert scores.shape == (BATCH, 1, SEQ_LEN, NUM_BASES)

    def test_shape_all_targets(self, conv_model, sequences):
        scores = in_silico_mutagenesis(conv_model, sequences, target_idx=None)
        assert scores.shape == (BATCH, 1, SEQ_LEN, NUM_BASES)

    def test_identity_mutation_is_zero(self, conv_model):
        """Mutating to the same base should give ~0 score at that position."""
        # Single A-only sequence
        seq = SequenceData.from_model("A" * SEQ_LEN, model=conv_model)
        scores = in_silico_mutagenesis(conv_model, seq, target_idx=0)
        # At every position, mutating A→A (base index 0) should yield ~0
        assert scores[0, 0, :, 0].abs().max() < 1e-5

    def test_multiple_targets(self, conv_model, sequences):
        scores = in_silico_mutagenesis(conv_model, sequences, target_idx=[0, 2])
        assert scores.shape == (BATCH, 2, SEQ_LEN, NUM_BASES)

    def test_n_position_evaluates_all_four_bases(self, conv_model):
        """At an N position the WT one-hot is all-zero, so every A/C/G/T
        mutation actually changes the input. None of the four entries
        should be left at zero by the identity-skip optimisation.
        """
        # Sequence with an N at the centre; flanks are A so the rest of
        # the input is unambiguous.
        centre = SEQ_LEN // 2
        seq_str = "A" * centre + "N" + "A" * (SEQ_LEN - centre - 1)
        seq = SequenceData.from_model(seq_str, model=conv_model)
        scores = in_silico_mutagenesis(conv_model, seq, target_idx=0)
        # All four mutations at the N position must have been evaluated
        # (i.e. none are still at the initial zero placeholder).
        assert scores[0, 0, centre].abs().sum() > 0
        for base in range(NUM_BASES):
            assert scores[0, 0, centre, base].abs().item() > 0, (
                f"mutation N\u2192{base} at the N position was incorrectly skipped"
            )


# ── contribution_scores dispatcher ───────────────────────────────────────


class TestContributionScores:
    @pytest.mark.parametrize(
        "method",
        [
            "saliency_map",
            "integrated_grad",
            "expected_integrated_grad",
            "mutagenesis",
        ],
    )
    def test_all_methods_return_correct_shape(self, conv_model, sequences, method):
        extra = {}
        if "integrated" in method:
            extra = {"num_steps": 3, "num_baselines": 2}
        scores, onehot = contribution_scores(
            conv_model,
            sequences,
            target_idx=0,
            method=method,
            **extra,
        )
        assert scores.shape == (BATCH, 1, SEQ_LEN, NUM_BASES)
        assert onehot.shape == (BATCH, SEQ_LEN, NUM_BASES)

    def test_invalid_method_raises(self, conv_model, sequences):
        with pytest.raises(ValueError, match="Unsupported method"):
            contribution_scores(conv_model, sequences, method="nonexistent")

    def test_empty_target_idx_means_combined(self, conv_model, sequences):
        scores, _ = contribution_scores(
            conv_model,
            sequences,
            target_idx=[],
            method="saliency_map",
        )
        # target_idx=[] → None → combined → C=1
        assert scores.shape[1] == 1

    def test_save_to_disk(self, conv_model, sequences, tmp_path):
        contribution_scores(
            conv_model,
            sequences,
            target_idx=0,
            method="saliency_map",
            output_dir=tmp_path,
        )
        files = list(tmp_path.iterdir())
        assert len(files) == 2  # contrib + oh
        assert any("contrib" in f.name for f in files)
        assert any("oh" in f.name for f in files)

    def test_out_of_range_target_idx_raises(self, conv_model, sequences):
        """target_idx beyond model track count should fail immediately."""
        with pytest.raises(IndexError, match="out of range"):
            contribution_scores(conv_model, sequences, target_idx=999, method="saliency_map")

    def test_string_target_idx_raises(self, conv_model, sequences):
        """Non-integer target_idx should fail with TypeError."""
        with pytest.raises(TypeError, match="integers"):
            contribution_scores(conv_model, sequences, target_idx=["a"], method="saliency_map")


class TestMultiSpeciesValidation:
    """Tests for multi-species target_idx validation."""

    @pytest.fixture()
    def multi_model(self):
        m = MultiSpeciesModel(seq_len=SEQ_LEN)
        m.eval()
        return m

    @pytest.fixture()
    def sequences(self, multi_model):
        raw = torch.randint(0, NUM_BASES, (BATCH, SEQ_LEN))
        seqs = [indices_to_seq(raw[i].numpy()) for i in range(BATCH)]
        return SequenceData.from_model(seqs, model=multi_model)

    def test_valid_human_track(self, multi_model, sequences):
        """Human head has 5 tracks, idx=4 should be valid."""
        scores = saliency_map(multi_model, sequences, target_idx=4, species="human")
        assert scores.shape == (BATCH, 1, SEQ_LEN, NUM_BASES)

    def test_valid_mouse_track(self, multi_model, sequences):
        """Mouse head has 3 tracks, idx=2 should be valid."""
        scores = saliency_map(multi_model, sequences, target_idx=2, species="mouse")
        assert scores.shape == (BATCH, 1, SEQ_LEN, NUM_BASES)

    def test_out_of_range_mouse_track_raises(self, multi_model, sequences):
        """Mouse has 3 tracks, idx=4 should fail."""
        with pytest.raises(IndexError, match="out of range"):
            saliency_map(multi_model, sequences, target_idx=4, species="mouse")

    def test_missing_species_raises(self, multi_model, sequences):
        """Multi-species model without species should raise ValueError."""
        with pytest.raises(ValueError, match="species must be specified"):
            saliency_map(multi_model, sequences, target_idx=0)

    def test_unknown_species_raises(self, multi_model, sequences):
        """Unknown species name should raise ValueError."""
        with pytest.raises(ValueError, match="not found in model"):
            saliency_map(multi_model, sequences, target_idx=0, species="zebrafish")

    def test_none_target_idx_with_species(self, multi_model, sequences):
        """target_idx=None should skip validation even for multi-species."""
        scores = saliency_map(multi_model, sequences, target_idx=None, species="human")
        assert scores.shape[0] == BATCH
