"""Tests for attribution / contribution-score methods."""

import pytest
import torch

from regrex.data.inputs.sequence_data import SequenceData
from regrex.interpretation import (
    contribution_scores,
    in_silico_mutagenesis,
    integrated_gradients,
    observed_scores,
    saliency_map,
)
from regrex.interpretation.gradient.attribution import select_tracks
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

    @pytest.mark.parametrize("baseline_type", ["shuffle", "dinucleotide_shuffle"])
    def test_shape_shuffled_baseline(self, linear_model, sequences, baseline_type):
        scores = integrated_gradients(
            linear_model,
            sequences,
            target_idx=0,
            baseline_type=baseline_type,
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
        kwargs = {"target_idx": 0, "num_baselines": 3, "num_steps": 3, "seed": 123}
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
        """For f(x) = sum(x) (all-ones weights), zero-reference IG scores every base 1.

        The gradient of a linear function is constant, so the path integral is 1 everywhere;
        with r = 0 the hypothetical score g_c - r.g is 1 and the observed scores are x.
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
        torch.testing.assert_close(scores[0, 0], torch.ones(SEQ_LEN, NUM_BASES))
        expected = seq.prepare_onehot().detach().cpu()  # (1, L, NUM_BASES)
        torch.testing.assert_close(observed_scores(scores, seq.integer_encoded)[0, 0], expected[0])

    def test_gap_handling_reaches_reference_construction(self, conv_model, monkeypatch):
        seq = SequenceData.from_model(
            ["ACGTTGCAAGNTCCAGTACGGATNNACTGGCATGCAAGTCCAGTAACGTTGCAAGCTACGGATCC"], model=conv_model
        )
        calls = _spy_make_baselines(monkeypatch)
        kwargs = {"target_idx": 0, "num_baselines": 3, "num_steps": 2, "seed": 4}
        segment = integrated_gradients(conv_model, seq, **kwargs)
        join = integrated_gradients(conv_model, seq, gap_handling="join", **kwargs)
        assert [call["gap_handling"] for call in calls] == ["segment", "join"]
        assert not torch.equal(segment, join)  # different references on this gapped sequence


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

    def test_n_position_is_not_mutated(self, conv_model):
        """N is held fixed: none of its four entries is evaluated."""
        centre = SEQ_LEN // 2
        seq_str = "A" * centre + "N" + "A" * (SEQ_LEN - centre - 1)
        seq = SequenceData.from_model(seq_str, model=conv_model)
        scores = in_silico_mutagenesis(conv_model, seq, target_idx=0)
        assert scores[0, 0, centre].abs().sum() == 0
        assert scores[0, 0, centre - 1, 1:].abs().min() > 0


# ── contribution_scores dispatcher ───────────────────────────────────────


class TestContributionScores:
    @pytest.mark.parametrize(
        ("method", "extra"),
        [
            ("saliency", {}),
            ("integrated_gradients", {"num_steps": 3, "baseline_type": "zeros"}),
            ("integrated_gradients", {"num_steps": 3, "num_baselines": 2}),
            ("ism", {}),
        ],
    )
    def test_all_methods_return_correct_shape(self, conv_model, sequences, method, extra):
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
        with pytest.raises(ValueError, match="Unknown attribution method"):
            contribution_scores(conv_model, sequences, method="nonexistent")

    def test_empty_target_idx_means_combined(self, conv_model, sequences):
        scores, _ = contribution_scores(
            conv_model,
            sequences,
            target_idx=[],
            method="saliency",
        )
        # target_idx=[] → None → combined → C=1
        assert scores.shape[1] == 1

    def test_save_to_disk(self, conv_model, sequences, tmp_path):
        contribution_scores(
            conv_model,
            sequences,
            target_idx=0,
            method="saliency",
            output_dir=tmp_path,
        )
        files = list(tmp_path.iterdir())
        assert len(files) == 2  # contrib + oh
        assert any("contrib" in f.name for f in files)
        assert any("oh" in f.name for f in files)

    def test_out_of_range_target_idx_raises(self, conv_model, sequences):
        """target_idx beyond model track count should fail immediately."""
        with pytest.raises(IndexError, match="out of range"):
            contribution_scores(conv_model, sequences, target_idx=999, method="saliency")

    def test_string_target_idx_raises(self, conv_model, sequences):
        """Non-integer target_idx should fail with TypeError."""
        with pytest.raises(TypeError, match="integers"):
            contribution_scores(conv_model, sequences, target_idx=["a"], method="saliency")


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
        """target_idx=None sums tracks of the validated species head."""
        scores = saliency_map(multi_model, sequences, target_idx=None, species="human")
        assert scores.shape[0] == BATCH

    @pytest.mark.parametrize("species", [None, "zebrafish"])
    def test_combined_tracks_require_valid_species(self, multi_model, sequences, species):
        with pytest.raises(ValueError, match="species"):
            saliency_map(multi_model, sequences, target_idx=None, species=species)


class TestSelectTracks:
    @pytest.mark.parametrize(
        ("query", "expected"),
        [("track_1", [1]), ("all", [0, 1, 2]), ("TRACK_[02]", [0, 2])],
    )
    def test_selects_by_name_all_or_pattern(self, conv_model, query, expected):
        assert select_tracks(conv_model, query) == expected

    def test_uses_the_species_track_names(self):
        assert select_tracks(MultiSpeciesModel(), "all", species="mouse") == [0, 1, 2]

    @pytest.mark.parametrize("species", [None, "zebrafish"])
    @pytest.mark.parametrize("query", ["all", "track_0", "TRACK_.*"])
    def test_queries_require_a_valid_model_species(self, species, query):
        with pytest.raises(ValueError, match="species"):
            select_tracks(MultiSpeciesModel(), query, species=species)

    @pytest.mark.parametrize(("query", "message"), [("DNASE", "matches none"), ("track_[", "regular expression")])
    def test_unmatched_or_invalid_query_raises(self, conv_model, query, message):
        with pytest.raises(ValueError, match=message):
            select_tracks(conv_model, query)


# ── option forwarding ─────────────────────────────────────────────────────


def _spy_make_baselines(monkeypatch):
    """Record the keyword arguments of every real make_baselines call made by IG."""
    from regrex.interpretation.gradient import attribution

    calls = []
    real = attribution.make_baselines

    def spy(*args, **kwargs):
        calls.append({"seed": args[3], **kwargs})
        return real(*args, **kwargs)

    monkeypatch.setattr(attribution, "make_baselines", spy)
    return calls


@pytest.mark.parametrize(("override", "expected"), [(None, "segment"), ("join", "join")])
def test_configured_dispatcher_forwards_gap_handling(linear_model, sequences, monkeypatch, override, expected):
    """conf/method/contributions.yaml reaches make_baselines through the inference task."""
    from pathlib import Path

    from omegaconf import OmegaConf

    from regrex.inference_tasks.contributions import _compute_gradient

    cfg = OmegaConf.load(Path(__file__).parents[2] / "conf/method/contributions.yaml")
    cfg.algorithm, cfg.num_baselines, cfg.num_steps = "integrated_gradients", 2, 2
    if override is not None:
        cfg.gap_handling = override
    calls = _spy_make_baselines(monkeypatch)
    _compute_gradient(linear_model, sequences, 1, 0, cfg, None, seed=5)
    assert [(call["gap_handling"], call["seed"]) for call in calls] == [(expected, 6)]
