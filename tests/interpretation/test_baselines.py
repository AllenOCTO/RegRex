"""Shuffled IG baselines: valid composition and gap handling, not ensemble diversity."""

import logging
from collections import Counter

import pytest
import torch

from regrex.interpretation.utils import make_baselines
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot


@pytest.mark.parametrize("bases", [[], [0], [0, 1], [0, 1, 2], [0] * 32, [0, 1, 2, 3] * 8])
def test_identity_only_references_keep_default_count(bases):
    encoded = torch.tensor(bases, dtype=torch.long)
    references = make_baselines(encoded, "dinucleotide_shuffle")
    expected = indices_to_onehot(encoded).float().unsqueeze(0).repeat(25, 1, 1)
    torch.testing.assert_close(references, expected)


def test_low_diversity_references_preserve_fixed_positions_and_seed():
    encoded = torch.tensor([-1, 0, 1, 4, 2, 3, 0, 1, 2, 3, 2])
    scored = (encoded >= 0) & (encoded < NUM_BASES)
    scored[-1] = False  # Concrete-base fill must also stay fixed.
    first = make_baselines(encoded, "dinucleotide_shuffle", scored=scored)
    second = make_baselines(encoded, "dinucleotide_shuffle", scored=scored)
    torch.testing.assert_close(first, second)
    expected_fixed = indices_to_onehot(encoded).float()[~scored].unsqueeze(0).repeat(25, 1, 1)
    torch.testing.assert_close(first[:, ~scored], expected_fixed)
    original = encoded[scored].tolist()
    for reference in first[:, scored].argmax(-1).tolist():
        assert Counter(zip(reference, reference[1:], strict=False)) == Counter(
            zip(original, original[1:], strict=False)
        )


GAPPED = torch.tensor([-1, 0, 0, 1, 0, 0, 4, 0, 1, 0, 0, 0, 0, 2, 3, 3, 1, 2, 0, 1, 1, 3, -1])


def _runs(scored: list[bool]) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, flag in enumerate([*scored, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i))
            start = None
    return runs


def _pairs(values: list[int]) -> Counter:
    return Counter(zip(values, values[1:], strict=False))


def _decode(reference: torch.Tensor) -> list[int]:
    """Decode (L, 4) one-hot rows: A/C/G/T, N (all zero) or padding (uniform)."""
    decoded = reference.argmax(-1)
    decoded[(reference == 0).all(-1)] = 4
    decoded[(reference == 0.25).all(-1)] = -1
    return decoded.tolist()


@pytest.mark.parametrize("baseline_type", ["shuffle", "dinucleotide_shuffle"])
@pytest.mark.parametrize("gap_handling", ["segment", "join"])
def test_shuffled_baselines_follow_gap_handling(baseline_type, gap_handling):
    scored = (GAPPED >= 0) & (GAPPED < NUM_BASES)
    scored[16] = False  # a concrete base excluded from scoring also splits runs
    references = make_baselines(GAPPED, baseline_type, 40, seed=3, scored=scored, gap_handling=gap_handling)
    assert references.shape == (40, len(GAPPED), NUM_BASES) and references.dtype == torch.float32
    torch.testing.assert_close(references[:, ~scored], indices_to_onehot(GAPPED).float()[~scored].expand(40, -1, -1))
    original = GAPPED.tolist()
    picked = GAPPED[scored].tolist()
    runs = _runs(scored.tolist())
    drawn = [_decode(reference) for reference in references]
    assert any(draw != original for draw in drawn)
    for draw in drawn:
        joined = [draw[i] for i in range(len(draw)) if scored[i]]
        assert Counter(joined) == Counter(picked)
        if gap_handling == "segment":
            assert all(Counter(draw[i:j]) == Counter(original[i:j]) for i, j in runs)
        if baseline_type == "dinucleotide_shuffle":
            assert _pairs(joined) == _pairs(picked)
            if gap_handling == "segment":
                assert _pairs(draw) == _pairs(original)
                assert all((draw[i], draw[j - 1]) == (original[i], original[j - 1]) for i, j in runs)
    if gap_handling == "join":  # some joined draw moves a base across a gap
        assert any(any(Counter(draw[i:j]) != Counter(original[i:j]) for i, j in runs) for draw in drawn)


def test_segment_is_the_default_gap_handling():
    for baseline_type in ("shuffle", "dinucleotide_shuffle"):
        torch.testing.assert_close(
            make_baselines(GAPPED, baseline_type, 5, seed=1),
            make_baselines(GAPPED, baseline_type, 5, seed=1, gap_handling="segment"),
        )


def test_seed_changes_references_and_zeros_ignore_gap_handling():
    assert not torch.equal(
        make_baselines(GAPPED, "dinucleotide_shuffle", 5, seed=1),
        make_baselines(GAPPED, "dinucleotide_shuffle", 5, seed=2),
    )
    torch.testing.assert_close(make_baselines(GAPPED, "zeros"), make_baselines(GAPPED, "zeros", gap_handling="join"))


def test_mostly_unchanged_references_warn_with_observed_fraction(caplog):
    fragmented = torch.tensor([0, 1, 2, 4, 3, 3, 0, 4, 2, 1, 4, 0, 1, 0, 1, 2, 3, 0])  # runs 3, 3, 2, 7
    with caplog.at_level(logging.WARNING):
        references = make_baselines(fragmented, "dinucleotide_shuffle", 8, seed=0)
    assert len(references) == 8  # still returned and accepted
    # 8 of the 15 scored positions sit in runs of <= 3 bases; the 7-base run keeps its ends.
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1 and "scored positions equal the input" in warnings[0]
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        make_baselines(fragmented, "dinucleotide_shuffle", 8, seed=0, gap_handling="join")
        make_baselines(fragmented, "zeros")
        make_baselines(torch.tensor([0, 1, 2, 3, 3, 1, 0, 2, 2, 0, 1, 3, 1, 2, 0, 3] * 4), "dinucleotide_shuffle")
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_invalid_gap_handling_raises():
    with pytest.raises(ValueError, match="gap_handling"):
        make_baselines(GAPPED, "zeros", gap_handling="skip")
