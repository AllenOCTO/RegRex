"""Dinucleotide references need valid composition, not ensemble diversity."""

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


def test_diversity_fallback_keeps_generated_references(monkeypatch):
    """Identical draws can differ from the input; do not substitute identity."""
    encoded = torch.tensor([0, 0, 1, 0])
    shuffled = torch.tensor([0, 1, 0, 0])  # Same dinucleotides, different Eulerian path.
    onehot = indices_to_onehot(shuffled).float().T

    def draw(x, *, n, random_state):
        if n > 1:
            raise ValueError("All dinucleotide shuffles yield identical sequences, potentially due to diversity.")
        return onehot.unsqueeze(0).unsqueeze(0)

    monkeypatch.setattr("tangermeme.ersatz.dinucleotide_shuffle", draw)
    references = make_baselines(encoded, "dinucleotide_shuffle")
    torch.testing.assert_close(references.argmax(-1), shuffled.repeat(25, 1))


def test_unrelated_shuffler_errors_propagate(monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("invalid one-hot input")

    monkeypatch.setattr("tangermeme.ersatz.dinucleotide_shuffle", fail)
    with pytest.raises(ValueError, match="invalid one-hot input"):
        make_baselines(torch.tensor([0, 1, 2, 3]), "dinucleotide_shuffle")
