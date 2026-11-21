"""Tests for the native gap-aware nucleotide and dinucleotide shuffles.

Expected values come from independent pair/base counts, brute-force enumeration of feasible
strings and hand-computed fractions, never from a second call of the code under test.
"""

import itertools
import os
import subprocess
import sys
from collections import Counter

import numba
import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from regrex.utils import sequence_shuffle
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX, seq_to_indices
from regrex.utils.sequence_shuffle import dinucleotide_shuffle, mononucleotide_shuffle, unchanged_fraction

SHUFFLES = {"dinucleotide": dinucleotide_shuffle, "mononucleotide": mononucleotide_shuffle}

# Uniformity test design, fixed before looking at results: draws per case and the
# chi-square significance level a correct sampler must not fall below.
UNIFORMITY_DRAWS = 4000
UNIFORMITY_ALPHA = 1e-3


def _pairs(row: list[int]) -> Counter:
    return Counter(zip(row[:-1], row[1:], strict=True))


def _runs(selected: list[bool]) -> list[tuple[int, int]]:
    runs, start = [], None
    for i, flag in enumerate([*selected, False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            runs.append((start, i))
            start = None
    return runs


def _random_rows(rng: np.random.Generator, n_rows: int, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Rows with N, padding and masked-out concrete bases scattered among A/C/G/T."""
    length = max_len
    values = rng.integers(0, 4, (n_rows, length))
    gap = rng.random((n_rows, length))
    values[gap < 0.05] = N_INDEX
    values[(gap >= 0.05) & (gap < 0.08)] = PADDING_INDEX
    values[:, : rng.integers(0, 4)] = PADDING_INDEX  # leading padding
    seqs = torch.from_numpy(values)
    concrete = (seqs >= 0) & (seqs < 4)
    excluded = torch.from_numpy(rng.random((n_rows, length)) < 0.05)
    return seqs, concrete & ~excluded


def _enumerate_dinucleotide(seq: tuple[int, ...]) -> list[tuple[int, ...]]:
    """Every string with *seq*'s first base and adjacent-pair counts, by brute force."""
    target = _pairs(list(seq))
    alphabet = sorted(set(seq))
    return [
        candidate
        for middle in itertools.product(alphabet, repeat=len(seq) - 2)
        if _pairs(list(candidate := (seq[0], *middle, seq[-1]))) == target
    ]


def _multiplicity_blind_sampler(seq: tuple[int, ...], rng: np.random.Generator) -> tuple[int, ...]:
    """Valid but biased: last-exit edges chosen per distinct target, ignoring multiplicity."""
    edges = _pairs(list(seq))
    end = seq[-1]
    vertices = sorted({u for u, _ in edges})
    while True:
        last = {u: int(rng.choice(sorted({v for (a, v) in edges if a == u}))) for u in vertices if u != end}
        valid = True
        for u in last:
            cur, seen = u, set()
            while cur != end and valid:
                valid = cur not in seen
                seen.add(cur)
                cur = last[cur]
        if valid:
            break
    lists = {}
    for u in vertices:
        rest = [v for (a, v), c in sorted(edges.items()) if a == u for _ in range(c)]
        if u != end:
            rest.remove(last[u])
        rng.shuffle(rest)
        lists[u] = rest + ([last[u]] if u != end else [])
    cur, out = seq[0], [seq[0]]
    for _ in range(len(seq) - 1):
        cur = lists[cur].pop(0)
        out.append(cur)
    return tuple(out)


def _chi_square_p(samples: list[tuple[int, ...]], support: list[tuple[int, ...]]) -> float:
    index = {s: i for i, s in enumerate(support)}
    return float(chisquare(np.bincount([index[s] for s in samples], minlength=len(support))).pvalue)


# ---------------------------------------------------------------------------
# Preservation guarantees
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_segment_dinucleotide_keeps_row_pairs_run_endpoints_and_unselected(seed):
    seqs, mask = _random_rows(np.random.default_rng(seed), n_rows=40, max_len=60)
    out = dinucleotide_shuffle(seqs, 6, seed=seed, shuffle_mask=mask)
    for b in range(len(seqs)):
        row, selected = seqs[b].tolist(), mask[b].tolist()
        for draw in out[b].tolist():
            assert _pairs(draw) == _pairs(row)  # whole row, including gap edges
            assert [d for d, s in zip(draw, selected, strict=True) if not s] == [
                r for r, s in zip(row, selected, strict=True) if not s
            ]
            for i, j in _runs(selected):
                assert (draw[i], draw[j - 1]) == (row[i], row[j - 1])
                assert _pairs(draw[i:j]) == _pairs(row[i:j])


@pytest.mark.parametrize("seed", [0, 1])
def test_segment_mononucleotide_keeps_run_composition_and_unselected(seed):
    seqs, mask = _random_rows(np.random.default_rng(seed + 10), n_rows=30, max_len=50)
    out = mononucleotide_shuffle(seqs, 5, seed=seed, shuffle_mask=mask)
    for b in range(len(seqs)):
        row, selected = seqs[b].tolist(), mask[b].tolist()
        for draw in out[b].tolist():
            assert [d for d, s in zip(draw, selected, strict=True) if not s] == [
                r for r, s in zip(row, selected, strict=True) if not s
            ]
            for i, j in _runs(selected):
                assert Counter(draw[i:j]) == Counter(row[i:j])


@pytest.mark.parametrize("name", list(SHUFFLES))
def test_join_keeps_concatenated_selection(name):
    seqs, mask = _random_rows(np.random.default_rng(5), n_rows=30, max_len=50)
    out = SHUFFLES[name](seqs, 5, seed=3, shuffle_mask=mask, gap_handling="join")
    for b in range(len(seqs)):
        row, selected = seqs[b].tolist(), mask[b].tolist()
        picked = [r for r, s in zip(row, selected, strict=True) if s]
        for draw in out[b].tolist():
            joined = [d for d, s in zip(draw, selected, strict=True) if s]
            assert [d for d, s in zip(draw, selected, strict=True) if not s] == [
                r for r, s in zip(row, selected, strict=True) if not s
            ]
            assert Counter(joined) == Counter(picked)
            if name == "dinucleotide":
                assert _pairs(joined) == _pairs(picked)
                if picked:
                    assert (joined[0], joined[-1]) == (picked[0], picked[-1])


def test_join_can_change_whole_row_pairs_while_segment_cannot():
    row = torch.from_numpy(seq_to_indices("AACAANACAAAA")).unsqueeze(0)
    joined = dinucleotide_shuffle(row, 200, seed=0, gap_handling="join")[0].tolist()
    segmented = dinucleotide_shuffle(row, 200, seed=0)[0].tolist()
    original = _pairs(row[0].tolist())
    assert any(_pairs(draw) != original for draw in joined)  # e.g. AACACNAAAAAA: (C, N) appears
    assert all(_pairs(draw) == original for draw in segmented)
    assert any(draw != row[0].tolist() for draw in segmented)  # AACAA -> ACAAA is feasible


# ---------------------------------------------------------------------------
# Uniformity
# ---------------------------------------------------------------------------

UNIFORMITY_CASES = {
    # equal endpoints, three self-loops (AA, CC) and repeated A->G / G->A edges: 120 strings
    "equal_endpoints_loops": (0, 0, 1, 0, 2, 2, 1, 0, 0, 2, 0),
    # different endpoints with self-loops: 16 strings
    "different_endpoints": (0, 1, 1, 0, 2, 0, 1, 2, 2, 3),
    # repeated A<->C edges and a loop: 45 strings
    "repeated_edges": (0, 1, 0, 1, 0, 2, 1, 1, 2, 0),
}


@pytest.mark.parametrize("case", list(UNIFORMITY_CASES))
def test_dinucleotide_shuffle_is_uniform_over_feasible_strings(case):
    seq = UNIFORMITY_CASES[case]
    support = _enumerate_dinucleotide(seq)
    assert len(support) > 1
    out = dinucleotide_shuffle(torch.tensor([seq]), UNIFORMITY_DRAWS, seed=2026)[0]
    samples = [tuple(row) for row in out.tolist()]
    assert set(samples) <= set(support)  # every draw is feasible
    assert set(samples) == set(support)  # and every feasible string is reached
    assert _chi_square_p(samples, support) > UNIFORMITY_ALPHA


@pytest.mark.parametrize("case", ["different_endpoints", "repeated_edges"])
def test_uniformity_check_rejects_valid_but_biased_sampler(case):
    """Negative control: the same test rejects a sampler whose outputs are all feasible."""
    seq = UNIFORMITY_CASES[case]
    support = _enumerate_dinucleotide(seq)
    rng = np.random.default_rng(0)
    samples = [_multiplicity_blind_sampler(seq, rng) for _ in range(UNIFORMITY_DRAWS)]
    assert set(samples) <= set(support)
    assert _chi_square_p(samples, support) < UNIFORMITY_ALPHA


def test_mononucleotide_shuffle_is_uniform_over_permutations():
    seq = (0, 0, 1, 2, 3)  # 5!/2! = 60 distinct arrangements
    support = sorted(set(itertools.permutations(seq)))
    out = mononucleotide_shuffle(torch.tensor([seq]), UNIFORMITY_DRAWS, seed=7)[0]
    samples = [tuple(row) for row in out.tolist()]
    assert set(samples) == set(support)
    assert _chi_square_p(samples, support) > UNIFORMITY_ALPHA


# ---------------------------------------------------------------------------
# Seeding and parallelism
# ---------------------------------------------------------------------------


def _rows(*texts: str) -> torch.Tensor:
    return torch.from_numpy(np.stack([seq_to_indices(t) for t in texts]))


ROW_A = "ACGTTGCAAGCTNNACGGATCCATGCAAGT"
ROW_B = "TTGACCAGTANGGCATGCAAGTCCAGTAAC"
ROW_C = "GGGCCCAATTTGCATGCANNNACGTACGTT"


@pytest.mark.parametrize("name", list(SHUFFLES))
def test_seed_repeatability_and_different_seed_witness(name):
    shuffle = SHUFFLES[name]
    rows = _rows(ROW_A, ROW_B)
    assert torch.equal(shuffle(rows, 4, seed=11), shuffle(rows, 4, seed=11))
    assert not torch.equal(shuffle(rows, 4, seed=11)[0], shuffle(rows, 4, seed=12)[0])


@pytest.mark.parametrize("name", list(SHUFFLES))
@pytest.mark.parametrize("gap_handling", ["segment", "join"])
def test_row_output_is_independent_of_batch_composition_and_prefix_stable(name, gap_handling):
    shuffle = SHUFFLES[name]
    kwargs = {"seed": 5, "gap_handling": gap_handling}
    alone = shuffle(_rows(ROW_A), 6, **kwargs)[0]
    assert torch.equal(shuffle(_rows(ROW_B, ROW_A, ROW_C), 6, **kwargs)[1], alone)  # reorder/add
    assert torch.equal(shuffle(_rows(ROW_C, ROW_A), 6, **kwargs)[1], alone)  # split/remove
    assert torch.equal(shuffle(_rows(ROW_A), 3, **kwargs)[0], alone[:3])  # prefix
    duplicated = shuffle(_rows(ROW_A, ROW_A), 6, **kwargs)
    assert torch.equal(duplicated[0], duplicated[1])  # identical row and mask, identical draws


def test_mask_is_part_of_row_identity():
    rows = _rows(ROW_A)
    concrete = (rows >= 0) & (rows < 4)
    narrower = concrete.clone()
    narrower[0, 0] = False
    out = dinucleotide_shuffle(rows, 4, seed=1)
    assert torch.equal(dinucleotide_shuffle(rows, 4, seed=1, shuffle_mask=concrete), out)
    assert not torch.equal(dinucleotide_shuffle(rows, 4, seed=1, shuffle_mask=narrower)[0, :, 5:12], out[0, :, 5:12])


def test_results_do_not_depend_on_thread_count():
    """The kernel runs on torch's intra-op thread count; any count gives the same shuffles."""
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("numba has a single thread available")
    rows = _rows(ROW_A, ROW_B, ROW_C)
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        single = [dinucleotide_shuffle(rows, 9, seed=3), mononucleotide_shuffle(rows, 9, seed=3)]
        torch.set_num_threads(numba.config.NUMBA_NUM_THREADS)
        multi = [dinucleotide_shuffle(rows, 9, seed=3), mononucleotide_shuffle(rows, 9, seed=3)]
    finally:
        torch.set_num_threads(previous)
    assert all(torch.equal(a, b) for a, b in zip(single, multi, strict=True))


@pytest.mark.parametrize(("torch_limit", "numba_limit"), [(2, 1), (1, 2)])
def test_kernel_respects_both_active_thread_limits(monkeypatch, torch_limit, numba_limit):
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("numba has a single thread available")
    kernel = sequence_shuffle._shuffle_kernel

    def check_budget_and_shuffle(*args):
        assert numba.get_num_threads() == 1
        return kernel(*args)

    monkeypatch.setattr(sequence_shuffle, "_shuffle_kernel", check_budget_and_shuffle)
    previous_torch = torch.get_num_threads()
    previous_numba = numba.get_num_threads()
    try:
        torch.set_num_threads(torch_limit)
        numba.set_num_threads(numba_limit)
        mononucleotide_shuffle(_rows(ROW_A), 2, seed=0)
        assert torch.get_num_threads() == torch_limit
        assert numba.get_num_threads() == numba_limit
    finally:
        numba.set_num_threads(previous_numba)
        torch.set_num_threads(previous_torch)


_THREAD_PROBE = """
import torch
from regrex.utils.sequence_shuffle import dinucleotide_shuffle, mononucleotide_shuffle

before = torch.get_num_threads()
rows = torch.tensor([[0, 1, 2, 3, 0, 1, 2, 3]])
dinucleotide_shuffle(rows, 2, seed=0)
mononucleotide_shuffle(rows, 2, seed=0)
print(before, torch.get_num_threads())
"""


def test_first_shuffle_in_a_process_leaves_torch_threads_unchanged():
    """numba's OpenMP pool shares torch's runtime and, when the first parallel shuffle starts it,
    would raise torch's thread count to the CPU count despite ``OMP_NUM_THREADS``; training after
    a shuffle would then differ from the same training in a fresh process. Only a fresh process
    has not started the pool yet."""
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("numba has a single thread available")
    probe = subprocess.run(
        [sys.executable, "-c", _THREAD_PROBE],
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    assert probe.stdout.split() == ["1", "1"], probe.stdout


# ---------------------------------------------------------------------------
# Degenerate inputs, shapes and validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("text", ["", "A", "AC", "ACG", "AAAAAAAA", "NNNN", "AC.NGT"])
@pytest.mark.parametrize("gap_handling", ["segment", "join"])
def test_degenerate_dinucleotide_inputs_are_returned_unchanged(text, gap_handling):
    row = torch.from_numpy(seq_to_indices(text)).reshape(1, -1)
    out = dinucleotide_shuffle(row, 3, seed=0, gap_handling=gap_handling)
    assert out.shape == (1, 3, len(text))
    assert torch.equal(out, row.unsqueeze(1).expand(1, 3, len(text)))


def test_all_padding_and_all_false_mask_are_returned_unchanged():
    rows = torch.tensor([[PADDING_INDEX] * 6, [0, 1, 2, 3, 0, 1]])
    nothing = torch.zeros_like(rows, dtype=torch.bool)
    for shuffle in SHUFFLES.values():
        assert torch.equal(shuffle(rows[:1], 2, seed=0)[0, 0], rows[0])
        assert torch.equal(shuffle(rows, 2, seed=0, shuffle_mask=nothing), rows.unsqueeze(1).expand(2, 2, 6))


def test_mononucleotide_short_runs_may_change():
    row = _rows("ACN")
    assert any(draw == [1, 0, N_INDEX] for draw in mononucleotide_shuffle(row, 20, seed=0)[0].tolist())


@pytest.mark.parametrize("shape", [(0, 5), (3, 0), (0, 0)])
def test_empty_dimensions_keep_batched_shape(shape):
    out = dinucleotide_shuffle(torch.zeros(shape, dtype=torch.long), 4, seed=0)
    assert out.shape == (shape[0], 4, shape[1])


@pytest.mark.parametrize("dtype", [torch.int8, torch.int32, torch.int64])
def test_dtype_device_and_input_immutability(dtype):
    rows = _rows(ROW_A, ROW_B).to(dtype)
    mask = (rows >= 0) & (rows < 4)
    before, mask_before = rows.clone(), mask.clone()
    out = dinucleotide_shuffle(rows, 3, seed=0, shuffle_mask=mask)
    assert out.dtype == dtype and out.device == rows.device and out.shape == (2, 3, rows.shape[1])
    assert torch.equal(rows, before) and torch.equal(mask, mask_before)
    assert torch.equal(out, dinucleotide_shuffle(rows.long(), 3, seed=0).to(dtype))  # dtype-independent


@pytest.mark.parametrize("name", list(SHUFFLES))
def test_unsigned_input_matches_signed_and_keeps_dtype(name):
    """A uint8 encoding (no padding) is valid; comparing it to -1 must not wrap to 255."""
    shuffle = SHUFFLES[name]
    signed = _rows(ROW_A, ROW_C)
    unsigned = signed.to(torch.uint8)
    out = shuffle(unsigned, 3, seed=2)
    assert out.dtype == torch.uint8
    assert torch.equal(out.long(), shuffle(signed, 3, seed=2))
    for bad in (5, 255):
        invalid = unsigned.clone()
        invalid[0, 1] = bad
        with pytest.raises(ValueError, match="canonical encoding"):
            shuffle(invalid, 3, seed=2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_output_stays_on_input_device():
    rows = _rows(ROW_A).cuda()
    out = dinucleotide_shuffle(rows, 2, seed=0)
    assert out.device == rows.device
    assert torch.equal(out.cpu(), dinucleotide_shuffle(rows.cpu(), 2, seed=0))


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"integer_encoded": torch.zeros(5, dtype=torch.long)}, r"\(B, L\)"),
        ({"integer_encoded": torch.zeros(1, 5)}, "integer encoding"),
        ({"integer_encoded": torch.zeros(1, 5, dtype=torch.bool)}, "integer encoding"),
        ({"integer_encoded": torch.tensor([[0, 5]])}, "canonical encoding"),
        ({"integer_encoded": torch.tensor([[0, -2]])}, "canonical encoding"),
        ({"num_shuffles": 0}, "num_shuffles"),
        ({"num_shuffles": True}, "num_shuffles"),
        ({"num_shuffles": 2.0}, "num_shuffles"),
        ({"seed": -1}, "seed"),
        ({"gap_handling": "skip"}, "gap_handling"),
        ({"shuffle_mask": torch.ones(1, 4, dtype=torch.long)}, "bool"),
        ({"shuffle_mask": torch.ones(1, 3, dtype=torch.bool)}, "shape"),
        ({"shuffle_mask": torch.ones(4, dtype=torch.bool)}, "shape"),
        ({"shuffle_mask": torch.tensor([[True, True, True, True]])}, "only A/C/G/T"),
    ],
)
def test_invalid_arguments_raise(kwargs, match, caplog):
    args = {"integer_encoded": torch.tensor([[0, 1, 2, N_INDEX]]), "num_shuffles": 2, "seed": 0} | kwargs
    with pytest.raises(ValueError, match=match):
        dinucleotide_shuffle(args.pop("integer_encoded"), args.pop("num_shuffles"), **args)
    assert any(record.levelname == "ERROR" for record in caplog.records)  # logged before raising


# ---------------------------------------------------------------------------
# unchanged_fraction
# ---------------------------------------------------------------------------


def test_unchanged_fraction_counts_positions_equal_to_original_in_every_reference():
    original = torch.tensor([[0, 1, 2, 3, N_INDEX], [0, 0, 0, 0, 0], [N_INDEX, N_INDEX, PADDING_INDEX, 4, 4]])
    shuffled = torch.stack(
        [
            # position 0 kept in both; 1 kept in one; 2 and 3 agree with each other, not the input
            torch.tensor([[0, 1, 3, 2, N_INDEX], [0, 2, 3, 2, N_INDEX]]),
            torch.tensor([[0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]),
            torch.tensor([[N_INDEX, N_INDEX, PADDING_INDEX, 4, 4]] * 2),
        ]
    )
    fraction = unchanged_fraction(original, shuffled)
    assert fraction.dtype == torch.float32 and fraction.shape == (3,)
    assert fraction.tolist() == [0.25, 1.0, 0.0]  # 1/4 scored; homopolymer; no scored positions
    mask = torch.tensor([[False, True, True, True, False]] + [[True] * 5] + [[False] * 5])
    assert unchanged_fraction(original, shuffled, mask).tolist()[0] == 0.0


def test_unchanged_fraction_of_short_dinucleotide_stretches_is_one():
    rows = _rows("ACGNTTANCAG")  # every selected run has at most three bases
    assert unchanged_fraction(rows, dinucleotide_shuffle(rows, 5, seed=0)).item() == 1.0


def test_unchanged_fraction_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="unchanged_fraction"):
        unchanged_fraction(torch.zeros(2, 5, dtype=torch.long), torch.zeros(2, 3, 4, dtype=torch.long))
