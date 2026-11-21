"""Seeded, gap-aware nucleotide and dinucleotide shuffles of integer-encoded DNA.

Both shuffles take canonical integer encodings ``(B, L)`` (A/C/G/T = 0-3, N =
:data:`~regrex.utils.sequence_encoding.N_INDEX`, padding =
:data:`~regrex.utils.sequence_encoding.PADDING_INDEX`) and return
``(B, num_shuffles, L)`` in the input's dtype and on its device.

A boolean ``shuffle_mask`` selects the positions to shuffle; by default every A/C/G/T.
Every unselected position (N, padding, or a concrete base the caller excluded) is copied
unchanged. ``gap_handling`` sets how unselected positions split the selected ones:

``"segment"`` (default)
    Each maximal run of contiguous selected positions is shuffled on its own. A
    dinucleotide shuffle keeps each run's first and last base and its exact adjacent-pair
    counts, so every adjacent pair of the whole row, including pairs that touch a gap,
    keeps its count. Runs of one to three bases admit only themselves and are returned
    unchanged. A mononucleotide shuffle keeps each run's base composition.
``"join"``
    The selected bases are read in order as one sequence, shuffled and written back to
    the same positions. Composition, endpoints and pair counts are kept for that
    concatenated sequence only; pairs that cross a gap in the row may change.

Uniform dinucleotide shuffling
------------------------------
A sequence ``s_1 ... s_n`` is a walk through the multigraph whose vertices are bases and
whose ``n - 1`` edges are its adjacent pairs ``(s_i, s_{i+1})``. The strings with the same
pair counts and first base are exactly the Eulerian trails of that multigraph that start
at ``s_1``; every such trail ends at ``s_n`` (Altschul & Erickson, 1985). Label parallel
edges so they are distinct. By the BEST theorem, a labelled trail from ``s_1`` is fixed by
(a) the *last-exit* edge leaving every vertex ``v != s_n`` that has outgoing edges, which
together form a spanning arborescence directed to the root ``s_n``, and (b) the order of the
remaining outgoing edges at each vertex. Every arborescence combined with every set of
orders gives a valid trail, and different choices give different trails, so sampling an
arborescence uniformly and then each vertex's remaining edges in a uniformly random order
samples labelled trails uniformly (Kandel et al., 1996). Each string is the image of the
same number of labelled trails (the product of ``m_uv!`` over edge multiplicities), so
strings are uniform too.

The arborescence is drawn with Wilson's loop-erased random walk toward ``s_n``, stepping
from ``u`` along a uniformly chosen labelled out-edge, that is to ``v`` with probability
``m_uv / outdeg(u)``. A tree then has probability proportional to the product of its
edges' multiplicities, which is the number of labelled arborescences it stands for, so
labelled arborescences are uniform. Self-loops ``(v, v)`` always close a cycle, are erased
and never become last-exit edges; they are ordered with the other remaining edges. The
root ``s_n`` has no last-exit edge, so all of its outgoing edges, if any, are ordered at
random. An arbitrary Eulerian walk would not be uniform; only this construction is.

Implementation written from the two papers; it shares no code with Tangermeme.

References
----------
Altschul, S. F. & Erickson, B. W. (1985). Significance of nucleotide sequence alignments:
a method for random sequence permutation that preserves dinucleotide and codon usage.
*Mol. Biol. Evol.* 2(6), 526-538. https://doi.org/10.1093/oxfordjournals.molbev.a040370

Kandel, D., Matias, Y., Unger, R. & Winkler, P. (1996). Shuffling biological sequences.
*Discrete Applied Mathematics* 71, 171-185. https://theory.stanford.edu/~matias/papers/dna.pdf

Randomness and reproducibility
------------------------------
Each row's stream is keyed by the explicit ``seed`` and a BLAKE2b digest of the row's
canonical values and effective mask, through :class:`numpy.random.SeedSequence`; shuffle
*r* of a row draws from its own SplitMix64 stream derived from that key and *r*. A row's
output therefore does not depend on the other rows, its position in the batch, worker or
thread count, and raising ``num_shuffles`` keeps the earlier shuffles. Identical rows with
identical masks receive identical shuffles under one seed. Process-global RNGs are never
touched. The kernel respects both torch's and numba's active thread limits and restores
the caller's thread counts afterwards.
"""

from __future__ import annotations

import hashlib
from typing import Literal, NoReturn

import numba
import numpy as np
import torch

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import N_INDEX, NUM_BASES, PADDING_INDEX

logger = setup_logger(__name__)

GapHandling = Literal["segment", "join"]
GAP_HANDLING_MODES: tuple[str, ...] = ("segment", "join")
"""Supported ``gap_handling`` values; ``"segment"`` is the default."""

_MONONUCLEOTIDE_DOMAIN = b"regrex-shuffle1"
_DINUCLEOTIDE_DOMAIN = b"regrex-shuffle2"

# SplitMix64 constants (Steele, Lea & Flood, 2014).
_GOLDEN = np.uint64(0x9E3779B97F4A7C15)
_MIX1 = np.uint64(0xBF58476D1CE4E5B9)
_MIX2 = np.uint64(0x94D049BB133111EB)
_S30 = np.uint64(30)
_S27 = np.uint64(27)
_S31 = np.uint64(31)
_ZERO = np.uint64(0)
_ONE = np.uint64(1)


def dinucleotide_shuffle(
    integer_encoded: torch.Tensor,
    num_shuffles: int,
    *,
    seed: int,
    shuffle_mask: torch.Tensor | None = None,
    gap_handling: GapHandling = "segment",
) -> torch.Tensor:
    """Shuffle selected bases uniformly among strings with the same adjacent-pair counts.

    See the module docstring for the algorithm, its uniformity argument and gap handling.

    Parameters
    ----------
    integer_encoded
        Canonical integer encoding ``(B, L)`` of any integer dtype.
    num_shuffles
        Number of shuffles per row, at least one.
    seed
        Non-negative seed. Combined with each row's content and mask, never its position.
    shuffle_mask
        Boolean ``(B, L)`` on the input's device selecting A/C/G/T positions to shuffle;
        ``None`` selects every A/C/G/T.
    gap_handling
        ``"segment"`` shuffles each contiguous selected run separately; ``"join"`` shuffles
        the selected bases as one concatenated sequence.

    Returns
    -------
    ``(B, num_shuffles, L)`` in the input's dtype and device. Unselected positions equal the
    input. Short runs, homopolymers and empty selections return copies of the input.
    """
    return _shuffle(integer_encoded, num_shuffles, seed, shuffle_mask, gap_handling, dinucleotide=True)


def mononucleotide_shuffle(
    integer_encoded: torch.Tensor,
    num_shuffles: int,
    *,
    seed: int,
    shuffle_mask: torch.Tensor | None = None,
    gap_handling: GapHandling = "segment",
) -> torch.Tensor:
    """Uniformly permute selected bases, keeping base composition per run or joined set.

    Arguments, return value and seeding are as for :func:`dinucleotide_shuffle`. Endpoints and
    adjacent pairs are not preserved, and runs of any length of at least two may change.
    """
    return _shuffle(integer_encoded, num_shuffles, seed, shuffle_mask, gap_handling, dinucleotide=False)


def unchanged_fraction(
    original: torch.Tensor,
    shuffled: torch.Tensor,
    shuffle_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fraction of scored positions equal to the original in every reference.

    For row *b*: ``sum(mask[b] & all_r(shuffled[b, r] == original[b])) / sum(mask[b])``.
    References that agree with each other but differ from the original do not count. This
    describes the observed reference set; it does not prove a position cannot move.

    Parameters
    ----------
    original
        Integer encoding ``(B, L)``.
    shuffled
        References ``(B, R, L)`` on the same device.
    shuffle_mask
        Boolean ``(B, L)`` scored positions; ``None`` uses every A/C/G/T of *original*.

    Returns
    -------
    ``float32`` ``(B,)`` on the input's device; ``0`` for rows with no scored positions.
    """
    if original.ndim != 2 or shuffled.ndim != 3 or shuffled.shape[::2] != original.shape:
        _fail(
            f"unchanged_fraction needs original (B, L) and shuffled (B, R, L); "
            f"got {tuple(original.shape)} and {tuple(shuffled.shape)}"
        )
    mask = _validate_mask(original, shuffle_mask)
    same = (shuffled == original.unsqueeze(1)).all(dim=1) & mask
    scored = mask.sum(dim=1)
    return (same.sum(dim=1).float() / scored.clamp(min=1).float()).to(torch.float32)


# ---------------------------------------------------------------------------
# Validation and conversion at the utility boundary
# ---------------------------------------------------------------------------


def _fail(msg: str) -> NoReturn:
    logger.error(msg)
    raise ValueError(msg)


def _is_int(value: object) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _validate_mask(integer_encoded: torch.Tensor, shuffle_mask: torch.Tensor | None) -> torch.Tensor:
    concrete = (integer_encoded >= 0) & (integer_encoded < NUM_BASES)
    if shuffle_mask is None:
        return concrete
    if not isinstance(shuffle_mask, torch.Tensor) or shuffle_mask.dtype != torch.bool:
        _fail(f"shuffle_mask must be a bool tensor, got {getattr(shuffle_mask, 'dtype', type(shuffle_mask))}")
    if shuffle_mask.shape != integer_encoded.shape:
        _fail(f"shuffle_mask shape {tuple(shuffle_mask.shape)} must equal {tuple(integer_encoded.shape)}")
    if shuffle_mask.device != integer_encoded.device:
        _fail(f"shuffle_mask is on {shuffle_mask.device}, sequences on {integer_encoded.device}")
    if bool((shuffle_mask & ~concrete).any()):
        _fail("shuffle_mask may select only A/C/G/T positions; it selects N or padding")
    return shuffle_mask


def _shuffle(
    integer_encoded: torch.Tensor,
    num_shuffles: int,
    seed: int,
    shuffle_mask: torch.Tensor | None,
    gap_handling: str,
    *,
    dinucleotide: bool,
) -> torch.Tensor:
    if not isinstance(integer_encoded, torch.Tensor) or integer_encoded.ndim != 2:
        _fail(f"Sequences must be a (B, L) tensor, got {getattr(integer_encoded, 'shape', type(integer_encoded))}")
    if integer_encoded.dtype == torch.bool or integer_encoded.is_floating_point() or integer_encoded.is_complex():
        _fail(f"Sequences must use an integer encoding, got dtype {integer_encoded.dtype}")
    if not _is_int(num_shuffles) or num_shuffles < 1:
        _fail(f"num_shuffles must be a positive int, got {num_shuffles!r}")
    if not _is_int(seed) or seed < 0:
        _fail(f"seed must be a non-negative int, got {seed!r}")
    if gap_handling not in GAP_HANDLING_MODES:
        _fail(f"Unknown gap_handling {gap_handling!r}; choose from {GAP_HANDLING_MODES}")
    if integer_encoded.numel():
        # Compare as Python ints: a tensor comparison against -1 wraps to 255 for uint8.
        low, high = (int(value) for value in torch.aminmax(integer_encoded))
        if low < PADDING_INDEX or high > N_INDEX:
            _fail(f"Sequences hold values outside the canonical encoding [{PADDING_INDEX}, {N_INDEX}]")
    mask = _validate_mask(integer_encoded, shuffle_mask)

    batch, length = integer_encoded.shape
    # One transfer each way: the kernel runs on CPU whatever the input device.
    values = integer_encoded.detach().to("cpu", torch.int8).contiguous().numpy()
    selected = mask.detach().cpu().contiguous().numpy()
    if batch == 0 or length == 0:
        out = np.broadcast_to(values[:, None, :], (batch, int(num_shuffles), length)).copy()
    else:
        domain = _DINUCLEOTIDE_DOMAIN if dinucleotide else _MONONUCLEOTIDE_DOMAIN
        keys = _row_keys(values, selected, int(seed), domain)
        out = _run_kernel_within_torch_threads(
            values, selected, keys, int(num_shuffles), gap_handling == "join", dinucleotide
        )
    return torch.from_numpy(out).to(device=integer_encoded.device, dtype=integer_encoded.dtype)


def _run_kernel_within_torch_threads(*kernel_args: object) -> np.ndarray:
    """Run :func:`_shuffle_kernel` on at most torch's intra-op thread count, leaving both counts unchanged.

    numba's OpenMP threading layer shares the OpenMP runtime with torch and would otherwise size
    its pool to the CPU count, ignoring ``OMP_NUM_THREADS`` and raising ``torch.get_num_threads()``
    for the rest of the process. Training after a shuffle would then run with a different thread
    count, and different floating-point results, than the same training in a fresh process.
    """
    torch_threads = torch.get_num_threads()
    numba_threads = numba.get_num_threads()
    numba.set_num_threads(min(torch_threads, numba_threads))
    try:
        return _shuffle_kernel(*kernel_args)
    finally:
        numba.set_num_threads(numba_threads)
        if torch.get_num_threads() != torch_threads:
            torch.set_num_threads(torch_threads)


def _row_keys(values: np.ndarray, selected: np.ndarray, seed: int, domain: bytes) -> np.ndarray:
    """Two 64-bit stream keys per row from *seed* and a digest of the row and its mask."""
    keys = np.empty((values.shape[0], 2), dtype=np.uint64)
    length = values.shape[1].to_bytes(8, "little")
    for row in range(values.shape[0]):
        digest = hashlib.blake2b(digest_size=16, person=domain)
        digest.update(length)
        digest.update(values[row].tobytes())
        digest.update(np.packbits(selected[row]).tobytes())
        words = np.frombuffer(digest.digest(), dtype=np.uint32)
        sequence = np.random.SeedSequence([seed, *(int(word) for word in words)])
        keys[row] = sequence.generate_state(2, dtype=np.uint64)
    return keys


# ---------------------------------------------------------------------------
# numba kernels
# ---------------------------------------------------------------------------


@numba.njit(cache=True, inline="always")
def _mix64(z: np.uint64) -> np.uint64:
    z = (z ^ (z >> _S30)) * _MIX1
    z = (z ^ (z >> _S27)) * _MIX2
    return z ^ (z >> _S31)


@numba.njit(cache=True, inline="always")
def _next(state: np.ndarray) -> np.uint64:
    state[0] += _GOLDEN
    return _mix64(state[0])


@numba.njit(cache=True, inline="always")
def _below(state: np.ndarray, bound: int) -> np.int64:
    """Uniform integer in ``[0, bound)`` by rejection, without modulo bias."""
    n = np.uint64(bound)
    threshold = (_ZERO - n) % n  # 2**64 mod n
    while True:
        r = _next(state)
        if r >= threshold:
            return np.int64(r % n)


@numba.njit(cache=True)
def _permute(seq: np.ndarray, start: int, stop: int, state: np.ndarray) -> None:
    """Fisher-Yates shuffle of ``seq[start:stop]`` in place."""
    for i in range(stop - start - 1, 0, -1):
        j = _below(state, i + 1)
        a = seq[start + i]
        seq[start + i] = seq[start + j]
        seq[start + j] = a


@numba.njit(cache=True)
def _dinucleotide_run(
    seq: np.ndarray,
    edges: np.ndarray,
    counts: np.ndarray,
    state: np.ndarray,
) -> None:
    """Uniform dinucleotide shuffle of ``seq`` in place with fixed first and last base."""
    n = seq.shape[0]
    if n <= 3:  # one to three bases admit only themselves
        return
    counts[:, :] = 0
    for i in range(n - 1):
        counts[seq[i], seq[i + 1]] += 1
    outdeg = np.zeros(NUM_BASES, dtype=np.int64)
    for u in range(NUM_BASES):
        for v in range(NUM_BASES):
            outdeg[u] += counts[u, v]
    first = np.int64(seq[0])
    root = np.int64(seq[n - 1])

    # Wilson's algorithm: uniform last-exit arborescence directed to the root.
    in_tree = np.zeros(NUM_BASES, dtype=np.bool_)
    last_exit = np.full(NUM_BASES, -1, dtype=np.int64)
    in_tree[root] = True
    for u in range(NUM_BASES):
        if outdeg[u] == 0 or in_tree[u]:
            continue
        cur = u
        while not in_tree[cur]:
            k = _below(state, outdeg[cur])
            v = 0
            while k >= counts[cur, v]:
                k -= counts[cur, v]
                v += 1
            last_exit[cur] = v  # overwriting on revisit erases the loop
            cur = v
        cur = u
        while not in_tree[cur]:
            in_tree[cur] = True
            cur = last_exit[cur]

    # Per-vertex edge lists: remaining edges in random order, then the last-exit edge.
    offset = np.zeros(NUM_BASES + 1, dtype=np.int64)
    for u in range(NUM_BASES):
        offset[u + 1] = offset[u] + outdeg[u]
    for u in range(NUM_BASES):
        pos = offset[u]
        for v in range(NUM_BASES):
            c = counts[u, v] - (1 if v == last_exit[u] else 0)
            for _ in range(c):
                edges[pos] = v
                pos += 1
        _permute(edges, offset[u], pos, state)
        if last_exit[u] >= 0:
            edges[pos] = last_exit[u]

    # Follow the trail from the first base.
    cursor = offset[:NUM_BASES].copy()
    vertex = first
    for i in range(1, n):
        nxt = edges[cursor[vertex]]
        cursor[vertex] += 1
        seq[i] = nxt
        vertex = nxt


@numba.njit(cache=True)
def _shuffle_selection(
    draw: np.ndarray,
    selected: np.ndarray,
    join: bool,
    dinucleotide: bool,
    gathered: np.ndarray,
    edges: np.ndarray,
    counts: np.ndarray,
    state: np.ndarray,
) -> None:
    length = draw.shape[0]
    if join:
        k = 0
        for i in range(length):
            if selected[i]:
                gathered[k] = draw[i]
                k += 1
        if dinucleotide:
            _dinucleotide_run(gathered[:k], edges, counts, state)
        else:
            _permute(gathered, 0, k, state)
        k = 0
        for i in range(length):
            if selected[i]:
                draw[i] = gathered[k]
                k += 1
        return
    i = 0
    while i < length:
        if not selected[i]:
            i += 1
            continue
        j = i
        while j < length and selected[j]:
            j += 1
        if dinucleotide:
            _dinucleotide_run(draw[i:j], edges, counts, state)
        else:
            _permute(draw, i, j, state)
        i = j


@numba.njit(cache=True, parallel=True)
def _shuffle_kernel(
    values: np.ndarray,
    selected: np.ndarray,
    keys: np.ndarray,
    num_shuffles: int,
    join: bool,
    dinucleotide: bool,
) -> np.ndarray:
    """Shuffle every (row, draw) pair in parallel; each draw owns its RNG stream."""
    batch, length = values.shape
    out = np.empty((batch, num_shuffles, length), dtype=values.dtype)
    for d in numba.prange(batch * num_shuffles):
        row = d // num_shuffles
        r = d - row * num_shuffles
        draw = out[row, r]
        draw[:] = values[row]
        state = np.empty(1, dtype=np.uint64)
        state[0] = _mix64(keys[row, 0] + _mix64(keys[row, 1] ^ np.uint64(r)))
        gathered = np.empty(length if join else 0, dtype=values.dtype)
        edges = np.empty(max(length - 1, 0) if dinucleotide else 0, dtype=values.dtype)
        counts = np.zeros((NUM_BASES, NUM_BASES), dtype=np.int64)
        _shuffle_selection(draw, selected[row], join, dinucleotide, gathered, edges, counts, state)
    return out
