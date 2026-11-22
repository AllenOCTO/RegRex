"""PooledTrackPearsonR2 against an independent NumPy transcription of baskerville's TrackMetrics.

Reference: calico/baskerville ``3ecb8f6c6a`` ``src/baskerville/metrics.py::TrackMetrics``. Each
track pools its valid pairs over every sequence and position; ``r`` is NaN with fewer than two
pairs or without variance; ``R² = 1 - SSE/Syy`` is 1 for an exact fit to a constant target and 0
otherwise; a nonfinite SSE gives NaN; dataset values are ``nanmean`` over tracks.
"""

from datetime import timedelta
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from regrex.training.metrics import PooledTrackPearsonR2, merge_track_moments

B, L, C = 5, 11, 8


def _reference(preds: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-track (r, r2) by direct float64 pooling: baskerville's formulas, not the metric's."""
    r = np.full(preds.shape[-1], np.nan)
    r2 = np.full(preds.shape[-1], np.nan)
    for t in range(preds.shape[-1]):
        valid = mask[..., t].astype(bool)
        p = preds[..., t][valid].astype(np.float64)
        y = target[..., t][valid].astype(np.float64)
        if p.size < 2:
            continue
        dp, dy = p - p.mean(), y - y.mean()
        spp, syy, spy = (dp * dp).sum(), (dy * dy).sum(), (dp * dy).sum()
        sse = ((y - p) ** 2).sum()
        if spp > 0 and syy > 0:
            r[t] = spy / np.sqrt(spp * syy)
        if np.isfinite(sse):
            r2[t] = float(sse == 0) if syy == 0 else 1 - sse / syy
    return r, r2


def _data() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric multi-track data covering every NaN and constant-target rule."""
    g = torch.Generator().manual_seed(11)
    target = torch.rand(B, L, C, generator=g) * torch.linspace(0.5, 40.0, C)
    preds = 0.6 * target + torch.rand(B, L, C, generator=g) * 3.0
    mask = torch.rand(B, L, C, generator=g) > 0.3
    target[..., 1] += 1e4  # large offset: pooled moments must not cancel
    preds[..., 1] += 1e4
    target[..., 2] = 0.1  # constant target, inexact fit: r NaN, R² 0
    target[..., 3] = 0.7  # constant target, exact fit: r NaN, R² 1
    preds[..., 3] = 0.7
    mask[..., 3] = True
    preds[0, 0, 4], mask[0, 0, 4] = float("nan"), True  # nonfinite valid prediction: r and R² NaN
    preds[..., 5] = 2.5  # constant prediction: r NaN, R² finite
    mask[..., 6] = False  # one valid pair: NaN
    mask[1, 2, 6] = True
    preds[2, 3, 7], mask[2, 3, 7] = float("nan"), False  # masked NaN is ignored
    return preds, target, mask


def _expected() -> tuple[np.ndarray, np.ndarray]:
    preds, target, mask = _data()
    return _reference(preds.numpy(), target.numpy(), mask.numpy())


def _assert_matches(metric: PooledTrackPearsonR2, r_ref: np.ndarray, r2_ref: np.ndarray) -> None:
    r, r2 = metric.compute_per_track()
    torch.testing.assert_close(r, torch.from_numpy(r_ref), equal_nan=True, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(r2, torch.from_numpy(r2_ref), equal_nan=True, rtol=1e-9, atol=1e-12)
    out = metric.compute()
    track_r, track_r2 = np.nanmean(r_ref), np.nanmean(r2_ref)
    torch.testing.assert_close(out["track_r"], torch.tensor(track_r, dtype=torch.float32))
    torch.testing.assert_close(out["track_r2"], torch.tensor(track_r2, dtype=torch.float32))
    torch.testing.assert_close(out["weighted_r_r2"], torch.tensor(track_r + 0.25 * track_r2, dtype=torch.float32))


def test_reference_covers_every_rule():
    r, r2 = _expected()
    assert np.isnan(r[[2, 3, 4, 5, 6]]).all() and np.isfinite(r[[0, 1, 7]]).all()
    assert r2[2] == 0.0 and r2[3] == 1.0 and np.isnan(r2[[4, 6]]).all() and np.isfinite(r2[[0, 1, 5, 7]]).all()
    assert r2[0] != pytest.approx(r[0] ** 2)  # coefficient of determination, not r squared


def test_one_batch_matches_reference():
    metric = PooledTrackPearsonR2()
    metric.update(*_data())
    _assert_matches(metric, *_expected())


@pytest.mark.parametrize("chunk_elements", [1, 7, 1 << 22])
def test_batch_splits_and_track_chunks_match_reference(chunk_elements, monkeypatch):
    monkeypatch.setattr(PooledTrackPearsonR2, "_chunk_elements", chunk_elements)
    preds, target, mask = _data()
    metric = PooledTrackPearsonR2()
    for rows in (slice(0, 1), slice(1, 4), slice(4, 5)):
        metric.update(preds[rows], target[rows], mask[rows])
    _assert_matches(metric, *_expected())


def test_bf16_predictions_are_scored_as_given():
    preds, target, mask = _data()
    preds = preds.bfloat16()
    metric = PooledTrackPearsonR2()
    metric.update(preds, target, mask)
    _assert_matches(metric, *_reference(preds.float().numpy(), target.numpy(), mask.numpy()))


def test_no_mask_scores_every_position_and_weights_are_configurable():
    preds, target, _ = _data()
    finite = preds.nan_to_num(0.0)
    metric = PooledTrackPearsonR2(r_weight=0.5, r2_weight=2.0)
    metric.update(finite, target)
    r_ref, r2_ref = _reference(finite.numpy(), target.numpy(), np.ones(finite.shape, dtype=bool))
    out = metric.compute()
    expected = 0.5 * np.nanmean(r_ref) + 2.0 * np.nanmean(r2_ref)
    torch.testing.assert_close(out["weighted_r_r2"], torch.tensor(expected, dtype=torch.float32))


def test_reset_and_track_count_mismatch():
    preds, target, mask = _data()
    metric = PooledTrackPearsonR2()
    metric.update(preds, target, mask)
    with pytest.raises(ValueError, match="accumulated 8 tracks"):
        metric.update(preds[..., :3], target[..., :3], mask[..., :3])
    metric.reset()
    metric.update(preds[..., :3], target[..., :3], mask[..., :3])
    assert metric.moments.shape == (7, 3)


def test_fully_masked_batch_contributes_nothing():
    preds, target, mask = _data()
    metric = PooledTrackPearsonR2()
    metric.update(preds[:1] * 0, target[:1] * 0, torch.zeros_like(mask[:1]))  # placeholder update
    metric.update(preds, target, mask)
    _assert_matches(metric, *_expected())


def _near_constant(sequences: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
    """Float32 ones over 6,144 bins with the first bin of the last sequence raised by 1e-7."""
    y = torch.ones(sequences, 6144, 1)
    y[-1, 0, 0] += 1e-7
    return y.clone(), y


@pytest.mark.parametrize("sequences", [1, 2])
def test_tiny_positive_variance_with_an_exact_fit_scores_one(sequences):
    """Raw moments cancel this variance to zero (r NaN, weighted NaN); centred moments keep it (review T81-R1)."""
    preds, target = _near_constant(sequences)
    metric = PooledTrackPearsonR2()
    for row in range(sequences):  # with two sequences, a constant batch merges with a varying one
        metric.update(preds[row : row + 1], target[row : row + 1])
    r, r2 = metric.compute_per_track()
    torch.testing.assert_close(r, torch.tensor([1.0], dtype=torch.float64))
    torch.testing.assert_close(r2, torch.tensor([1.0], dtype=torch.float64))
    torch.testing.assert_close(metric.compute()["weighted_r_r2"], torch.tensor(1.25))


def test_merge_of_rank_states_matches_one_state():
    preds, target, mask = _data()
    whole = PooledTrackPearsonR2()
    whole.update(preds, target, mask)
    parts = [PooledTrackPearsonR2() for _ in range(3)]
    for part, rows in zip(parts, (slice(0, 1), slice(1, 4), slice(4, 5)), strict=True):
        part.update(preds[rows], target[rows], mask[rows])
    merged = merge_track_moments(torch.stack([part.moments for part in parts]))
    torch.testing.assert_close(merged, whole.moments, equal_nan=True, rtol=1e-10, atol=1e-12)


def test_constant_tracks_keep_exactly_zero_spread_across_merges():
    target = torch.full((4, 9, 2), 0.1)
    preds = torch.full((4, 9, 2), 0.3)
    metric = PooledTrackPearsonR2()
    for row in range(4):
        metric.update(preds[row : row + 1], target[row : row + 1])
    assert torch.count_nonzero(metric.moments[3:6]) == 0  # S_pp, S_yy, S_py
    r, r2 = metric.compute_per_track()
    assert torch.isnan(r).all() and (r2 == 0).all()


# ---------------------------------------------------------------------------
# Two-rank merge through TorchMetrics' own synchronisation (CPU Gloo)
# ---------------------------------------------------------------------------

_WORLD_SIZE = 2


def _rank_rows(rank: int) -> slice:
    return slice(0, 2) if rank == 0 else slice(2, B)


def _rank_worker(rank: int, init_file: str, out_dir: str) -> None:
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=_WORLD_SIZE, timeout=timedelta(seconds=60)
    )
    try:
        preds, target, mask = _data()
        rows = _rank_rows(rank)
        metric = PooledTrackPearsonR2()
        metric.update(preds[rows], target[rows], mask[rows])
        if rank == 1:  # a placeholder (fully masked) update on one rank only
            metric.update(preds[:1], target[:1], torch.zeros_like(mask[:1]))
        metric.sync()  # TorchMetrics' rank reduction, as compute() applies it
        per_track = metric.compute_per_track()
        metric.unsync()
        torch.save(per_track, Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.slow
@pytest.mark.skipif(not dist.is_available() or not dist.is_gloo_available(), reason="CPU Gloo is required")
def test_two_rank_merge_matches_reference(tmp_path):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mp.spawn(_rank_worker, args=(str(tmp_path / "init"), str(out_dir)), nprocs=_WORLD_SIZE, join=True)
    r_ref, r2_ref = _expected()
    for rank in range(_WORLD_SIZE):
        r, r2 = torch.load(out_dir / f"rank{rank}.pt")
        torch.testing.assert_close(r, torch.from_numpy(r_ref), equal_nan=True, rtol=1e-9, atol=1e-12)
        torch.testing.assert_close(r2, torch.from_numpy(r2_ref), equal_nan=True, rtol=1e-9, atol=1e-12)
