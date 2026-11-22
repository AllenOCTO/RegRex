"""Epoch, rank and step witnesses for :class:`SingleSpecieStepSampler`."""

from collections import Counter

import pytest
from torch.utils.data import DistributedSampler

from regrex.data.loading.zarr_dataset import MultiSpecieEpochSampler, SingleSpecieStepSampler, SpeciesRows

SIZES = {"human": 7, "mouse": 3}


def _rank_steps(
    sizes: dict[str, int], batch_size: int, world: int, *, seed: int = 42, epoch: int = 0, drop_last: bool = False
) -> list[list[SpeciesRows]]:
    """Each rank's steps for one epoch, as its own sampler instance would yield them."""
    per_rank = []
    for rank in range(world):
        sampler = SingleSpecieStepSampler(sizes, batch_size, seed, num_replicas=world, rank=rank, drop_last=drop_last)
        sampler.set_epoch(epoch)
        steps = list(sampler)
        assert len(steps) == len(sampler)
        per_rank.append(steps)
    return per_rank


def _rows_seen(per_rank: list[list[SpeciesRows]]) -> dict[str, Counter]:
    seen: dict[str, Counter] = {}
    for steps in per_rank:
        for species, rows in steps:
            seen.setdefault(species, Counter()).update(rows)
    return seen


def test_two_ranks_cover_every_row_once_with_same_species_per_step():
    """7 and 3 rows, batch 2, two ranks: one species per step on both ranks, disjoint rows, full coverage."""
    per_rank = _rank_steps(SIZES, batch_size=2, world=2)

    assert [len(steps) for steps in per_rank] == [3, 3]  # human ceil(7/4)=2, mouse ceil(3/4)=1
    for rank0, rank1 in zip(*per_rank, strict=True):
        assert rank0.species == rank1.species
        assert not set(rank0.rows) & set(rank1.rows)
        assert 1 <= len(rank0.rows) <= 2 and 1 <= len(rank1.rows) <= 2
    seen = _rows_seen(per_rank)
    for species, size in SIZES.items():
        assert seen[species] == Counter(range(size)), species  # every row exactly once
    assert Counter(step.species for step in per_rank[0]) == {"human": 2, "mouse": 1}
    assert SingleSpecieStepSampler(SIZES, 2, 42, num_replicas=2, rank=0).dropped_rows_per_species() == {
        "human": 0,
        "mouse": 0,
    }


def test_single_process_visits_every_row_once():
    (steps,) = _rank_steps(SIZES, batch_size=2, world=1)
    assert [len(step.rows) for step in steps if step.species == "human"].count(2) == 3
    assert _rows_seen([steps]) == {species: Counter(range(size)) for species, size in SIZES.items()}


def test_order_replays_for_same_seed_and_epoch_and_changes_otherwise():
    sizes = {"human": 40, "mouse": 24}
    first = _rank_steps(sizes, batch_size=2, world=2)
    assert first == _rank_steps(sizes, batch_size=2, world=2)
    assert first != _rank_steps(sizes, batch_size=2, world=2, epoch=1)
    assert first != _rank_steps(sizes, batch_size=2, world=2, seed=7)
    # Species interleave instead of running in blocks.
    species_order = [step.species for step in first[0]]
    assert species_order != sorted(species_order) and species_order != sorted(species_order, reverse=True)


def _assert_each_row_at_most_once(per_rank, sizes, left_out):
    seen = _rows_seen(per_rank)
    for species, size in sizes.items():
        counts = seen.get(species, Counter())
        assert set(counts.values()) <= {1}, (species, counts)  # no row repeats within an epoch
        assert set(counts) <= set(range(size))
        assert size - len(counts) == left_out[species], species


@pytest.mark.parametrize("seed", [3, 42])
def test_tail_smaller_than_world_is_dropped_not_padded(seed):
    """5 rows, batch 1, two ranks: two steps, four rows exactly once, the fifth left out."""
    per_rank = _rank_steps({"human": 5}, batch_size=1, world=2, seed=seed)
    assert [len(steps) for steps in per_rank] == [2, 2]
    for rank0, rank1 in zip(*per_rank, strict=True):
        assert len(rank0.rows) == len(rank1.rows) == 1
    _assert_each_row_at_most_once(per_rank, {"human": 5}, {"human": 1})
    sampler = SingleSpecieStepSampler({"human": 5}, 1, seed, num_replicas=2, rank=0)
    assert sampler.dropped_rows_per_species() == {"human": 1}
    # The left-out row changes with the epoch's permutation.
    left_out = []
    for epoch in range(6):
        seen = _rows_seen(_rank_steps({"human": 5}, batch_size=1, world=2, seed=seed, epoch=epoch))["human"]
        left_out.append(next(iter(set(range(5)) - set(seen))))
    assert len(set(left_out)) > 1


def test_drop_last_drops_steps_with_short_rank_batches():
    """7 and 3 rows, batch 2, two ranks: only human's full global batch remains; mouse gets no step."""
    per_rank = _rank_steps(SIZES, batch_size=2, world=2, drop_last=True)
    assert [len(steps) for steps in per_rank] == [1, 1]
    assert all(step.species == "human" and len(step.rows) == 2 for steps in per_rank for step in steps)
    _assert_each_row_at_most_once(per_rank, SIZES, {"human": 3, "mouse": 3})
    sampler = SingleSpecieStepSampler(SIZES, 2, 42, num_replicas=2, rank=0, drop_last=True)
    assert sampler.dropped_rows_per_species() == {"human": 3, "mouse": 3}
    # Batch 1 never has a short rank batch, so drop_last only removes tails smaller than the world.
    per_rank = _rank_steps(SIZES, batch_size=1, world=2, drop_last=True)
    _assert_each_row_at_most_once(per_rank, SIZES, {"human": 1, "mouse": 1})


def test_paired_sampler_fails_the_coverage_witness():
    """Falsifier: the default paired sampler sees only the smallest species' count of each species."""
    items = list(MultiSpecieEpochSampler(SIZES, seed=42))
    human_rows = {item["human"] for item in items}
    assert len(items) == 3
    assert human_rows != set(range(SIZES["human"]))


def test_is_a_distributed_sampler_so_lightning_keeps_it():
    sampler = SingleSpecieStepSampler(SIZES, 2, 42, num_replicas=2, rank=1)
    assert isinstance(sampler, DistributedSampler)
    sampler.set_epoch(3)
    assert sampler.epoch == 3


@pytest.mark.parametrize(
    ("sizes", "batch_size", "match"),
    [({"human": 7, "mouse": 1}, 2, "fewer training rows"), (SIZES, 0, "positive batch_size")],
)
def test_rejects_undefined_configurations(sizes, batch_size, match):
    with pytest.raises(ValueError, match=match):
        SingleSpecieStepSampler(sizes, batch_size, 42, num_replicas=2, rank=0)


@pytest.mark.parametrize("drop_last", [False, True])
@pytest.mark.parametrize("world", [1, 2, 3])
@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_arithmetic_counts_match_the_rows_the_steps_yield(batch_size, world, drop_last):
    """``len`` and the left-out counts are computed without index arrays; check them against the yielded rows."""
    for size in range(world, 14):
        sizes = {"human": size}
        per_rank = _rank_steps(sizes, batch_size, world, drop_last=drop_last)
        sampler = SingleSpecieStepSampler(sizes, batch_size, 42, num_replicas=world, rank=0, drop_last=drop_last)
        seen = sum(_rows_seen(per_rank).get("human", Counter()).values())
        assert sampler.dropped_rows_per_species() == {"human": size - seen}, size
        assert sampler.steps_per_species() == {"human": len(per_rank[0])}, size
        assert all(rows for steps in per_rank for _, rows in steps), size  # no rank is ever given an empty batch
