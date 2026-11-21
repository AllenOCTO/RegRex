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


def test_last_batch_smaller_than_world_is_padded_from_an_earlier_step():
    """5 rows, batch 1, two ranks: the third step pads rank 1 with a row from an earlier step."""
    per_rank = _rank_steps({"human": 5}, batch_size=1, world=2)
    assert [len(steps) for steps in per_rank] == [3, 3]
    for rank0, rank1 in zip(*per_rank, strict=True):
        assert len(rank0.rows) == len(rank1.rows) == 1
        assert rank0.rows != rank1.rows
    seen = _rows_seen(per_rank)["human"]
    assert set(seen) == set(range(5)) and sum(seen.values()) == 6  # one repeat (world - 1 at most)


def test_drop_last_drops_steps_with_short_rank_batches():
    per_rank = _rank_steps(SIZES, batch_size=2, world=2, drop_last=True)
    assert [len(steps) for steps in per_rank] == [1, 1]  # only human's first full global batch
    assert all(len(step.rows) == 2 for steps in per_rank for step in steps)
    # Batch 1 never has a short rank batch, so drop_last keeps full coverage (published Borzoi datamodule).
    seen = _rows_seen(_rank_steps(SIZES, batch_size=1, world=2, drop_last=True))
    assert all(set(seen[species]) == set(range(size)) for species, size in SIZES.items())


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
