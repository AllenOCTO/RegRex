"""Tests for configurable inference fill strategies."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pytest
import torch
from pyfaidx import Fasta

from regrex.utils.fill_strategies import (
    FILL_STRATEGIES,
    FillConfig,
    compute_placement_pads,
    fill_design_to_length,
)
from regrex.utils.sequence_encoding import ONEHOT_N, ONEHOT_PAD, indices_to_seq, seq_to_indices, to_one_hot


def _onehot_design(indices: torch.Tensor) -> torch.Tensor:
    """(B, L) int -> (B, L, 4) float one-hot."""
    return torch.nn.functional.one_hot(indices, num_classes=4).float()


def _dinuc_counts(onehot: torch.Tensor) -> dict[tuple[int, int], int]:
    """Count dinucleotides in a single (L, 4) one-hot tensor."""
    idx = onehot.argmax(dim=-1).tolist()
    counts: dict[tuple[int, int], int] = {}
    for a, b in zip(idx[:-1], idx[1:], strict=False):
        counts[(a, b)] = counts.get((a, b), 0) + 1
    return counts


@pytest.fixture
def synthetic_genome():
    """A small FASTA with a deterministic sequence; yields (Fasta, seq_str, length)."""
    rng = np.random.default_rng(0)
    seq = "".join("ACGT"[i] for i in rng.integers(0, 4, size=2000))
    with NamedTemporaryFile(mode="w", suffix=".fasta", delete=False) as f:
        f.write(">chr1\n")
        f.write(seq + "\n")
        path = f.name
    try:
        yield Fasta(path), seq, len(seq)
    finally:
        Path(path).unlink(missing_ok=True)
        Path(path + ".fai").unlink(missing_ok=True)


class TestShapesAndValidity:
    @pytest.mark.parametrize("strategy", ["pad_token", "N", "random", "dinucleotide_shuffle"])
    def test_shape_and_onehot_validity(self, strategy):
        design = _onehot_design(torch.randint(0, 4, (2, 256)))
        padded, mask = fill_design_to_length(
            design, target_length=1024, bin_size=128, config=FillConfig(strategy=strategy, seed=0)
        )
        assert padded.shape == (2, 1024, 4)
        assert mask.shape == (2, 1024)
        # Design region is preserved exactly in the centre.
        torch.testing.assert_close(padded[:, 384:640, :], design)

    def test_pad_token_and_n_fill_values(self):
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        pad_padded, _ = fill_design_to_length(design, 1024, 128, FillConfig(strategy="pad_token"))
        n_padded, _ = fill_design_to_length(design, 1024, 128, FillConfig(strategy="N"))
        torch.testing.assert_close(pad_padded[0, 0], torch.tensor(ONEHOT_PAD))
        torch.testing.assert_close(n_padded[0, 0], torch.tensor(ONEHOT_N))

    def test_unknown_strategy_raises(self):
        design = _onehot_design(torch.randint(0, 4, (1, 128)))
        with pytest.raises(ValueError, match="Unknown fill strategy"):
            fill_design_to_length(design, 1024, 128, FillConfig(strategy="bogus"))

    def test_all_registry_keys_callable(self):
        assert set(FILL_STRATEGIES) == {
            "pad_token",
            "N",
            "random",
            "dinucleotide_shuffle",
            "genomic",
            "quiet_locus",
        }


class TestContentMask:
    def test_center_placement_mask(self):
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        _, mask = fill_design_to_length(design, 1024, 128, FillConfig(placement="center"))
        assert int(mask.sum()) == 256
        true_idx = torch.where(mask[0])[0]
        assert int(true_idx.min()) == 384 and int(true_idx.max()) == 639

    def test_left_and_right_placement_mask(self):
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        _, left_mask = fill_design_to_length(design, 1024, 128, FillConfig(placement="left"))
        _, right_mask = fill_design_to_length(design, 1024, 128, FillConfig(placement="right"))
        assert torch.where(left_mask[0])[0].min() == 0
        assert torch.where(right_mask[0])[0].max() == 1023

    def test_noncenter_placement_flush_to_edge_with_inner_gap(self):
        # 300 bp design (not a multiple of bin_size 128): the sub-bin inner gap must
        # sit on the far side so the insert stays flush to the requested edge.
        design = _onehot_design(torch.randint(0, 4, (1, 300)))
        _, left_mask = fill_design_to_length(design, 1024, 128, FillConfig(strategy="N", placement="left"))
        _, right_mask = fill_design_to_length(design, 1024, 128, FillConfig(strategy="N", placement="right"))
        assert int(torch.where(left_mask[0])[0].min()) == 0
        assert int(torch.where(right_mask[0])[0].max()) == 1023
        assert int(left_mask.sum()) == 300 and int(right_mask.sum()) == 300

    def test_inner_gap_marked_as_fill(self):
        # 300 bp design, bin_size 128 -> adjusted 384, inner gap 84 filled with N and masked out.
        design = _onehot_design(torch.randint(0, 4, (1, 300)))
        padded, mask = fill_design_to_length(design, 1024, 128, FillConfig(strategy="pad_token"))
        assert int(mask.sum()) == 300  # only the real insert, not the inner gap
        # The inner gap positions must be N, not pad_token.
        insert_start = int(torch.where(mask[0])[0].min())
        torch.testing.assert_close(padded[0, insert_start - 1], torch.tensor(ONEHOT_N))


class TestReproducibility:
    def test_random_seed_reproducible(self):
        design = _onehot_design(torch.randint(0, 4, (2, 256)))
        a, _ = fill_design_to_length(design, 1024, 128, FillConfig(strategy="random", seed=7))
        b, _ = fill_design_to_length(design, 1024, 128, FillConfig(strategy="random", seed=7))
        c, _ = fill_design_to_length(design, 1024, 128, FillConfig(strategy="random", seed=8))
        torch.testing.assert_close(a, b)
        assert not torch.equal(a, c)

    def test_random_unseeded_varies(self):
        # Without a seed, repeated random fills must differ (a fresh torch.Generator
        # is otherwise deterministic, which would silently repeat "random" flanks).
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        a, _ = fill_design_to_length(design, 1024, 128, FillConfig(strategy="random", seed=None))
        b, _ = fill_design_to_length(design, 1024, 128, FillConfig(strategy="random", seed=None))
        assert not torch.equal(a, b)

    def test_dinuc_seed_reproducible(self):
        design = _onehot_design(torch.randint(0, 4, (1, 64)))
        a, _ = fill_design_to_length(design, 256, 1, FillConfig(strategy="dinucleotide_shuffle", seed=3))
        b, _ = fill_design_to_length(design, 256, 1, FillConfig(strategy="dinucleotide_shuffle", seed=3))
        torch.testing.assert_close(a, b)


class TestDinucleotideComposition:
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
    def test_cuda_design_returns_cuda_fill(self):
        design = _onehot_design(torch.randint(0, 4, (1, 64))).cuda()

        padded, mask = fill_design_to_length(
            design,
            192,
            1,
            FillConfig(strategy="dinucleotide_shuffle", seed=1),
        )

        assert padded.device.type == "cuda"
        assert mask.device.type == "cuda"

    def test_flank_preserves_dinucleotide_composition(self):
        # design_len=64, bin_size=1 -> no inner gap; target=192 -> left_pad=right_pad=64,
        # so each flank is exactly one full dinucleotide shuffle of the design.
        design = _onehot_design(torch.randint(0, 4, (1, 64)))
        padded, mask = fill_design_to_length(design, 192, 1, FillConfig(strategy="dinucleotide_shuffle", seed=1))
        insert = torch.where(mask[0])[0]
        assert int(insert.min()) == 64 and int(insert.max()) == 127
        left_flank = padded[0, :64]
        design_block = padded[0, 64:128]
        assert _dinuc_counts(left_flank) == _dinuc_counts(design_block)

    def test_flank_stream_is_copies_in_order_truncated_then_split(self):
        # design 64 bp, target 264 -> 100 + 100 bp flanks: ceil(200 / 64) = 4 copies, the
        # fourth truncated to 8 bp. Left then right flank is the stream in copy order.
        design = _onehot_design(torch.randint(0, 4, (1, 64), generator=torch.Generator().manual_seed(2)))
        padded, mask = fill_design_to_length(design, 264, 1, FillConfig(strategy="dinucleotide_shuffle", seed=4))
        assert padded.dtype == design.dtype and int(mask[0].sum()) == 64
        stream = torch.cat([padded[0, :100], padded[0, 164:]])
        design_idx = design[0].argmax(-1)
        blocks = [stream[i : i + 64] for i in (0, 64, 128)]
        for block in blocks:
            assert _dinuc_counts(block) == _dinuc_counts(design[0])
            assert (int(block[0].argmax()), int(block[-1].argmax())) == (int(design_idx[0]), int(design_idx[-1]))
        assert int(stream[192].argmax()) == int(design_idx[0])  # truncated fourth copy starts a shuffle
        assert len({tuple(block.argmax(-1).tolist()) for block in blocks}) == 3  # independent copies

    def test_flanks_keep_n_and_padding_and_shuffle_runs_between_them(self):
        # 20 bp design: run AACGTTGCAA, N, run CCGGTAT, then two padding positions. Target 60
        # -> 20 + 20 bp flanks, each one full shuffle of the design.
        design = torch.tensor(
            [[float(c == b) for c in "ACGT"] for b in "AACGTTGCAA"]
            + [ONEHOT_N]
            + [[float(c == b) for c in "ACGT"] for b in "CCGGTAT"]
            + [ONEHOT_PAD, ONEHOT_PAD]
        ).unsqueeze(0)
        padded, mask = fill_design_to_length(design, 60, 1, FillConfig(strategy="dinucleotide_shuffle", seed=0))
        assert int(mask[0].sum()) == 20
        for flank in (padded[0, :20], padded[0, 40:]):
            torch.testing.assert_close(flank[10], torch.tensor(ONEHOT_N))
            torch.testing.assert_close(flank[18:], torch.tensor([ONEHOT_PAD, ONEHOT_PAD]))
            for run in (slice(0, 10), slice(11, 18)):
                assert _dinuc_counts(flank[run]) == _dinuc_counts(design[0, run])

    def test_all_n_design_gives_n_flanks(self):
        design = torch.zeros(1, 8, 4)
        padded, _ = fill_design_to_length(design, 24, 1, FillConfig(strategy="dinucleotide_shuffle", seed=0))
        torch.testing.assert_close(padded, torch.zeros(1, 24, 4))

    def test_positions_outside_source_mask_become_padding_in_flanks(self):
        design = _onehot_design(torch.randint(0, 4, (1, 16), generator=torch.Generator().manual_seed(6)))
        source_mask = torch.ones(1, 16, dtype=torch.bool)
        source_mask[:, 12:] = False
        padded, _ = fill_design_to_length(
            design, 48, 1, FillConfig(strategy="dinucleotide_shuffle", seed=0), source_mask=source_mask
        )
        for flank in (padded[0, :16], padded[0, 32:]):
            torch.testing.assert_close(flank[12:], torch.tensor([ONEHOT_PAD] * 4))
            assert _dinuc_counts(flank[:12]) == _dinuc_counts(design[0, :12])
        torch.testing.assert_close(padded[0, 16:32], design[0])

    def test_seed_changes_flanks_and_dtype_is_kept(self):
        design = _onehot_design(torch.randint(0, 4, (2, 64), generator=torch.Generator().manual_seed(3))).double()
        a, _ = fill_design_to_length(design, 192, 1, FillConfig(strategy="dinucleotide_shuffle", seed=1))
        b, _ = fill_design_to_length(design, 192, 1, FillConfig(strategy="dinucleotide_shuffle", seed=2))
        assert a.dtype == torch.float64
        assert not torch.equal(a[:, :64], b[:, :64])
        torch.testing.assert_close(a[:, 64:128], design)

    def test_unseeded_fill_draws_its_seed_from_the_context_generator(self, caplog):
        from regrex.utils.fill_strategies import FillContext

        design = _onehot_design(torch.randint(0, 4, (1, 32), generator=torch.Generator().manual_seed(5)))

        def context(seed, generator):
            return FillContext(design, 40, 40, design.device, design.dtype, generator, seed, {})

        reference = torch.Generator().manual_seed(9)
        drawn_seed = int(torch.randint(0, 2**32, (1,), generator=reference))
        generator = torch.Generator().manual_seed(9)
        unseeded = FILL_STRATEGIES["dinucleotide_shuffle"](context(None, generator))
        seeded = FILL_STRATEGIES["dinucleotide_shuffle"](context(drawn_seed, torch.Generator()))
        assert all(torch.equal(u, s) for u, s in zip(unseeded, seeded, strict=True))
        assert torch.equal(
            torch.randint(0, 2**32, (1,), generator=generator), torch.randint(0, 2**32, (1,), generator=reference)
        )
        with caplog.at_level("WARNING"):
            fill_design_to_length(design, 112, 1, FillConfig(strategy="dinucleotide_shuffle", seed=None))
        assert "not reproducible" in caplog.text


class TestGenomicAndQuietLocus:
    def test_genomic_flanks_from_fasta(self, synthetic_genome):
        genome, seq, chrom_len = synthetic_genome
        # design occupies genomic [start, end); centre placement pads 384 each side.
        start, end = 500, 500 + 256
        design = _onehot_design(torch.from_numpy(seq_to_indices(seq[start:end]).astype(np.int64)).unsqueeze(0))
        cfg = FillConfig(
            strategy="genomic",
            strategy_kwargs={"genome": genome, "chrom": "chr1", "start": start, "end": end, "chrom_length": chrom_len},
        )
        padded, mask = fill_design_to_length(design, 1024, 128, cfg)
        # Left flank should equal the 384 bp immediately upstream of `start`.
        left_flank = padded[0, :384]
        expected = torch.from_numpy(to_one_hot(seq_to_indices(seq[start - 384 : start]))).float()
        torch.testing.assert_close(left_flank, expected)

    def test_genomic_per_sequence_coords(self, synthetic_genome):
        genome, seq, chrom_len = synthetic_genome
        # Two designs at different loci, each extended from its own coordinates.
        loci = [(500, 756), (1000, 1256)]
        design = torch.stack(
            [torch.from_numpy(to_one_hot(seq_to_indices(seq[s:e]))).float() for s, e in loci]
        )  # (2, 256, 4)
        cfg = FillConfig(
            strategy="genomic",
            strategy_kwargs={
                "genome": genome,
                "chrom": ["chr1", "chr1"],
                "start": [loci[0][0], loci[1][0]],
                "end": [loci[0][1], loci[1][1]],
                "chrom_length": chrom_len,
            },
        )
        padded, _ = fill_design_to_length(design, 1024, 128, cfg)
        for i, (s, _e) in enumerate(loci):
            expected = torch.from_numpy(to_one_hot(seq_to_indices(seq[s - 384 : s]))).float()
            torch.testing.assert_close(padded[i, :384], expected)

    def test_genomic_coord_batch_mismatch_raises(self, synthetic_genome):
        genome, _, _ = synthetic_genome
        design = _onehot_design(torch.randint(0, 4, (2, 256)))
        cfg = FillConfig(
            strategy="genomic",
            strategy_kwargs={"genome": genome, "chrom": "chr1", "start": [1, 2, 3], "end": [4, 5, 6]},
        )
        with pytest.raises(ValueError, match="entries but the batch has"):
            fill_design_to_length(design, 1024, 128, cfg)

    def test_genomic_reversed_interval_raises(self, synthetic_genome):
        genome, _, _ = synthetic_genome
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        cfg = FillConfig(
            strategy="genomic",
            strategy_kwargs={"genome": genome, "chrom": "chr1", "start": 800, "end": 500},
        )
        with pytest.raises(ValueError, match="invalid interval"):
            fill_design_to_length(design, 1024, 128, cfg)

    def test_genomic_interval_must_match_design_length(self, synthetic_genome):
        genome, _, _ = synthetic_genome
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        cfg = FillConfig(
            strategy="genomic",
            strategy_kwargs={"genome": genome, "chrom": "chr1", "start": 500, "end": 800},
        )
        with pytest.raises(ValueError, match="does not match design length"):
            fill_design_to_length(design, 1024, 128, cfg)

    def test_genomic_requires_coords(self):
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        with pytest.raises(ValueError, match="requires strategy_kwargs"):
            fill_design_to_length(design, 1024, 128, FillConfig(strategy="genomic", strategy_kwargs={"chrom": "chr1"}))

    def test_quiet_locus_contiguous_block(self, synthetic_genome):
        genome, seq, _ = synthetic_genome
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        cfg = FillConfig(strategy="quiet_locus", strategy_kwargs={"genome": genome, "chrom": "chr1", "start": 0})
        padded, _ = fill_design_to_length(design, 1024, 128, cfg)
        # left_pad=right_pad=384; the fill block is the first 768 bp of the region.
        block = torch.from_numpy(to_one_hot(seq_to_indices(seq[:768]))).float()
        torch.testing.assert_close(padded[0, :384], block[:384])

    def test_quiet_locus_too_short_raises(self, synthetic_genome):
        genome, _, _ = synthetic_genome
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        cfg = FillConfig(strategy="quiet_locus", strategy_kwargs={"genome": genome, "chrom": "chr1", "start": 1900})
        with pytest.raises(ValueError, match="too short|supplies"):
            fill_design_to_length(design, 1024, 128, cfg)

    def test_quiet_locus_end_exact_length_succeeds(self, synthetic_genome):
        genome, _, _ = synthetic_genome
        design = _onehot_design(torch.randint(0, 4, (1, 256)))  # total fill = 768
        cfg = FillConfig(
            strategy="quiet_locus", strategy_kwargs={"genome": genome, "chrom": "chr1", "start": 0, "end": 768}
        )
        padded, _ = fill_design_to_length(design, 1024, 128, cfg)
        assert padded.shape == (1, 1024, 4)

    def test_quiet_locus_end_too_short_raises_even_without_seed(self, synthetic_genome):
        # `end` bounds the region regardless of seeding: a region shorter than the fill raises.
        genome, _, _ = synthetic_genome
        design = _onehot_design(torch.randint(0, 4, (1, 256)))
        cfg = FillConfig(
            strategy="quiet_locus",
            seed=None,
            strategy_kwargs={"genome": genome, "chrom": "chr1", "start": 0, "end": 700},  # 700 < 768
        )
        with pytest.raises(ValueError, match="supplies"):
            fill_design_to_length(design, 1024, 128, cfg)


class TestPlacementPads:
    def test_center_left_right_pads(self):
        assert compute_placement_pads(256, 1024, 128, "center") == (256, 384, 384)
        assert compute_placement_pads(256, 1024, 128, "left") == (256, 0, 768)
        assert compute_placement_pads(256, 1024, 128, "right") == (256, 768, 0)

    def test_bad_placement_raises(self):
        with pytest.raises(ValueError, match="Unknown placement"):
            compute_placement_pads(256, 1024, 128, "middle")

    def test_design_too_long_raises(self):
        with pytest.raises(ValueError, match="exceeds target length"):
            compute_placement_pads(2048, 1024, 128, "center")


def test_indices_seq_roundtrip_sanity():
    # Guard the helper used above: seq_to_indices/indices_to_seq round-trip.
    assert indices_to_seq(seq_to_indices("ACGTN")) == "ACGTN"
