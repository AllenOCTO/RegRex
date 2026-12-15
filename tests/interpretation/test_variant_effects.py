"""The library scoring path takes a BaseModel directly and is what the public API returns."""

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

import regrex
from regrex.data.inputs.variant_data import VariantData
from regrex.inference_tasks.variant_effects import run_variant_effects
from regrex.interpretation.variant_effects import (
    VariantEffects,
    VariantProfiles,
    predict_variant_effects,
    predict_variant_profiles,
    variant_bin_windows,
)
from regrex.models.base import ModelConstraints
from regrex.utils.sequence_encoding import NUC_TO_IDX, PADDING_INDEX, reverse_complement
from tests.interpretation.conftest import ConvScalarModel

SEQ_LEN = 32


def _variants() -> VariantData:
    ref = torch.tensor([[0, 1, 2, 3] * 8, [3, 2, 1, 0] * 8], dtype=torch.long)
    alt = ref.clone()
    alt[:, 15] = (alt[:, 15] + 1) % 4
    return VariantData(ref, alt, pd.DataFrame({"variant_id": ["a", "b"]}))


def test_scores_a_base_model_and_matches_the_public_api():
    torch.manual_seed(0)
    model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=3).eval()

    effects = predict_variant_effects(model, _variants(), tracks=[2, 0], reduce_bins="mean", batch_size=1)

    with torch.no_grad():
        expected_ref = model(_variants().wt_sequences).mean(dim=1)[:, [2, 0]]
        expected_alt = model(_variants().alt_sequences).mean(dim=1)[:, [2, 0]]
    assert isinstance(effects, VariantEffects)
    assert effects.tracks == ("track_2", "track_0")
    np.testing.assert_allclose(effects.reference, expected_ref.numpy(), rtol=1e-5)
    np.testing.assert_allclose(effects.delta, (expected_alt - expected_ref).numpy(), rtol=1e-5, atol=1e-7)

    public = regrex.score_variants(
        regrex.Model.from_module(model), _variants(), tracks=[2, 0], reduce_bins="mean", batch_size=1
    )
    assert regrex.VariantEffects is VariantEffects
    np.testing.assert_array_equal(public.delta, effects.delta)
    pd.testing.assert_frame_equal(public.to_dataframe(), effects.to_dataframe())


def test_window_length_must_match_the_model():
    model = ConvScalarModel(seq_len=SEQ_LEN * 2, num_tracks=1).eval()
    with pytest.raises(ValueError, match="differs from model input length"):
        predict_variant_effects(model, _variants())


class _ProfileModel(ConvScalarModel):
    """conv → ReLU → dropout → 4 bp bins → central 4 of 8 bins → head: ``(B, 4, C)`` over input positions [8, 24)."""

    BIN_SIZE = 4
    OUTPUT_BINS = 4

    def __init__(self, seq_len: int, num_tracks: int) -> None:
        super().__init__(seq_len=seq_len, num_tracks=num_tracks)
        self.dropout = torch.nn.Dropout(0.5)  # inactive in evaluation mode

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.activation(self.conv(x.transpose(1, 2))))  # (B, n_filters, L)
        h = torch.nn.functional.avg_pool1d(h, self.BIN_SIZE)  # (B, n_filters, L / 4)
        first = (h.shape[-1] - self.OUTPUT_BINS) // 2
        return self.head(h[:, :, first : first + self.OUTPUT_BINS].transpose(1, 2))  # (B, 4, C)

    @property
    def bin_size(self) -> int:
        return self.BIN_SIZE

    @property
    def output_bins(self) -> int:
        return self.OUTPUT_BINS


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_runner_and_api_reduce_half_precision_profiles_in_float32(tmp_path, dtype):
    class HalfProfile(_ProfileModel):
        def forward(self, x):
            # The one-unit per-bin effect has a mean of one third over the selected bins.
            output = torch.full((len(x), self.output_bins, 2), 64.0, dtype=dtype, device=x.device)
            output[:, 2, 1] += (x[:, SEQ_LEN // 2] == NUC_TO_IDX["T"]).to(dtype)
            return output

    model = HalfProfile(seq_len=SEQ_LEN, num_tracks=2)
    fasta = tmp_path / "toy.fa"
    fasta.write_text(">chrToy\n" + "ACGT" * SEQ_LEN + "\n")
    table = tmp_path / "variants.tsv"
    table.write_text("variant\nchrToy:64:T:A\n")
    cfg = OmegaConf.create(
        {
            "plot": {"dpi": 50},
            "variant_effects": {
                "gwas_file": str(table),
                "fasta_file": str(fasta),
                "variant_col": "variant",
                "bins": [1, 4],
                "reduce_bins": "mean",
                "plot_top_n": 0,
            },
        }
    )
    variants = VariantData.from_tsv(table, fasta, input_length=SEQ_LEN, variant_col="variant")
    public_model = regrex.Model.from_module(model)
    with pytest.raises(ValueError, match="Choose tracks"):
        regrex.score_variants(public_model, variants)
    with pytest.raises(ValueError, match="Choose tracks"):
        run_variant_effects(model, cfg, tmp_path)

    cfg.variant_effects.target_idx = "track_1"
    run_variant_effects(model, cfg, tmp_path)
    frame = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
    effects = regrex.score_variants(public_model, variants, tracks="track_1", bins=(1, 4), reduce_bins="mean")
    profiles = regrex.variant_profiles(public_model, variants, tracks="track_1")
    ref = profiles.reference[:, 1:4, 0].mean(axis=1)
    alt = profiles.alternate[:, 1:4, 0].mean(axis=1)
    for column, actual, expected in (
        ("ref", effects.reference, ref),
        ("alt", effects.alternate, alt),
        ("delta", effects.delta, alt - ref),
    ):
        np.testing.assert_allclose(actual[:, 0], expected)
        np.testing.assert_allclose(frame[f"{column}_track_1"], expected)


class _MaskProfileModel(_ProfileModel):
    """A profile model whose predictions depend on the biological content mask."""

    consumes_content_mask = True

    def __init__(self) -> None:
        super().__init__(seq_len=SEQ_LEN, num_tracks=1)
        self.seen_masks: list[torch.Tensor] = []

    def forward(self, x: torch.Tensor, content_mask: torch.Tensor | None = None) -> torch.Tensor:
        assert content_mask is not None
        self.seen_masks.append(content_mask.clone())
        position = torch.arange(SEQ_LEN, device=x.device, dtype=torch.float32)
        mask_signal = (content_mask * position).sum(dim=1).reshape(-1, 1, 1)
        return super().forward(x) + mask_signal


def test_padded_variant_scores_and_profiles_use_content_masks_across_batches():
    torch.manual_seed(0)
    model = _MaskProfileModel().eval()
    reference = ["ACGT" * 8, "ACGTN" * 5, "NACGT" * 4]
    alternate = ["TCGT" + reference[0][4:], "TCGT" + reference[1][4:], "TACGT" + reference[2][5:]]
    variants = VariantData.from_sequences(reference, alternate, input_length=SEQ_LEN)
    expected_mask = torch.arange(SEQ_LEN).unsqueeze(0) < torch.tensor([32, 25, 20]).unsqueeze(1)

    profiles = predict_variant_profiles(model, variants, batch_size=2)
    # Reference reuse scores distinct REF windows first, followed by ALT windows.
    torch.testing.assert_close(model.seen_masks[0], expected_mask[[0, 1, 2, 0]])
    torch.testing.assert_close(model.seen_masks[1], expected_mask[[1, 2]])
    assert expected_mask[1, 24] and expected_mask[2, 0]  # biological N remains content

    with torch.no_grad():
        expected_ref = torch.cat(
            [model(variants.wt_sequences[row : row + 1], expected_mask[row : row + 1]) for row in range(3)]
        )
        expected_alt = torch.cat(
            [model(variants.alt_sequences[row : row + 1], expected_mask[row : row + 1]) for row in range(3)]
        )
    torch.testing.assert_close(torch.from_numpy(profiles.reference), expected_ref)
    torch.testing.assert_close(torch.from_numpy(profiles.alternate), expected_alt)

    model.seen_masks.clear()
    effects = predict_variant_effects(model, variants, batch_size=2, reduce_bins="mean")
    torch.testing.assert_close(model.seen_masks[0], expected_mask[[0, 1, 2, 0]])
    torch.testing.assert_close(model.seen_masks[1], expected_mask[[1, 2]])
    torch.testing.assert_close(torch.from_numpy(effects.reference), expected_ref.mean(dim=1))
    torch.testing.assert_close(torch.from_numpy(effects.alternate), expected_alt.mean(dim=1))


def test_profiles_hold_every_output_bin_of_the_selected_tracks():
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=3).eval()

    profiles = predict_variant_profiles(model, _variants(), tracks=[2, 0], batch_size=1)

    with torch.no_grad():
        expected_ref = model(_variants().wt_sequences)[:, :, [2, 0]]  # (N, output_bins, C)
        expected_alt = model(_variants().alt_sequences)[:, :, [2, 0]]
    assert isinstance(profiles, VariantProfiles)
    assert profiles.reference.shape == (2, 4, 2)
    assert profiles.tracks == ("track_2", "track_0")
    assert profiles.variants["variant_id"].tolist() == ["a", "b"]
    np.testing.assert_allclose(profiles.reference, expected_ref.numpy(), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(profiles.alternate, expected_alt.numpy(), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(profiles.delta, (expected_alt - expected_ref).numpy(), rtol=1e-4, atol=1e-7)


@pytest.mark.parametrize("reduce_bins", ["sum", "mean"])
def test_profiles_reduce_to_the_scored_effects(reduce_bins):
    """Both results come from one prediction path, so reducing a profile gives the score."""
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=2).eval()

    profiles = predict_variant_profiles(model, _variants(), tracks=[0, 1])
    effects = predict_variant_effects(model, _variants(), tracks=[0, 1], reduce_bins=reduce_bins, bins=(1, 3))

    reduced = getattr(profiles.reference[:, 1:3], reduce_bins)(axis=1)
    np.testing.assert_allclose(effects.reference, reduced, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(
        effects.delta, getattr(profiles.delta[:, 1:3], reduce_bins)(axis=1), rtol=1e-4, atol=1e-7
    )


def test_profiles_are_predicted_in_evaluation_mode_and_keep_the_model_modes():
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=1).train()
    model.conv.eval()  # a partially frozen layout must come back as it was
    modes = {name: child.training for name, child in model.named_modules()}

    profiles = predict_variant_profiles(model, _variants())

    assert {name: child.training for name, child in model.named_modules()} == modes
    expected = predict_variant_profiles(model.eval(), _variants())
    np.testing.assert_allclose(profiles.reference, expected.reference)


def test_profiles_of_no_variants_are_empty_and_tracks_are_validated():
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=2).eval()
    empty = VariantData(
        torch.empty((0, SEQ_LEN), dtype=torch.long), torch.empty((0, SEQ_LEN), dtype=torch.long), pd.DataFrame()
    )

    assert predict_variant_profiles(model, empty, tracks=0).reference.shape == (0, 4, 1)
    with pytest.raises(ValueError, match="Choose tracks"):
        predict_variant_profiles(model, _variants())
    with pytest.raises(ValueError, match="tracks must be nonempty and unique"):
        predict_variant_profiles(model, _variants(), tracks=[0, 0])


def _effects(reference: list[list[float]], alternate: list[list[float]]) -> VariantEffects:
    ref = np.asarray(reference, dtype=np.float32)
    alt = np.asarray(alternate, dtype=np.float32)
    return VariantEffects(pd.DataFrame({"variant_id": list("ab")}), ("x", "y"), ref, alt, alt - ref)


def test_log2_fold_change_is_the_ratio_of_alt_to_ref():
    effects = _effects([[1.0, 2.0], [4.0, 1.0]], [[2.0, 2.0], [1.0, 3.0]])

    np.testing.assert_allclose(effects.log2_fold_change(), [[1.0, 0.0], [-2.0, np.log2(3.0)]], rtol=1e-6)
    np.testing.assert_allclose(effects.log2_fold_change(pseudocount=1.0)[0], [np.log2(3.0 / 2.0), 0.0], rtol=1e-6)

    frame = effects.to_dataframe(log2_fold_change=True)
    assert list(frame.columns) == [
        "variant_id",
        *("ref_x", "alt_x", "delta_x", "log2fc_x"),
        *("ref_y", "alt_y", "delta_y", "log2fc_y"),
    ]
    np.testing.assert_allclose(frame["log2fc_x"], [1.0, -2.0], rtol=1e-6)
    assert "log2fc_x" not in effects.to_dataframe().columns


@pytest.mark.parametrize(
    ("reference", "pseudocount", "match"),
    [
        ([[0.0, 2.0], [4.0, 1.0]], 0.0, "1 of 4 REF/ALT pairs are not"),
        ([[-1.0, 2.0], [4.0, 1.0]], 0.5, "Pass a larger pseudocount"),
        ([[1.0, 2.0], [4.0, 1.0]], -1.0, "pseudocount must not be negative"),
        ([[1.0, 2.0], [4.0, 1.0]], np.nan, "pseudocount must be finite"),
        ([[1.0, 2.0], [4.0, 1.0]], np.inf, "pseudocount must be finite"),
        ([[np.nan, 2.0], [4.0, 1.0]], 0.0, "not finite and positive"),
    ],
)
def test_log2_fold_change_requires_positive_predictions(reference, pseudocount, match):
    effects = _effects(reference, [[2.0, 2.0], [1.0, 3.0]])
    with pytest.raises(ValueError, match=match):
        effects.log2_fold_change(pseudocount)


def test_a_large_enough_pseudocount_makes_the_fold_change_defined():
    effects = _effects([[-1.0, 0.0], [4.0, 1.0]], [[2.0, 2.0], [1.0, 3.0]])
    np.testing.assert_allclose(effects.log2_fold_change(2.0)[0], [2.0, 1.0], rtol=1e-6)


def test_log2_fold_change_rejects_nonfinite_alternate_prediction():
    effects = _effects([[1.0, 2.0], [4.0, 1.0]], [[np.inf, 2.0], [1.0, 3.0]])
    with pytest.raises(ValueError, match="not finite and positive"):
        effects.log2_fold_change()


def test_metadata_column_named_like_a_log2_fold_change_is_rejected():
    model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=1).eval()
    variants = VariantData(
        _variants().wt_sequences, _variants().alt_sequences, pd.DataFrame({"log2fc_track_0": [1.0, 2.0]})
    )
    with pytest.raises(ValueError, match=r"already has the columns \['log2fc_track_0'\]"):
        predict_variant_effects(model, variants)


def test_skipped_records_are_counted_by_reason_and_reported_with_the_effects(tmp_path, caplog):
    fasta = tmp_path / "toy.fa"
    fasta.write_text(">chrToy\n" + "ACGT" * 16 + "\n")
    vcf = tmp_path / "toy.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chrToy,length=64>\n"
        "##contig=<ID=chrOther,length=64>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chrToy\t31\tmismatch\tA\tC\t.\tPASS\t.\n"  # the FASTA base at 31 is G
        "chrToy\t32\tkept\tT\tA\t.\tPASS\t.\n"
        "chrToy\t33\tindel\tA\tAT\t.\tPASS\t.\n"
        "chrToy\t34\tdeletion\tCG\tC\t.\tPASS\t.\n"
        "chrToy\t35\tnoalt\tG\t.\t.\tPASS\t.\n"
        "chrOther\t10\tabsent\tA\tC\t.\tPASS\t.\n"
    )
    variants = VariantData.from_vcf(vcf, fasta, input_length=SEQ_LEN)
    expected = {"reference_mismatch": 1, "not_a_snp": 3, "unknown_chromosome": 1}
    assert variants.skipped == expected
    assert variants[[0]].skipped == expected, "a selection keeps the counts of the file it came from"

    model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=1).eval()
    with caplog.at_level("WARNING"):
        effects = predict_variant_effects(model, variants)

    assert effects.variants["variant_id"].tolist() == ["kept"]
    assert effects.skipped == expected
    assert "5 input record(s) were left out" in caplog.text

    public = regrex.score_variants(regrex.Model.from_module(model), vcf, fasta=fasta)
    assert public.skipped == expected


def test_nothing_skipped_is_an_empty_mapping_and_is_not_reported(caplog):
    model = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=1).eval()
    with caplog.at_level("WARNING"):
        effects = predict_variant_effects(model, _variants())
    assert effects.skipped == {}
    assert "left out" not in caplog.text


def _variants_at(offsets: list[int]) -> VariantData:
    ref = torch.tensor([[0, 1, 2, 3] * 8] * len(offsets), dtype=torch.long)
    alt = ref.clone()
    for row, offset in enumerate(offsets):
        alt[row, offset] = (alt[row, offset] + 1) % 4
    return VariantData(ref, alt, pd.DataFrame({"variant_id": [f"v{offset}" for offset in offsets]}))


def test_variant_bin_windows_follow_the_variant_and_clip_at_the_output_edges():
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=2).eval()
    variants = _variants_at([8, 13, 23])  # output bins 0, 1 and 3

    np.testing.assert_array_equal(variant_bin_windows(model, variants, 0), [[0, 1], [1, 2], [3, 4]])
    np.testing.assert_array_equal(variant_bin_windows(model, variants, 1), [[0, 2], [0, 3], [2, 4]])


def test_variant_bin_windows_use_the_profile_bin_grid_for_an_odd_crop():
    class OddCropProfile(_ProfileModel):
        OUTPUT_BINS = 7
        constraints = ModelConstraints(output_geometry="profile", bin_size=4)

    model = OddCropProfile(seq_len=SEQ_LEN, num_tracks=1).eval()
    np.testing.assert_array_equal(variant_bin_windows(model, _variants_at([0, 4, 27]), 0), [[0, 1], [1, 2], [6, 7]])
    with pytest.raises(ValueError, match=r"outside input positions \[0, 28\)"):
        variant_bin_windows(model, _variants_at([28]), 0)


@pytest.mark.parametrize("reduce_bins", ["sum", "mean"])
def test_variant_flank_bins_reduces_over_each_variants_own_bins(reduce_bins):
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=2).eval()
    variants = _variants_at([8, 13, 23])

    effects = predict_variant_effects(
        model, variants, tracks=[1, 0], variant_flank_bins=1, reduce_bins=reduce_bins, batch_size=2
    )

    with torch.no_grad():
        ref = model(variants.wt_sequences)[:, :, [1, 0]]  # (N, output_bins, C)
        alt = model(variants.alt_sequences)[:, :, [1, 0]]
    for row, (first, last) in enumerate([(0, 2), (0, 3), (2, 4)]):
        expected_ref = getattr(ref[row, first:last], reduce_bins)(dim=0)
        expected_alt = getattr(alt[row, first:last], reduce_bins)(dim=0)
        np.testing.assert_allclose(effects.reference[row], expected_ref.numpy(), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(effects.alternate[row], expected_alt.numpy(), rtol=1e-5, atol=1e-7)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_cuda_pairs_infer_the_same_variant_windows_as_cpu_pairs():
    variants = _variants_at([8, 13, 23])
    gpu_variants = VariantData(variants.wt_sequences.cuda(), variants.alt_sequences.cuda(), variants.metadata_df)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=1)
    np.testing.assert_array_equal(variant_bin_windows(model, gpu_variants, 1), variant_bin_windows(model, variants, 1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
@pytest.mark.parametrize("predict", [predict_variant_effects, predict_variant_profiles])
def test_gpu_stored_pairs_match_cpu_pairs_when_scored(predict):
    variants = _variants_at([9, 13])
    gpu_pairs = VariantData(variants.wt_sequences.cuda(), variants.alt_sequences.cuda(), variants.metadata_df)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=1).eval()
    expected = predict(model, variants, batch_size=1)
    actual = predict(model, gpu_pairs, batch_size=1)
    np.testing.assert_allclose(actual.reference, expected.reference)
    np.testing.assert_allclose(actual.alternate, expected.alternate)


@pytest.mark.parametrize("reduce_bins", ["sum", "mean"])
def test_variant_window_excludes_nonfinite_flanks_and_accumulates_in_float32(reduce_bins):
    class HalfProfile(_ProfileModel):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # The three selected bins are finite; their sum exceeds the float16 range.
            profile = torch.tensor([float("nan"), 30000, 30000, 30000], dtype=torch.float16, device=x.device)
            return profile.view(1, self.output_bins, 1).expand(x.shape[0], -1, -1)

    model = HalfProfile(seq_len=SEQ_LEN, num_tracks=1)
    variants = _variants_at([16])
    profiles = predict_variant_profiles(model, variants)
    expected = getattr(profiles.reference[:, 1:4], reduce_bins)(axis=1)
    effects = predict_variant_effects(model, variants, variant_flank_bins=1, reduce_bins=reduce_bins)
    np.testing.assert_array_equal(effects.reference, expected)
    np.testing.assert_array_equal(effects.alternate, expected)


def test_variant_flank_bins_is_available_from_the_public_api():
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=1).eval()
    variants = _variants_at([13, 20])
    expected = predict_variant_effects(model, variants, variant_flank_bins=0)
    public = regrex.score_variants(regrex.Model.from_module(model), variants, variant_flank_bins=0)
    np.testing.assert_array_equal(public.delta, expected.delta)


def test_variant_flank_bins_rejects_inputs_it_cannot_place():
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=1).eval()

    with pytest.raises(ValueError, match=r"1 of 2 variant\(s\) lie outside input positions \[8, 24\)"):
        predict_variant_effects(model, _variants_at([4, 16]), variant_flank_bins=0)
    with pytest.raises(ValueError, match="bins or variant_flank_bins, not both"):
        predict_variant_effects(model, _variants_at([16]), bins=(0, 2), variant_flank_bins=0)
    with pytest.raises(ValueError, match="must not be negative"):
        predict_variant_effects(model, _variants_at([16]), variant_flank_bins=-1)

    same = torch.tensor([[0, 1, 2, 3] * 8], dtype=torch.long)
    with pytest.raises(ValueError, match="identical REF and ALT windows"):
        predict_variant_effects(model, VariantData(same, same.clone(), pd.DataFrame(index=[0])), variant_flank_bins=0)


def _panel(seq_len: int = SEQ_LEN) -> VariantData:
    """Every substitution at two positions of one reference window, then one variant on another window."""
    reference = torch.randint(0, 4, (seq_len,), generator=torch.Generator().manual_seed(0))  # not periodic
    other = reference.flip(0)
    refs, alts = [], []
    for position in (13, 18):
        for shift in (1, 2, 3):
            alt = reference.clone()
            alt[position] = (alt[position] + shift) % 4
            refs.append(reference)
            alts.append(alt)
    alt = other.clone()
    alt[16] = (alt[16] + 1) % 4
    refs.append(other)
    alts.append(alt)
    return VariantData(torch.stack(refs), torch.stack(alts), pd.DataFrame({"variant_id": range(len(refs))}))


def _forwarded_rows(model: torch.nn.Module) -> list[int]:
    """Record the batch size of every forward pass of ``model``."""
    seen: list[int] = []
    model.register_forward_pre_hook(lambda _module, inputs: seen.append(len(inputs[0])))
    return seen


def _one_at_a_time(model: torch.nn.Module, variants: VariantData, **options) -> VariantEffects:
    parts = [predict_variant_effects(model, variants[[row]], **options) for row in range(len(variants))]
    return VariantEffects(
        variants.metadata_df,
        parts[0].tracks,
        np.concatenate([part.reference for part in parts]),
        np.concatenate([part.alternate for part in parts]),
        np.concatenate([part.delta for part in parts]),
    )


def test_variants_on_one_reference_window_share_its_prediction():
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=2).eval()
    panel = _panel()
    expected = _one_at_a_time(model, panel, tracks=[0, 1])
    seen = _forwarded_rows(model)

    effects = predict_variant_effects(model, panel, tracks=[0, 1], batch_size=2)

    assert sum(seen) == 2 + len(panel), "two distinct reference windows and every alternate window"
    assert max(seen) <= 4, "a pass holds at most 2 * batch_size windows"
    np.testing.assert_allclose(effects.reference, expected.reference, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(effects.alternate, expected.alternate, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(effects.delta, expected.delta, rtol=1e-4, atol=1e-7)


def test_a_shared_reference_window_is_scored_once_per_bin_window():
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=2).eval()
    panel = _panel()  # positions 13 and 18 fall in different output bins of the same reference window
    expected = _one_at_a_time(model, panel, tracks=[0, 1], variant_flank_bins=0)
    seen = _forwarded_rows(model)

    effects = predict_variant_effects(model, panel, tracks=[0, 1], variant_flank_bins=0)

    assert sum(seen) == 3 + len(panel), "one reference per (window, bins) pair"
    np.testing.assert_allclose(effects.reference, expected.reference, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(effects.alternate, expected.alternate, rtol=1e-5, atol=1e-7)
    assert not np.allclose(effects.reference[0], effects.reference[3]), "the two bins should differ"


def test_reverse_complement_averages_half_precision_profiles_without_overflow():
    class HalfProfile(_ProfileModel):
        def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
            return x.new_full((len(x), self.output_bins, 1), 44800, dtype=torch.float16)

    model = HalfProfile(seq_len=SEQ_LEN, num_tracks=1).eval()
    variants = _variants_at([16])
    profiles = predict_variant_profiles(model, variants, average_reverse_complement=True)
    effects = predict_variant_effects(model, variants, average_reverse_complement=True)
    np.testing.assert_array_equal(profiles.reference, np.full((1, model.output_bins, 1), 44800))
    np.testing.assert_array_equal(effects.reference, profiles.reference.sum(axis=1))
    np.testing.assert_array_equal(effects.delta, np.zeros((1, 1)))


@pytest.mark.parametrize("variant_flank_bins", [None, 0])
def test_average_reverse_complement_is_the_mean_of_both_strands(variant_flank_bins):
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=2).eval()
    variants = _variants_at([9, 13])  # output bins 0 and 1

    effects = predict_variant_effects(
        model, variants, tracks=[0, 1], average_reverse_complement=True, variant_flank_bins=variant_flank_bins
    )

    def both_strands(sequences: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            forward = model(sequences)  # (N, output_bins, C)
            reverse = model(reverse_complement(sequences)).flip(1)  # back in forward-strand bin order
        return (forward + reverse) / 2

    bins = [(0, 4), (0, 4)] if variant_flank_bins is None else [(0, 1), (1, 2)]
    for row, (first, last) in enumerate(bins):
        expected_ref = both_strands(variants.wt_sequences)[row, first:last].sum(dim=0)
        expected_alt = both_strands(variants.alt_sequences)[row, first:last].sum(dim=0)
        np.testing.assert_allclose(effects.reference[row], expected_ref.numpy(), rtol=1e-5, atol=1e-7)
        np.testing.assert_allclose(effects.alternate[row], expected_alt.numpy(), rtol=1e-5, atol=1e-7)

    one_strand = predict_variant_effects(model, variants, tracks=[0, 1], variant_flank_bins=variant_flank_bins)
    assert not np.allclose(effects.delta, one_strand.delta), "the toy model is not strand-symmetric"


def test_average_reverse_complement_scores_both_strands_of_a_sequence_alike():
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=1).eval()
    variants = _variants_at([13])
    flipped = VariantData(
        reverse_complement(variants.wt_sequences), reverse_complement(variants.alt_sequences), variants.metadata_df
    )

    effects = predict_variant_effects(model, variants, average_reverse_complement=True)
    mirrored = predict_variant_effects(model, flipped, average_reverse_complement=True)

    np.testing.assert_allclose(effects.delta, mirrored.delta, rtol=1e-4, atol=1e-7)


class _MaskCheckingModel(ConvScalarModel):
    """Consumes a content mask and requires it to mark exactly the positions that are not padding."""

    consumes_content_mask = True

    def forward(self, x: torch.Tensor, content_mask: torch.Tensor | None = None) -> torch.Tensor:
        assert content_mask is not None
        torch.testing.assert_close(content_mask, x != PADDING_INDEX)
        return super().forward(x.clamp(min=0))


def test_reverse_complement_of_a_padded_window_carries_its_flipped_mask():
    model = _MaskCheckingModel(seq_len=12, num_tracks=1).eval()
    variants = VariantData.from_sequences(["ACGTACGT"], ["ACGAACGT"], input_length=12)  # 4 padded positions

    effects = predict_variant_effects(model, variants, average_reverse_complement=True)

    assert np.isfinite(effects.delta).all()


class _OffCentreProfileModel(_ProfileModel):
    """Bins of 1 bp over 3 of 32 positions: an odd difference, so the output is not centred on the input."""

    BIN_SIZE = 1
    OUTPUT_BINS = 3


def test_average_reverse_complement_rejects_an_output_that_is_not_centred():
    model = _OffCentreProfileModel(seq_len=SEQ_LEN, num_tracks=1).eval()
    with pytest.raises(ValueError, match="needs an output centred on the input"):
        predict_variant_effects(model, _variants_at([16]), average_reverse_complement=True)
    assert predict_variant_effects(model, _variants_at([16])).delta.shape == (1, 1)


@pytest.mark.parametrize("output_bins", [7, 1])
def test_average_reverse_complement_rejects_asymmetric_bin_crops(output_bins):
    class OddBinCropProfile(_ProfileModel):
        OUTPUT_BINS = output_bins
        constraints = ModelConstraints(output_geometry="profile", bin_size=4)

    model = OddBinCropProfile(seq_len=SEQ_LEN, num_tracks=1).eval()
    variants = _variants_at([16])
    with pytest.raises(ValueError, match="needs an output centred on the input"):
        predict_variant_effects(model, variants, average_reverse_complement=True)
    with pytest.raises(ValueError, match="needs an output centred on the input"):
        predict_variant_profiles(model, variants, average_reverse_complement=True)


def test_average_reverse_complement_is_available_from_the_public_api():
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=1).eval()
    expected = predict_variant_effects(model, _variants_at([13]), average_reverse_complement=True)
    public = regrex.score_variants(regrex.Model.from_module(model), _variants_at([13]), average_reverse_complement=True)
    np.testing.assert_array_equal(public.delta, expected.delta)


def test_profiles_average_both_strands_and_reduce_to_the_averaged_effects():
    torch.manual_seed(0)
    model = _ProfileModel(seq_len=SEQ_LEN, num_tracks=2).eval()
    variants = _variants_at([9, 13])

    profiles = predict_variant_profiles(model, variants, tracks=[0, 1], average_reverse_complement=True)

    with torch.no_grad():
        forward = model(variants.alt_sequences)  # (N, output_bins, C)
        reverse = model(reverse_complement(variants.alt_sequences)).flip(1)  # back in forward-strand bin order
    np.testing.assert_allclose(profiles.alternate, ((forward + reverse) / 2).numpy(), rtol=1e-5, atol=1e-7)
    effects = predict_variant_effects(model, variants, tracks=[0, 1], average_reverse_complement=True)
    np.testing.assert_allclose(profiles.delta.sum(axis=1), effects.delta, rtol=1e-4, atol=1e-7)
