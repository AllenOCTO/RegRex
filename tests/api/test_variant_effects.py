"""Public variant effect predictions preserve paired model outputs and track order."""

import numpy as np
import pandas as pd
import pytest
import torch

import regrex
from regrex.data.inputs.variant_data import VariantData
from tests.interpretation.conftest import ConvScalarModel


def _variants() -> VariantData:
    ref = torch.tensor([[0, 1, 2, 3] * 8, [3, 2, 1, 0] * 8], dtype=torch.long)
    alt = ref.clone()
    alt[:, 15] = (alt[:, 15] + 1) % 4
    meta = pd.DataFrame({"chrom": ["chr1", "chr1"], "pos": [16, 16], "ref": ["T", "A"], "alt": ["A", "C"]})
    return VariantData(ref, alt, meta)


def test_paired_predictions_and_selected_track_order():
    torch.manual_seed(1)
    module = ConvScalarModel(seq_len=32, num_tracks=3).eval()
    result = regrex.score_variants(regrex.Model.from_module(module), _variants(), tracks=[2, 0], batch_size=1)
    with torch.no_grad():
        expected_ref = module(_variants().wt_sequences).sum(dim=1)[:, [2, 0]]
        expected_alt = module(_variants().alt_sequences).sum(dim=1)[:, [2, 0]]
    np.testing.assert_allclose(result.reference, expected_ref.numpy(), rtol=1e-5)
    np.testing.assert_allclose(result.alternate, expected_alt.numpy(), rtol=1e-5)
    np.testing.assert_allclose(result.delta, (expected_alt - expected_ref).numpy(), rtol=1e-5)
    assert result.tracks == ("track_2", "track_0")
    assert list(result.to_dataframe().filter(regex="^(ref|alt|delta)_").columns) == [
        "ref_track_2",
        "alt_track_2",
        "delta_track_2",
        "ref_track_0",
        "alt_track_0",
        "delta_track_0",
    ]


def test_requires_explicit_tracks_for_multi_track_model():
    module = ConvScalarModel(seq_len=32, num_tracks=3)
    with pytest.raises(ValueError, match="Choose tracks"):
        regrex.score_variants(regrex.Model.from_module(module), _variants())


def test_vcf_input_and_bin_reduction(tmp_path):
    reference = "ACGT" * 16
    fasta = tmp_path / "toy.fa"
    fasta.write_text(f">chrToy\n{reference}\n")
    vcf = tmp_path / "toy.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chrToy,length=64>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chrToy\t32\trs1\tT\tA\t.\tPASS\t.\n"
    )
    module = ConvScalarModel(seq_len=32, num_tracks=3).eval()
    model = regrex.Model.from_module(module)
    result = regrex.score_variants(model, vcf, fasta=fasta, tracks="track_1", reduce_bins="mean")
    assert result.delta.shape == (1, 1)
    assert result.variants.iloc[0]["pos"] == 32
    np.testing.assert_allclose(result.delta, result.alternate - result.reference)


def test_rejects_table_path_with_next_action(tmp_path):
    module = ConvScalarModel(seq_len=32, num_tracks=3).eval()
    table = tmp_path / "gwas.tsv"
    table.write_text("CHR_ID\tCHR_POS\n1\t16\n")
    with pytest.raises(ValueError, match="VariantData.from_tsv"):
        regrex.score_variants(regrex.Model.from_module(module), table, fasta=tmp_path / "ref.fa", tracks=0)


def test_from_sequences_scores_without_a_genome():
    torch.manual_seed(1)
    module = ConvScalarModel(seq_len=32, num_tracks=3).eval()
    model = regrex.Model.from_module(module)
    encoded = _variants()
    ref = ["ACGT" * 8, "TGCA" * 8]
    alt = [seq[:15] + new + seq[16:] for seq, new in zip(ref, ["A", "C"], strict=True)]
    from_strings = VariantData.from_sequences(ref, alt, encoded.metadata_df)
    torch.testing.assert_close(from_strings.wt_sequences, encoded.wt_sequences)
    torch.testing.assert_close(from_strings.alt_sequences, encoded.alt_sequences)
    result = regrex.score_variants(model, from_strings, tracks=[2, 0])
    expected = regrex.score_variants(model, encoded, tracks=[2, 0])
    np.testing.assert_allclose(result.delta, expected.delta)
    assert list(result.to_dataframe()["alt"]) == ["A", "C"]


class _DropoutModel(ConvScalarModel):
    """ConvScalarModel with dropout after the activation, so training mode changes its predictions."""

    def __init__(self, seq_len: int, num_tracks: int) -> None:
        super().__init__(seq_len=seq_len, num_tracks=num_tracks)
        self.dropout = torch.nn.Dropout(0.5)

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        h = self.dropout(self.activation(self.conv(x.transpose(1, 2))))
        return self.head(self.pool(h).squeeze(-1)).unsqueeze(1)


def test_training_mode_model_is_scored_in_eval_mode_and_keeps_its_modes():
    torch.manual_seed(0)
    module = _DropoutModel(seq_len=32, num_tracks=3).train()
    module.conv.eval()  # a partially frozen layout must come back as it was
    modes = {name: child.training for name, child in module.named_modules()}

    scored = regrex.score_variants(regrex.Model.from_module(module), _variants(), tracks=0)

    assert {name: child.training for name, child in module.named_modules()} == modes
    module.eval()
    expected = regrex.score_variants(regrex.Model.from_module(module), _variants(), tracks=0)
    np.testing.assert_allclose(scored.delta, expected.delta)


def test_selected_tracks_sharing_a_name_are_rejected():
    module = ConvScalarModel(seq_len=32, num_tracks=3).eval()
    module._target_names = ["CAGE", "CAGE", "DNase"]
    model = regrex.Model.from_module(module)

    with pytest.raises(ValueError, match=r"share the names \['CAGE'\]"):
        regrex.score_variants(model, _variants(), tracks=[0, 1])

    for selection in ("CAGE", ["CAGE", "DNase"]):
        with pytest.raises(ValueError, match="CAGE.*index"):
            regrex.score_variants(model, _variants(), tracks=selection)

    result = regrex.score_variants(model, _variants(), tracks=[1, 2])  # one of each name is unambiguous
    assert result.tracks == ("CAGE", "DNase")


def test_metadata_column_named_like_a_prediction_is_rejected():
    module = ConvScalarModel(seq_len=32, num_tracks=3).eval()
    variants = VariantData.from_sequences(
        ["ACGT" * 8], ["ACGA" + "ACGT" * 7], pd.DataFrame({"delta_track_0": ["mine"], "ref": ["T"]})
    )
    model = regrex.Model.from_module(module)

    with pytest.raises(ValueError, match=r"already has the columns \['delta_track_0'\]"):
        regrex.score_variants(model, variants, tracks=0)

    frame = regrex.score_variants(model, variants, tracks=1).to_dataframe()  # another track does not collide
    assert frame["delta_track_0"].tolist() == ["mine"]
    assert frame["ref"].tolist() == ["T"]


def test_variant_profiles_from_a_vcf_match_the_model_output(tmp_path):
    reference = "ACGT" * 16
    fasta = tmp_path / "toy.fa"
    fasta.write_text(f">chrToy\n{reference}\n")
    vcf = tmp_path / "toy.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n"
        "##contig=<ID=chrToy,length=64>\n"
        "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        "chrToy\t32\trs1\tT\tA\t.\tPASS\t.\n"
    )
    torch.manual_seed(0)
    module = ConvScalarModel(seq_len=32, num_tracks=3).eval()
    model = regrex.Model.from_module(module)

    profiles = regrex.variant_profiles(model, vcf, fasta=fasta, tracks=["track_1", "track_0"])

    variants = VariantData.from_vcf(vcf, fasta, input_length=32)
    with torch.no_grad():
        expected = module(variants.alt_sequences)[:, :, [1, 0]]
    assert isinstance(profiles, regrex.VariantProfiles)
    assert profiles.alternate.shape == (1, module.output_bins, 2)
    np.testing.assert_allclose(profiles.alternate, expected.numpy(), rtol=1e-5, atol=1e-7)
    # One prediction path: the profile summed over bins is the score.
    effects = regrex.score_variants(model, vcf, fasta=fasta, tracks=["track_1", "track_0"])
    np.testing.assert_allclose(profiles.delta.sum(axis=1), effects.delta, rtol=1e-4, atol=1e-7)


def test_variant_profiles_requires_a_model_and_names_the_next_action():
    module = ConvScalarModel(seq_len=32, num_tracks=1).eval()
    with pytest.raises(TypeError, match=r"variant_profiles requires a regrex.Model; use Model.from_module\(\)"):
        regrex.variant_profiles(module, _variants())


@pytest.mark.parametrize("limit", [2, None])
def test_vcf_and_variant_table_retain_the_same_alleles_and_skip_counts(tmp_path, limit, mocker):
    from regrex.data.inputs import variant_data

    build_window = mocker.spy(variant_data, "_build_wt_alt_tensors")
    fasta = tmp_path / "toy.fa"
    fasta.write_text(">chrToy\n" + "ACGT" * 16 + "\n")
    panel = [
        (16, "A", "G"),
        (16, "T", "TG"),
        (16, "T", "G"),
        (16, "A", "G"),
        (16, "T", "G"),
        (16, "T", "C"),
        (20, "T", "A"),
    ]
    vcf = tmp_path / "toy.vcf"
    vcf.write_text(
        "##fileformat=VCFv4.2\n##contig=<ID=chrToy,length=64>\n#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n"
        + "".join(f"chrToy\t{pos}\t.\t{ref}\t{alt}\t.\tPASS\t.\n" for pos, ref, alt in panel)
    )
    table = tmp_path / "toy.tsv"
    table.write_text("variant\n" + "".join(f"chrToy:{pos}:{ref}:{alt}\n" for pos, ref, alt in panel))

    from_vcf = VariantData.from_vcf(vcf, fasta, input_length=8, max_variants=limit)
    assert build_window.call_count == len(from_vcf)
    build_window.reset_mock()
    from_table = VariantData.from_tsv(table, fasta, input_length=8, variant_col="variant", max_variants=limit)

    assert build_window.call_count == len(from_table)
    expected = [(16, "T", "G"), (16, "T", "C"), (20, "T", "A")][:limit]
    for variants in (from_vcf, from_table):
        assert list(variants.metadata_df[["pos", "ref", "alt"]].itertuples(index=False, name=None)) == expected
        assert variants.skipped == {"reference_mismatch": 2, "not_a_snp": 1, "duplicate": 1}
    torch.testing.assert_close(from_vcf.wt_sequences, from_table.wt_sequences)
    torch.testing.assert_close(from_vcf.alt_sequences, from_table.alt_sequences)
