"""Public contribution scores: input conversion, track selection and the result record."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import torch

import regrex
from regrex.data.inputs.sequence_data import SequenceData
from regrex.interpretation import integrated_gradients
from regrex.utils.sequence_encoding import NUM_BASES, PADDING_INDEX, indices_to_seq
from regrex.utils.sequence_utils import content_mask_for_padding
from tests.data.store_helpers import make_store
from tests.interpretation.conftest import ConvScalarModel

SEQ_LEN = 32
TRACKS = ["track_0", "track_1", "track_2"]


@pytest.fixture()
def model():
    torch.manual_seed(0)
    module = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=len(TRACKS))
    return regrex.Model.from_module(module)


@pytest.fixture()
def integer_encoded():
    return torch.randint(0, NUM_BASES, (3, SEQ_LEN), generator=torch.Generator().manual_seed(4)).numpy()


def _data(integer_encoded):
    return regrex.Data.from_arrays(
        integer_encoded,
        np.zeros((len(integer_encoded), 1, len(TRACKS)), dtype=np.float32),
        tracks=pd.DataFrame({"track_id": ["a", "b", "c"]}),
        sequences=pd.DataFrame({"id": ["r0", "r1", "r2"], "split": ["train", "val", "test"]}),
        species="human",
        target_metadata={"target": {"kind": "continuous"}},
    )


def test_integrated_gradients_from_strings(model, integer_encoded):
    strings = [indices_to_seq(row) for row in integer_encoded]
    result = regrex.contributions(model, strings, tracks=["track_2", 0], num_baselines=2, num_steps=4)
    assert isinstance(result, regrex.ContributionScores)
    assert result.scores.shape == (3, 2, SEQ_LEN, NUM_BASES)
    assert result.tracks == ("track_2", "track_0")
    assert result.sequence_ids == ("seq_0", "seq_1", "seq_2")
    assert result.method == "integrated_gradients"
    assert result.completeness_residual is not None and result.completeness_residual.shape == (3, 2)
    expected = integrated_gradients(
        model.module,
        SequenceData.from_model(strings, model.module),
        target_idx=[2, 0],
        num_baselines=2,
        num_steps=4,
    )
    np.testing.assert_allclose(result.scores, expected.numpy())


def test_default_baselines_accept_low_diversity_rows(model):
    """One identity-only shuffle must not abort a batch of valid sequences."""
    result = regrex.contributions(model, ["ACGT" * 8, "A" * 32, "AC", "ACG"], tracks=0, num_steps=2)
    assert result.scores.shape == (4, 1, SEQ_LEN, NUM_BASES)
    assert np.isfinite(result.scores).all()
    np.testing.assert_allclose(result.observed.sum(axis=(2, 3)), 0, atol=1e-6)
    np.testing.assert_allclose(result.completeness_residual, 0, atol=1e-6)


@pytest.mark.parametrize("gap_handling", ["segment", "join"])
def test_gap_handling_is_forwarded_to_integrated_gradients(model, gap_handling):
    strings = ["ACGTTGCANGTCCAGTACNNATACTGGCATGC", "TTGACCAGTACGGCATNCAAGTCCAGTAACGA"]
    kwargs = {"num_baselines": 3, "num_steps": 2, "seed": 9}
    result = regrex.contributions(model, strings, tracks=0, gap_handling=gap_handling, **kwargs)
    expected = integrated_gradients(
        model.module,
        SequenceData.from_model(strings, model.module),
        target_idx=[0],
        gap_handling=gap_handling,
        **kwargs,
    )
    np.testing.assert_allclose(result.scores, expected.numpy())
    default = regrex.contributions(model, strings, tracks=0, **kwargs)
    assert np.array_equal(default.scores, result.scores) == (gap_handling == "segment")


def test_strings_arrays_and_data_agree(model, integer_encoded):
    strings = [indices_to_seq(row) for row in integer_encoded]
    from_strings = regrex.contributions(model, strings, tracks="track_1", method="saliency")
    from_array = regrex.contributions(model, integer_encoded, tracks="track_1", method="saliency")
    from_data = regrex.contributions(model, _data(integer_encoded), tracks="track_1", method="saliency")
    np.testing.assert_array_equal(from_strings.scores, from_array.scores)
    np.testing.assert_array_equal(from_strings.scores, from_data.scores)
    assert from_data.sequence_ids == ("r0", "r1", "r2")
    np.testing.assert_array_equal(from_data.sequences, integer_encoded)


def test_accepts_a_sequence_container_as_is(model, integer_encoded):
    strings = [indices_to_seq(row) for row in integer_encoded]
    metadata = pd.DataFrame({"sequence": strings}, index=["a", "b", "c"])
    container = SequenceData.from_model(strings, model.module, metadata_df=metadata)
    from_container = regrex.contributions(model, container, tracks="track_1", method="saliency")
    from_strings = regrex.contributions(model, strings, tracks="track_1", method="saliency")
    assert from_container.sequence_ids == ("a", "b", "c")
    np.testing.assert_array_equal(from_container.scores, from_strings.scores)


def test_data_scores_only_the_stored_content(model, tmp_path):
    """Stored left_pad/right_pad mark fill even where the stored bases are A/C/G/T."""
    sequences = pd.DataFrame(
        {
            "id": ["r0", "r1"],
            "chromosome": ["chr1", "chr2"],
            "start": [0, 1000],
            "end": [SEQ_LEN, 1000 + SEQ_LEN],
            "left_pad": [6, 0],
            "right_pad": [0, 3],
        }
    )
    store = make_store(tmp_path / "s.zarr", input_length=SEQ_LEN, output_bins=1, track_ids=TRACKS, sequences=sequences)
    data = regrex.Data(store).select(species="human")
    result = regrex.contributions(model, data, tracks="track_0", method="saliency")
    content = content_mask_for_padding(np.array([6, 0]), np.array([0, 3]), SEQ_LEN)
    scores = result.scores[:, 0]  # (N, L, 4)
    assert np.all(scores[~content] == 0)
    assert np.all(np.abs(scores[content]).sum(-1) > 0)


def test_observed_keeps_only_the_observed_base(model, integer_encoded):
    result = regrex.contributions(model, integer_encoded, tracks=0, method="ism")
    observed = result.observed
    nonzero_bases = (observed != 0).sum(axis=-1)
    assert nonzero_bases.max() == 1
    rows, positions = np.nonzero(nonzero_bases[:, 0])
    assert len(rows) > 0
    np.testing.assert_array_equal(
        np.abs(observed[rows, 0, positions]).argmax(axis=-1), integer_encoded[rows, positions]
    )
    assert result.completeness_residual is None


def test_ism_window_and_padding(model):
    short = indices_to_seq(np.zeros(20, dtype=np.int64) + 2)
    result = regrex.contributions(model, short, tracks=1, method="ism", positions=(0, 16))
    padded = result.sequences[0] == PADDING_INDEX
    assert padded.sum() == SEQ_LEN - 20
    assert np.abs(result.scores[0, 0][padded]).sum() == 0
    assert np.abs(result.scores[0, 0, 16:]).sum() == 0


def test_tracks_required_for_multi_track_model(model, integer_encoded):
    with pytest.raises(ValueError, match="Choose tracks"):
        regrex.contributions(model, integer_encoded)


def test_unknown_track_name_raises(model, integer_encoded):
    with pytest.raises(KeyError, match="Unknown track"):
        regrex.contributions(model, integer_encoded, tracks="missing")


@pytest.mark.parametrize("tracks", [[], [0, 0], ["track_0", 0]])
def test_track_selection_requires_unique_resolved_indices(model, integer_encoded, tracks):
    with pytest.raises(ValueError, match="non-empty and unique"):
        regrex.contributions(model, integer_encoded, tracks=tracks, method="saliency")


def test_single_track_is_selected_by_default(integer_encoded):
    model = regrex.Model.from_module(ConvScalarModel(seq_len=SEQ_LEN, num_tracks=1))
    result = regrex.contributions(model, integer_encoded, method="saliency")
    assert result.tracks == ("track_0",)


@pytest.mark.parametrize(
    ("method", "option"),
    [
        ("integrated_gradients", {"positions": (0, 4)}),
        ("ism", {"num_steps": 3}),
        ("saliency", {"seed": 1}),
        ("saliency", {"gap_handling": "join"}),
        ("ism", {"gap_handling": "segment"}),
    ],
)
def test_option_of_another_method_raises(model, integer_encoded, method, option):
    with pytest.raises(ValueError, match="does not take"):
        regrex.contributions(model, integer_encoded, tracks=0, method=method, **option)


def test_rejects_a_bare_module(model, integer_encoded):
    with pytest.raises(TypeError, match="Model.from_module"):
        regrex.contributions(model.module, integer_encoded, tracks=0)


def test_rejects_float_arrays(model, integer_encoded):
    with pytest.raises(TypeError, match="integer-encoded"):
        regrex.contributions(model, integer_encoded.astype(float), tracks=0)


def test_plot_draws_content_by_default(model):
    result = regrex.contributions(model, "ACGT" * 5, tracks="track_0", method="saliency")
    assert (result.sequences[0] == PADDING_INDEX).sum() == SEQ_LEN - 20
    figure = result.plot("seq_0", "track_0")
    left, right = figure.axes[0].get_xlim()
    assert right - left < 21  # the 20 content positions, not the padded input


def test_plot_draws_one_row_per_track_for_cell_type_comparison(model):
    result = regrex.contributions(model, "ACGT" * 5, tracks=["track_0", "track_1"], method="saliency")
    figure = result.plot(0, None)
    assert [ax.get_ylabel() for ax in figure.axes] == list(result.tracks)
    assert len({ax.get_ylim() for ax in figure.axes}) == 1  # shared scale across cell types
    assert figure.axes[0].get_title(loc="left") == f"seq_0 | {result.method}"
    one_row = result.plot(0, [result.tracks[0]], style="bar")
    assert len(one_row.axes) == 1 and one_row.axes[0].get_ylabel() == result.tracks[0]
    with pytest.raises(TypeError, match="one axes per track"):
        result.plot(0, None, ax=plt.figure().gca())
    with pytest.raises(TypeError, match="single axes"):
        result.plot(0, 0, ax=[plt.figure().gca()])
    plt.close("all")


def test_plot_bounds_follow_the_content_mask(model):
    """N fill is not content, so the default bounds come from the mask, not the bases."""
    integer_encoded = torch.full((1, SEQ_LEN), 4)  # N everywhere
    integer_encoded[0, 10:30] = torch.arange(20) % NUM_BASES
    mask = torch.zeros(1, SEQ_LEN, dtype=torch.bool)
    mask[0, 10:30] = True
    container = SequenceData.from_integer_encoded_with_model(integer_encoded, model.module, content_mask=mask)
    result = regrex.contributions(model, container, tracks="track_0", method="saliency")
    np.testing.assert_array_equal(result.content_mask, mask.numpy())
    left, right = result.plot(0, "track_0").axes[0].get_xlim()
    assert right - left < 21  # the 20 content positions, not the N fill


def test_empty_input_raises(model, integer_encoded):
    with pytest.raises(ValueError, match="no sequences"):
        regrex.contributions(model, integer_encoded[:0], tracks=0)
