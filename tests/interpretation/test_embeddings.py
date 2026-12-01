"""Tests for layer embedding extraction."""

import pytest
import torch

from regrex.data.inputs.sequence_data import SequenceData
from regrex.interpretation import extract_layer_embeddings, extract_pooled_embeddings
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_seq
from tests.interpretation.conftest import ConvScalarModel, ReusedModuleModel, TupleLayerModel

SEQ_LEN = 64
NUM_TRACKS = 3
N_FILTERS = 8
BATCH = 2


@pytest.fixture()
def conv_model():
    m = ConvScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS, n_filters=N_FILTERS)
    m.eval()
    return m


@pytest.fixture()
def sequences(conv_model):
    raw = torch.randint(0, NUM_BASES, (BATCH, SEQ_LEN))
    seqs = [indices_to_seq(raw[i].numpy()) for i in range(BATCH)]
    return SequenceData.from_model(seqs, model=conv_model)


class TestListLayers:
    def test_returns_nonempty(self, conv_model):
        layers = conv_model.list_layers()
        assert len(layers) > 0

    def test_contains_expected_layers(self, conv_model):
        layers = conv_model.list_layers()
        for expected in ["conv", "activation", "pool", "head"]:
            assert expected in layers, f"{expected!r} not in {layers}"


class TestExtractLayerEmbeddings:
    def test_conv_layer_shape(self, conv_model, sequences):
        emb = extract_layer_embeddings(conv_model, sequences, layer_name="conv")
        # Conv1d output: (B, n_filters, L)
        assert emb.shape[0] == BATCH
        assert emb.shape[1] == N_FILTERS

    def test_pool_layer_shape(self, conv_model, sequences):
        emb = extract_layer_embeddings(conv_model, sequences, layer_name="pool")
        # AdaptiveAvgPool1d(1) output: (B, n_filters, 1)
        assert emb.shape == (BATCH, N_FILTERS, 1)

    def test_head_layer_shape(self, conv_model, sequences):
        emb = extract_layer_embeddings(conv_model, sequences, layer_name="head")
        # Linear output: (B, num_tracks)
        assert emb.shape == (BATCH, NUM_TRACKS)

    def test_different_layers_different_shapes(self, conv_model, sequences):
        emb_conv = extract_layer_embeddings(conv_model, sequences, layer_name="conv")
        emb_pool = extract_layer_embeddings(conv_model, sequences, layer_name="pool")
        assert emb_conv.shape != emb_pool.shape

    def test_invalid_layer_raises(self, conv_model, sequences):
        with pytest.raises(ValueError, match="not found"):
            extract_layer_embeddings(conv_model, sequences, layer_name="nonexistent")

    def test_batching_consistent(self, conv_model, sequences):
        """Results should be identical regardless of batch_size."""
        emb_full = extract_layer_embeddings(
            conv_model,
            sequences,
            layer_name="conv",
            batch_size=BATCH,
        )
        emb_one = extract_layer_embeddings(
            conv_model,
            sequences,
            layer_name="conv",
            batch_size=1,
        )
        torch.testing.assert_close(emb_full, emb_one)

    def test_deterministic(self, conv_model, sequences):
        e1 = extract_layer_embeddings(conv_model, sequences, layer_name="pool")
        e2 = extract_layer_embeddings(conv_model, sequences, layer_name="pool")
        torch.testing.assert_close(e1, e2)

    def test_tuple_output_layer_default_index(self, sequences):
        """output_index=0 (default) takes the first element of a tuple output."""
        model = TupleLayerModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS, n_filters=N_FILTERS)
        model.eval()
        emb = extract_layer_embeddings(model, sequences, layer_name="tuple_block")
        # TupleOutputModule returns (linear(x), zeros_like(x)); first element is (B, n_filters)
        assert emb.shape == (BATCH, N_FILTERS)

    def test_tuple_output_layer_second_index(self, sequences):
        """output_index=1 takes the second element of a tuple output."""
        model = TupleLayerModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS, n_filters=N_FILTERS)
        model.eval()
        emb = extract_layer_embeddings(model, sequences, layer_name="tuple_block", output_index=1)
        # Second element is zeros_like(x), shape (B, n_filters)
        assert emb.shape == (BATCH, N_FILTERS)
        assert torch.all(emb == 0)

    def test_tuple_output_index_out_of_range(self, sequences):
        """output_index beyond tuple length should raise IndexError."""
        model = TupleLayerModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS, n_filters=N_FILTERS)
        model.eval()
        with pytest.raises(IndexError, match="output_index=5 is out of range"):
            extract_layer_embeddings(model, sequences, layer_name="tuple_block", output_index=5)

    def test_reused_module_uses_last_activation(self, sequences):
        """When a module fires twice, we should use the last activation and warn."""
        model = ReusedModuleModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS, n_filters=N_FILTERS)
        model.eval()
        # Should not raise; should use last captured activation
        emb = extract_layer_embeddings(model, sequences, layer_name="shared_linear")
        assert emb.shape == (BATCH, N_FILTERS)


class TestExtractPooledEmbeddings:
    """Content-pooled embeddings of short sequences padded to the model input."""

    CONTENT = 40  # bp of content, centre-padded to SEQ_LEN

    @pytest.fixture()
    def short_sequences(self, conv_model):
        generator = torch.Generator().manual_seed(0)
        raw = torch.randint(0, NUM_BASES, (BATCH, self.CONTENT), generator=generator)
        return SequenceData.from_model([indices_to_seq(row.numpy()) for row in raw], model=conv_model)

    def test_channels_first_matches_mean_over_content(self, conv_model, short_sequences):
        pooled = extract_pooled_embeddings(conv_model, short_sequences, {"conv": "channels_first"})
        full = extract_layer_embeddings(conv_model, short_sequences, layer_name="conv")  # (B, n_filters, L)
        mask = short_sequences.content_mask  # (B, L)
        expected = (full * mask[:, None, :]).sum(-1) / mask.sum(-1, keepdim=True)
        assert set(pooled) == {"conv"}
        torch.testing.assert_close(pooled["conv"], expected)

    def test_channels_last_pools_bins_overlapping_content(self, conv_model, short_sequences):
        # Read the (B, n_filters=8, L=64) conv output as channels-last: 8 bins of 8 bp, 64 channels.
        pooled = extract_pooled_embeddings(conv_model, short_sequences, {"conv": "channels_last"})
        full = extract_layer_embeddings(conv_model, short_sequences, layer_name="conv")
        bins = short_sequences.content_mask.reshape(BATCH, N_FILTERS, SEQ_LEN // N_FILTERS).any(-1)  # (B, 8)
        expected = (full * bins[:, :, None]).sum(1) / bins.sum(1, keepdim=True)
        assert pooled["conv"].shape == (BATCH, SEQ_LEN)
        torch.testing.assert_close(pooled["conv"], expected)

    def test_several_layers_and_batch_sizes_agree(self, conv_model, short_sequences):
        layers = {"conv": "channels_first", "activation": "channels_first"}
        together = extract_pooled_embeddings(conv_model, short_sequences, layers, batch_size=BATCH)
        one_by_one = extract_pooled_embeddings(conv_model, short_sequences, layers, batch_size=1)
        for name in layers:
            torch.testing.assert_close(together[name], one_by_one[name])
        assert not torch.equal(together["conv"], together["activation"])

    def test_unknown_layer_and_layout_raise(self, conv_model, short_sequences):
        with pytest.raises(ValueError, match="not found"):
            extract_pooled_embeddings(conv_model, short_sequences, {"missing": "channels_first"})
        with pytest.raises(ValueError, match="Unknown layouts"):
            extract_pooled_embeddings(conv_model, short_sequences, {"conv": "bins_first"})

    def test_non_3d_output_raises(self, conv_model, short_sequences):
        with pytest.raises(TypeError, match="3-D tensor"):
            extract_pooled_embeddings(conv_model, short_sequences, {"head": "channels_first"})

    def test_content_shorter_than_a_bin_keeps_its_bin(self, short_sequences):
        # Read channels-last, a 2-filter conv output has two 32 bp bins; 40 bp of centred content
        # fills neither but overlaps both, so the mean covers both bins.
        model = ConvScalarModel(seq_len=SEQ_LEN, n_filters=2).eval()
        pooled = extract_pooled_embeddings(model, short_sequences, {"conv": "channels_last"})
        full = extract_layer_embeddings(model, short_sequences, layer_name="conv")  # (B, 2, L)
        torch.testing.assert_close(pooled["conv"], full.mean(1))

    def test_bins_that_do_not_tile_the_input_raise(self):
        model = ConvScalarModel(seq_len=60, n_filters=7).eval()
        sequences = SequenceData.from_model(["ACGT" * 15], model=model)
        with pytest.raises(ValueError, match="do not tile"):
            extract_pooled_embeddings(model, sequences, {"conv": "channels_last"})
