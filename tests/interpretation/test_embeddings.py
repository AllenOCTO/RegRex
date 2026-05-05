"""Tests for layer embedding extraction."""

import pytest
import torch

from enhancerdesigner.data.sequence_data import SequenceData
from enhancerdesigner.interpretation import extract_layer_embeddings
from enhancerdesigner.utils.sequence_encoding import indices_to_seq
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
    raw = torch.randint(0, 4, (BATCH, SEQ_LEN))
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
