"""
Tests for AlphaGenomeWrapper model properties and forward pass.

Test coverage:
- Model properties (input_length, bin_size, output_bins, etc.)
- Integer-encoded input conversion
- Input length validation
- forward() and forward_onehot() output shapes
- Primary modality / resolution selection
- from_pretrained() class method
- freezing_structure property
- load_alphagenome_pretrained() factory function
"""

from unittest.mock import MagicMock, patch

import pytest
import torch

from regrex.models.alphagenome import (
    ALPHAGENOME_DEFAULT_BIN_SIZE,
    ALPHAGENOME_DEFAULT_INPUT_LENGTH,
    ALPHAGENOME_DEFAULT_OUTPUT_BINS,
    ALPHAGENOME_DEFAULT_PREDICTION_SPACE,
    ALPHAGENOME_HF_DEFAULT_FILE,
    ALPHAGENOME_HF_FILES,
    ALPHAGENOME_HF_REPO,
    ALPHAGENOME_ORGANISMS,
    ALPHAGENOME_VARIANT_SCORING_INPUT_LENGTH,
    AlphaGenomeWrapper,
    create_alphagenome,
    load_alphagenome_pretrained,
)
from regrex.models.base import BaseModel
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot

_INPUT_LENGTH = 64  # small value for fast tests
_BIN_SIZE = 128
_OUTPUT_BINS = _INPUT_LENGTH // _BIN_SIZE  # would be 0 for 64, so use a realistic pair
# Use 1024 // 128 = 8 bins for tests
_TEST_INPUT = 1024
_TEST_BINS = _TEST_INPUT // _BIN_SIZE  # 8


def _make_mock_alphagenome(input_length: int = _TEST_INPUT, num_tracks: int = 3, resolution: int = 128):
    """Return a mock AlphaGenome model that produces (B, T, num_tracks) outputs."""

    def _fake_forward(dna_sequence, organism_index, resolutions=None, heads=None, channels_last=True, **kwargs):
        b = dna_sequence.size(0)
        bins = input_length // resolution
        modality = heads[0] if heads else "atac"
        res = resolutions[0] if resolutions else resolution
        return {modality: {res: torch.zeros(b, bins, num_tracks)}}

    mock = MagicMock()
    mock.side_effect = _fake_forward
    mock.parameters = MagicMock(return_value=iter([]))
    # Provide a real dict for heads so that `primary_modality in mock.heads` works correctly
    # and create_alphagenome can replace the head when target_names is provided.
    mock_head = MagicMock()
    mock_head.num_organisms = 2
    mock.heads = {"atac": mock_head}
    return mock


@pytest.fixture
def mock_alphagenome_cls():
    """Patch alphagenome_pytorch.AlphaGenome so no real model is loaded."""
    with patch("regrex.models.alphagenome.AlphaGenome") as mock_cls:
        mock_instance = _make_mock_alphagenome(input_length=_TEST_INPUT)
        mock_cls.return_value = mock_instance
        mock_cls.from_pretrained.return_value = mock_instance
        yield mock_cls, mock_instance


class TestModelProperties:
    """Test model property accessors."""

    def test_input_length_property(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        assert wrapper.input_length == _TEST_INPUT

    def test_bin_size_property(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        assert wrapper.bin_size == _BIN_SIZE

    def test_output_bins_property(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        assert wrapper.output_bins == _TEST_BINS

    def test_receptive_field_equals_input_length(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        assert wrapper.receptive_field == _TEST_INPUT

    def test_min_input_length_floor(self, mock_alphagenome_cls):
        from regrex.models.alphagenome import ALPHAGENOME_MIN_INPUT_LENGTH

        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        assert ALPHAGENOME_MIN_INPUT_LENGTH == 2_048
        assert wrapper.min_input_length == 2_048

    def test_default_constants(self):
        assert ALPHAGENOME_DEFAULT_INPUT_LENGTH == 1_048_576
        assert ALPHAGENOME_DEFAULT_BIN_SIZE == 128
        assert ALPHAGENOME_DEFAULT_OUTPUT_BINS == 1_048_576 // 128
        assert ALPHAGENOME_ORGANISMS == ("human", "mouse")  # AlphaGenome's organism-embedding order
        assert ALPHAGENOME_VARIANT_SCORING_INPUT_LENGTH == 131_072
        assert ALPHAGENOME_HF_REPO == "gtca/alphagenome_pytorch"
        assert ALPHAGENOME_HF_DEFAULT_FILE == "model_all_folds.safetensors"
        assert "model_all_folds.safetensors" in ALPHAGENOME_HF_FILES
        assert all(f.endswith(".safetensors") for f in ALPHAGENOME_HF_FILES)

    def test_is_base_model_subclass(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        assert isinstance(wrapper, BaseModel)

    def test_primary_modality_property(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(
            primary_modality="dnase",
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        assert wrapper.primary_modality == "dnase"

    def test_primary_resolution_property(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(
            primary_resolution=128,
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        assert wrapper.primary_resolution == 128

    def test_freezing_structure_keys(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        structure = wrapper.freezing_structure
        assert "backbone" in structure
        assert "encoder" in structure
        assert "transformer" in structure
        assert "decoder" in structure
        assert "heads" in structure

    def test_target_names_default_empty(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        assert wrapper.target_names == []

    def test_target_names_setter(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        wrapper.target_names = ["track_a", "track_b"]
        assert wrapper.target_names == ["track_a", "track_b"]

    def test_prediction_space_validation(self, mock_alphagenome_cls):
        with pytest.raises(ValueError, match="prediction_space"):
            AlphaGenomeWrapper(prediction_space="unknown")  # type: ignore[arg-type]


class TestForwardPass:
    """Test forward() output shape and input handling."""

    def test_onehot_input_forward(self, mock_alphagenome_cls):
        _, mock_instance = mock_alphagenome_cls
        num_tracks = 3
        mock_instance.side_effect = _make_mock_alphagenome(input_length=_TEST_INPUT, num_tracks=num_tracks).side_effect

        wrapper = AlphaGenomeWrapper(
            primary_modality="atac",
            primary_resolution=128,
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        x = torch.randn(2, _TEST_INPUT, NUM_BASES)
        out = wrapper.forward(x)
        assert out.shape == (2, _TEST_BINS, num_tracks)

    def test_integer_encoded_input_forward(self, mock_alphagenome_cls):
        """Integer-encoded input should be converted to one-hot before calling model."""
        _, mock_instance = mock_alphagenome_cls
        num_tracks = 5
        mock_instance.side_effect = _make_mock_alphagenome(input_length=_TEST_INPUT, num_tracks=num_tracks).side_effect

        wrapper = AlphaGenomeWrapper(
            primary_modality="atac",
            primary_resolution=128,
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        x = torch.randint(0, NUM_BASES, (2, _TEST_INPUT), dtype=torch.long)
        out = wrapper.forward(x)
        assert out.shape == (2, _TEST_BINS, num_tracks)

    def test_input_length_validation(self, mock_alphagenome_cls):
        wrapper = AlphaGenomeWrapper(
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        wrong_seq = torch.randn(1, _TEST_INPUT + 64, NUM_BASES)
        with pytest.raises(ValueError, match="Input sequence length"):
            wrapper.forward(wrong_seq)

    def test_forward_onehot(self, mock_alphagenome_cls):
        _, mock_instance = mock_alphagenome_cls
        num_tracks = 4
        mock_instance.side_effect = _make_mock_alphagenome(input_length=_TEST_INPUT, num_tracks=num_tracks).side_effect

        wrapper = AlphaGenomeWrapper(
            primary_modality="atac",
            primary_resolution=128,
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        x = torch.randn(2, _TEST_INPUT, NUM_BASES)
        out = wrapper.forward_onehot(x)
        assert out.shape == (2, _TEST_BINS, num_tracks)

    def test_model_called_with_correct_modality_and_resolution(self, mock_alphagenome_cls):
        """forward() should pass primary_modality and primary_resolution to model."""
        _, mock_instance = mock_alphagenome_cls

        calls = []

        def _capture_forward(dna_sequence, organism_index, resolutions=None, heads=None, **kwargs):
            calls.append({"resolutions": resolutions, "heads": heads})
            b = dna_sequence.size(0)
            return {"dnase": {128: torch.zeros(b, _TEST_BINS, 2)}}

        mock_instance.side_effect = _capture_forward

        wrapper = AlphaGenomeWrapper(
            primary_modality="dnase",
            primary_resolution=128,
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        wrapper.forward(torch.randn(1, _TEST_INPUT, NUM_BASES))

        assert len(calls) == 1
        assert calls[0]["heads"] == ("dnase",)
        assert calls[0]["resolutions"] == (128,)

    def test_organism_passed_to_model(self, mock_alphagenome_cls):
        """forward() should send the configured organism's embedding index to the model."""
        _, mock_instance = mock_alphagenome_cls

        received_org_idx = []

        def _capture(dna_sequence, organism_index, resolutions=None, heads=None, **kwargs):
            received_org_idx.append(organism_index.tolist())
            return {"atac": {128: torch.zeros(dna_sequence.size(0), _TEST_BINS, 2)}}

        mock_instance.side_effect = _capture

        wrapper = AlphaGenomeWrapper(
            organism="mouse",
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        wrapper.forward(torch.randn(2, _TEST_INPUT, NUM_BASES))

        assert received_org_idx[0] == [1, 1]

    @pytest.mark.parametrize(
        ("prediction_space", "expected_space", "expected_flag", "expected_offset"),
        [
            (None, ALPHAGENOME_DEFAULT_PREDICTION_SPACE, False, 1.0),
            ("model", "model", True, 10.0),
        ],
        ids=["default-experimental", "explicit-model"],
    )
    def test_forward_paths_share_prediction_space(
        self,
        mock_alphagenome_cls,
        prediction_space,
        expected_space,
        expected_flag,
        expected_offset,
    ):
        _, mock_instance = mock_alphagenome_cls
        received_flags = []
        num_tracks = 2

        def _prediction_space_backend(
            dna_sequence,
            organism_index,
            *,
            resolutions,
            heads,
            channels_last,
            return_scaled_predictions,
        ):
            received_flags.append(return_scaled_predictions)
            offset = 10.0 if return_scaled_predictions else 1.0
            predictions = dna_sequence[:, :_TEST_BINS, :num_tracks] + offset
            return {heads[0]: {resolutions[0]: predictions}}

        mock_instance.side_effect = _prediction_space_backend
        kwargs = {} if prediction_space is None else {"prediction_space": prediction_space}
        wrapper = AlphaGenomeWrapper(
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
            **kwargs,
        )
        integer_input = torch.arange(2 * _TEST_INPUT).reshape(2, _TEST_INPUT) % NUM_BASES
        onehot_input = indices_to_onehot(integer_input).requires_grad_(True)

        integer_output = wrapper.forward(integer_input)
        onehot_output = wrapper.forward_onehot(onehot_input)

        assert wrapper.prediction_space == expected_space
        assert received_flags == [expected_flag, expected_flag]
        assert integer_output.shape == (2, _TEST_BINS, num_tracks)
        torch.testing.assert_close(integer_output, onehot_output)
        torch.testing.assert_close(
            onehot_output,
            onehot_input[:, :_TEST_BINS, :num_tracks] + expected_offset,
        )

        onehot_output.sum().backward()
        assert onehot_input.grad is not None
        assert torch.isfinite(onehot_input.grad).all()
        assert torch.count_nonzero(onehot_input.grad) > 0


class TestFromPretrained:
    """Test AlphaGenomeWrapper.from_pretrained class method."""

    def test_from_pretrained_returns_wrapper(self, tmp_path, mock_alphagenome_cls):
        mock_cls, mock_instance = mock_alphagenome_cls
        # Simulate a weights file existing (from_pretrained gets the path)
        fake_weights = tmp_path / "alphagenome.pt"
        fake_weights.touch()

        wrapper = AlphaGenomeWrapper.from_pretrained(
            weights_path=str(fake_weights),
            primary_modality="atac",
            primary_resolution=128,
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
            prediction_space="model",
        )
        assert isinstance(wrapper, AlphaGenomeWrapper)
        assert wrapper.prediction_space == "model"
        assert wrapper.primary_modality == "atac"
        assert wrapper.primary_resolution == 128
        assert wrapper.input_length == _TEST_INPUT

    def test_from_pretrained_organism(self, tmp_path, mock_alphagenome_cls):
        mock_cls, _ = mock_alphagenome_cls
        fake_weights = tmp_path / "alphagenome.pt"
        fake_weights.touch()

        wrapper = AlphaGenomeWrapper.from_pretrained(
            weights_path=str(fake_weights),
            organism="mouse",
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        assert wrapper.organism == "mouse"

    def test_from_pretrained_rejects_unknown_organism_before_loading(self, tmp_path, mock_alphagenome_cls):
        mock_cls, _ = mock_alphagenome_cls
        with pytest.raises(ValueError, match="choose one of \\['human', 'mouse'\\]"):
            AlphaGenomeWrapper.from_pretrained(weights_path=str(tmp_path / "alphagenome.pt"), organism="Mus_musculus")
        mock_cls.from_pretrained.assert_not_called()

    def test_from_pretrained_rejects_unknown_arguments(self, tmp_path, mock_alphagenome_cls):
        """A misspelled argument must fail instead of silently loading the default organism."""
        with pytest.raises(TypeError, match="organsim"):
            AlphaGenomeWrapper.from_pretrained(weights_path=str(tmp_path / "alphagenome.pt"), organsim="mouse")


class TestCreateFactory:
    """Test create_alphagenome factory function."""

    def test_create_alphagenome_returns_wrapper(self, mock_alphagenome_cls):
        wrapper = create_alphagenome(
            primary_modality="atac",
            primary_resolution=128,
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
            prediction_space="model",
        )
        assert isinstance(wrapper, AlphaGenomeWrapper)
        assert wrapper.prediction_space == "model"

    def test_create_alphagenome_injects_target_names(self, mock_alphagenome_cls):
        names = ["track_0", "track_1"]
        wrapper = create_alphagenome(
            target_names=names,
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        assert wrapper.target_names == names

    def test_create_alphagenome_replaces_head_for_target_names(self, mock_alphagenome_cls):
        """create_alphagenome replaces the primary modality head to match num_tracks."""
        from alphagenome_pytorch.heads import GenomeTracksHead

        names = ["track_0", "track_1", "track_2"]
        wrapper = create_alphagenome(
            target_names=names,
            primary_modality="atac",
            primary_resolution=128,
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        new_head = wrapper.model.heads["atac"]
        assert isinstance(new_head, GenomeTracksHead)
        # The new head's conv layer should have out_channels == len(target_names)
        conv = new_head.convs["128"]
        assert conv.weight.shape[1] == len(names)

    def test_create_alphagenome_no_head_replacement_without_target_names(self, mock_alphagenome_cls):
        """Without target_names the head is left as-is (original mock head)."""
        _, mock_instance = mock_alphagenome_cls
        wrapper = create_alphagenome(
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        # Head should still be the original mock head
        assert wrapper.model.heads["atac"] is mock_instance.heads["atac"]

    def test_create_alphagenome_ignores_species_list(self, mock_alphagenome_cls):
        """species_list is injected by BaseLightningModule but not used by AlphaGenome."""
        wrapper = create_alphagenome(
            species_list=["human"],
            input_length=_TEST_INPUT,
            bin_size=_BIN_SIZE,
            output_bins=_TEST_BINS,
        )
        assert isinstance(wrapper, AlphaGenomeWrapper)


class TestFromPretrainedHuggingFace:
    """Test HuggingFace Hub download path in from_pretrained."""

    def test_hf_download_called_when_no_path(self, mock_alphagenome_cls):
        """from_pretrained() with no weights_path should call hf_hub_download."""
        with patch(
            "huggingface_hub.hf_hub_download", return_value="/tmp/cached/model_all_folds.safetensors"
        ) as mock_dl:
            wrapper = AlphaGenomeWrapper.from_pretrained(
                input_length=_TEST_INPUT,
                bin_size=_BIN_SIZE,
                output_bins=_TEST_BINS,
            )
            mock_dl.assert_called_once_with(
                repo_id=ALPHAGENOME_HF_REPO,
                filename=ALPHAGENOME_HF_DEFAULT_FILE,
            )
            assert isinstance(wrapper, AlphaGenomeWrapper)

    def test_hf_download_uses_custom_repo_and_filename(self, mock_alphagenome_cls):
        """Custom repo_id and filename are forwarded to hf_hub_download."""
        with patch("huggingface_hub.hf_hub_download", return_value="/tmp/fold0.safetensors") as mock_dl:
            AlphaGenomeWrapper.from_pretrained(
                repo_id="myorg/myrepo",
                filename="model_fold_0.safetensors",
                input_length=_TEST_INPUT,
                bin_size=_BIN_SIZE,
                output_bins=_TEST_BINS,
            )
            mock_dl.assert_called_once_with(
                repo_id="myorg/myrepo",
                filename="model_fold_0.safetensors",
            )

    def test_hf_download_passes_token(self, mock_alphagenome_cls):
        """token reaches hf_hub_download so private repositories authenticate."""
        with patch("huggingface_hub.hf_hub_download", return_value="/tmp/cached/model.safetensors") as mock_dl:
            AlphaGenomeWrapper.from_pretrained(
                token="hf-secret",
                input_length=_TEST_INPUT,
                bin_size=_BIN_SIZE,
                output_bins=_TEST_BINS,
            )
            mock_dl.assert_called_once_with(
                repo_id=ALPHAGENOME_HF_REPO,
                filename=ALPHAGENOME_HF_DEFAULT_FILE,
                token="hf-secret",
            )

    def test_hf_download_passes_cache_dir(self, mock_alphagenome_cls):
        """cache_dir is forwarded as local_dir to hf_hub_download."""
        with patch("huggingface_hub.hf_hub_download", return_value="/custom/cache/model.safetensors") as mock_dl:
            AlphaGenomeWrapper.from_pretrained(
                cache_dir="/custom/cache",
                input_length=_TEST_INPUT,
                bin_size=_BIN_SIZE,
                output_bins=_TEST_BINS,
            )
            mock_dl.assert_called_once_with(
                repo_id=ALPHAGENOME_HF_REPO,
                filename=ALPHAGENOME_HF_DEFAULT_FILE,
                local_dir="/custom/cache",
            )

    def test_local_path_skips_hf_download(self, tmp_path, mock_alphagenome_cls):
        """Providing weights_path skips hf_hub_download entirely."""
        fake_weights = tmp_path / "local_model.safetensors"
        fake_weights.touch()

        with patch("huggingface_hub.hf_hub_download") as mock_dl:
            AlphaGenomeWrapper.from_pretrained(
                weights_path=str(fake_weights),
                input_length=_TEST_INPUT,
                bin_size=_BIN_SIZE,
                output_bins=_TEST_BINS,
            )
            mock_dl.assert_not_called()


class TestGradientCheckpointing:
    """Test disable_gradient_checkpointing()."""

    def test_disables_checkpointing_on_all_components(self, mock_alphagenome_cls) -> None:
        mock_cls, mock_instance = mock_alphagenome_cls
        # Give the mock sub-components a gradient_checkpointing attribute
        for component_name in ("encoder", "tower", "decoder"):
            component = MagicMock()
            component.gradient_checkpointing = True
            setattr(mock_instance, component_name, component)

        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        wrapper.disable_gradient_checkpointing()

        for component_name in ("encoder", "tower", "decoder"):
            assert getattr(mock_instance, component_name).gradient_checkpointing is False

    def test_setting_round_trips_and_is_reported(self, mock_alphagenome_cls) -> None:
        mock_cls, mock_instance = mock_alphagenome_cls
        for component_name in ("encoder", "tower", "decoder"):
            component = MagicMock()
            component.gradient_checkpointing = True
            setattr(mock_instance, component_name, component)

        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        assert wrapper.gradient_checkpointing is True
        wrapper.set_gradient_checkpointing(False)
        assert wrapper.gradient_checkpointing is False
        wrapper.set_gradient_checkpointing(True)
        assert wrapper.gradient_checkpointing is True
        assert all(getattr(mock_instance, n).gradient_checkpointing is True for n in ("encoder", "tower", "decoder"))

    def test_scoped_disabling_restores_each_component(self, mock_alphagenome_cls) -> None:
        """Encoder, tower and decoder are switched separately; a scoped change must not switch them all on."""
        from regrex.interpretation.tangermeme.wrappers import gradient_checkpointing_disabled

        mock_cls, mock_instance = mock_alphagenome_cls
        settings = {"encoder": True, "tower": False, "decoder": True}
        for component_name, enabled in settings.items():
            component = MagicMock()
            component.gradient_checkpointing = enabled
            setattr(mock_instance, component_name, component)

        wrapper = AlphaGenomeWrapper(input_length=_TEST_INPUT, bin_size=_BIN_SIZE, output_bins=_TEST_BINS)
        assert wrapper.gradient_checkpointing_state() == settings
        with gradient_checkpointing_disabled(wrapper):
            assert not wrapper.gradient_checkpointing
            assert all(getattr(mock_instance, n).gradient_checkpointing is False for n in settings)

        assert {n: getattr(mock_instance, n).gradient_checkpointing for n in settings} == settings


class TestLoadAlphagenomePretrained:
    """Tests for load_alphagenome_pretrained factory function."""

    @pytest.fixture
    def fake_weights(self, tmp_path):
        p = tmp_path / "model_all_folds.safetensors"
        p.touch()
        return p

    def test_returns_wrapper(self, fake_weights, mock_alphagenome_cls):
        wrapper = load_alphagenome_pretrained(
            weights_path=str(fake_weights),
            primary_modality="atac",
            input_length=_TEST_INPUT,
            prediction_space="model",
        )
        assert isinstance(wrapper, AlphaGenomeWrapper)
        assert wrapper.prediction_space == "model"

    def test_output_bins_derived_from_input_length(self, fake_weights, mock_alphagenome_cls):
        wrapper = load_alphagenome_pretrained(
            weights_path=str(fake_weights),
            input_length=_TEST_INPUT,
            primary_resolution=128,
        )
        assert wrapper.output_bins == _TEST_INPUT // 128
        assert wrapper.bin_size == 128

    def test_primary_modality_set(self, fake_weights, mock_alphagenome_cls):
        wrapper = load_alphagenome_pretrained(
            weights_path=str(fake_weights),
            primary_modality="dnase",
            input_length=_TEST_INPUT,
        )
        assert wrapper.primary_modality == "dnase"

    def test_organism_set(self, fake_weights, mock_alphagenome_cls):
        wrapper = load_alphagenome_pretrained(
            weights_path=str(fake_weights),
            organism="mouse",
            input_length=_TEST_INPUT,
        )
        assert wrapper.organism == "mouse"

    def test_target_names_populated_from_parquet(self, fake_weights, mock_alphagenome_cls, tmp_path):
        """target_names are read from a track_metadata parquet and filtered by modality."""
        import pandas as pd

        meta = pd.DataFrame(
            {
                "output_type": ["atac", "atac", "dnase"],
                "track_index": [0, 1, 0],
                "track_name": ["atac_track_0", "atac_track_1", "dnase_track_0"],
            }
        )
        parquet_path = tmp_path / "track_metadata_human.parquet"
        meta.to_parquet(str(parquet_path))

        wrapper = load_alphagenome_pretrained(
            weights_path=str(fake_weights),
            primary_modality="atac",
            input_length=_TEST_INPUT,
            track_metadata_path=str(parquet_path),
        )
        assert wrapper.target_names == ["atac_track_0", "atac_track_1"]

    def test_target_names_sorted_by_track_index(self, fake_weights, mock_alphagenome_cls, tmp_path):
        """Tracks are sorted by track_index, not by DataFrame row order."""
        import pandas as pd

        meta = pd.DataFrame(
            {
                "output_type": ["atac", "atac"],
                "track_index": [1, 0],
                "track_name": ["track_second", "track_first"],
            }
        )
        parquet_path = tmp_path / "track_metadata_human.parquet"
        meta.to_parquet(str(parquet_path))

        wrapper = load_alphagenome_pretrained(
            weights_path=str(fake_weights),
            primary_modality="atac",
            input_length=_TEST_INPUT,
            track_metadata_path=str(parquet_path),
        )
        assert wrapper.target_names == ["track_first", "track_second"]

    def test_target_names_empty_when_parquet_missing(self, fake_weights, mock_alphagenome_cls):
        """When track_metadata_path is None and auto-discovery fails, target_names is []."""
        with patch("importlib.resources.files", side_effect=ModuleNotFoundError("alphagenome_pytorch")):
            wrapper = load_alphagenome_pretrained(
                weights_path=str(fake_weights),
                primary_modality="atac",
                input_length=_TEST_INPUT,
                track_metadata_path=None,
            )
        assert wrapper.target_names == []

    def test_target_names_empty_when_parquet_unreadable(self, fake_weights, mock_alphagenome_cls, tmp_path):
        """A corrupt / unreadable parquet falls back gracefully to empty target_names."""
        bad_path = tmp_path / "bad.parquet"
        bad_path.write_text("not a parquet file")

        wrapper = load_alphagenome_pretrained(
            weights_path=str(fake_weights),
            primary_modality="atac",
            input_length=_TEST_INPUT,
            track_metadata_path=str(bad_path),
        )
        assert wrapper.target_names == []

    def test_accepts_injected_kwargs_and_rejects_unknown(self, fake_weights, mock_alphagenome_cls):
        """The Lightning module's injected arguments are accepted; anything else fails loudly."""
        wrapper = load_alphagenome_pretrained(
            weights_path=str(fake_weights),
            input_length=_TEST_INPUT,
            target_names=["a"],
            species_list=["human"],
        )
        assert isinstance(wrapper, AlphaGenomeWrapper)
        with pytest.raises(TypeError, match="some_hydra_injected_kwarg"):
            load_alphagenome_pretrained(
                weights_path=str(fake_weights),
                input_length=_TEST_INPUT,
                some_hydra_injected_kwarg="rejected",
            )
