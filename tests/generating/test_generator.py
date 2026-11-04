"""Tests for the SequenceGenerator and DesignOracle.

Test coverage includes:
- Oracle initialization and padding
- DesignOracle model-agnostic delegation
- Generator workflow
- Edge cases and error handling
- Integration with sequence providers
"""

from unittest.mock import Mock, patch

import numpy as np
import pytest
import torch
import torch.nn as nn

from regrex.data.inputs.sequences import GenomicRegionProvider, RandomSequenceProvider
from regrex.generating.generator import (
    DesignOracle,
    LedidiWithCallback,
    LoggingWrapper,
    MultiModelDesignOracle,
    SequenceGenerator,
    compute_sequence_stats,
    ledidi_with_callback,
)
from regrex.generating.objectives import (
    MeanOnStrength,
    ObjectiveComponent,
    QuietOff,
    WeightedCompositeObjective,
)
from regrex.models.base import BaseModel
from regrex.utils.generation_output_utils import parse_design_fasta
from regrex.utils.sequence_encoding import ONEHOT_N, ONEHOT_PAD, one_hot_to_seq_torch


class MockEnformer(nn.Module):
    """Mock Enformer model for testing.

    Implements forward() returning a dict (like real Enformer) for
    DesignOracle tests, AND predict_on_design() for
    DesignOracle / SequenceGenerator tests.
    """

    def __init__(self, output_shape=(896, 5313), track_value=1.0):
        super().__init__()
        self.output_shape = output_shape
        self.track_value = track_value
        self.target_names = [f"track_{i}" for i in range(output_shape[1])]
        self.model = torch.nn.Identity()
        self.model.use_checkpointing = False

    def forward(self, x):
        batch_size = x.shape[0]
        # Use same device as input
        output = torch.full((batch_size, *self.output_shape), self.track_value, device=x.device)
        return {"human": output}

    def predict_on_design(
        self,
        x,
        padding_mode="random",
        reduce="mean",
        target_tracks=None,
        species=None,
    ):
        """Minimal predict_on_design for DesignOracle compatibility."""
        batch_size = x.shape[0]
        n_tracks = len(target_tracks) if target_tracks is not None else self.output_shape[1]
        if reduce is not None:
            return torch.full((batch_size, n_tracks), self.track_value, device=x.device)
        # No reduce: return arbitrary number of bins
        return torch.full((batch_size, 16, n_tracks), self.track_value, device=x.device)

    def eval(self):
        return self

    def parameters(self):
        return []


def _reference_and_candidate_with_n_and_padding() -> tuple[torch.Tensor, torch.Tensor]:
    reference = torch.zeros(1, 4, 3)
    reference[0, 0, 0] = 1.0
    reference[0, :, 1] = torch.tensor(ONEHOT_N)
    reference[0, :, 2] = torch.tensor(ONEHOT_PAD)
    candidate = reference.clone()
    candidate[0, 0, 1] = 1.0
    candidate[0, :, 2] = 0.0
    candidate[0, 1, 2] = 1.0
    return reference, candidate


class TestSequenceGenerator:
    """Test the SequenceGenerator class."""

    def test_basic_initialization(self):
        """Test basic generator initialization."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)

        target_config = {"tracks": [0], "signals": [4.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)

        assert generator.models == [model]
        assert generator.sequence_provider == provider
        assert generator.target_configs == [target_config]

    def test_initialization_with_params(self):
        """Test initialization with custom parameters."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)
        method_params = {"learning_rate": 0.01, "num_steps": 100}
        logging_config = {"log_interval": 10}

        target_config = {"tracks": [0], "signals": [5.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=target_config,
            method_params=method_params,
            logging_config=logging_config,
        )

        assert generator.method_params == method_params
        assert generator.logging_config == logging_config

    def test_positional_logging_config_is_preserved(self, tmp_path):
        """The composite objective addition keeps existing positional callers valid."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=16)
        target_config = {"tracks": [0], "signals": [5.0]}
        logging_config = {"log_interval": 10}

        generator = SequenceGenerator(
            [model], provider, target_config, {"max_iter": 1}, logging_config, str(tmp_path), True
        )

        assert generator.logging_config == logging_config
        assert generator.output_path == tmp_path
        assert generator.log_all_predictions is True
        assert generator.generation_objective is None

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_generate_basic(self, mock_ledidi_with_callback):
        """Test basic generation workflow."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=2048, random_state=42)

        # Mock ledidi to return optimized sequence
        _ = provider.get_sequences(1)
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)

        # Actually call generate to execute the real code
        results = generator.generate()

        # Check that ledidi was called
        assert mock_ledidi_with_callback.called
        assert results is not None
        assert "designed_sequences" in results
        assert "original_predictions" in results
        assert "designed_predictions" in results
        assert "improvements" in results
        assert "target_predictions" in results

        # Verify result shapes
        assert results["original_sequences"].shape == (1, 4, 2048)
        assert results["designed_sequences"].shape == (1, 4, 2048)
        assert results["original_predictions"].shape == (1, 1)
        assert results["designed_predictions"].shape == (1, 1)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_generate_with_genomic_region_provider(self, mock_ledidi_with_callback, tmp_path):
        """Test that genomic regions reach generation as channels-first sequences."""
        genome_path = tmp_path / "genome.fasta"
        genome_path.write_text(">chr1\n" + "ACGT" * 64 + "\n")
        provider = GenomicRegionProvider(
            genome_path=str(genome_path),
            regions=[{"chrom": "chr1", "start": 50, "end": 100}],
        )
        mock_ledidi_with_callback.side_effect = lambda _oracle, x, _target, **_kwargs: x.detach()
        generator = SequenceGenerator(
            models=[MockEnformer(track_value=1.0)],
            sequence_provider=provider,
            target_configs={"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
        )

        results = generator.generate()

        assert results["original_sequences"].shape == (1, 4, 50)
        assert results["designed_sequences"].shape == (1, 4, 50)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_generate_with_history(self, mock_ledidi_with_callback):
        """Test generation workflow with optimization history."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0, 0.5, 0.1], "output_loss": [2.0, 1.0, 0.2], "total_loss": [3.0, 1.5, 0.3]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=target_config,
            method_params={"return_history": True},
        )

        results = generator.generate()

        assert results["optimization_history"] == history

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_generate_multiple_sequences(self, mock_ledidi_with_callback):
        """Test handling when ledidi returns multiple sequences."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=2048)

        # Ledidi returns 5 sequences
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X_optimized = torch.randn(5, 4, 2048, device=device)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [1.0], "total_loss": [2.0]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)

        results = generator.generate()

        # Should keep all sequences returned by ledidi
        assert results["designed_sequences"].shape == (5, 4, 2048)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_generate_custom_target(self, mock_ledidi_with_callback):
        """Test generation with custom target value."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=2048)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        custom_target = 10.0
        target_config = {"tracks": [0], "signals": [custom_target], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)

        results = generator.generate()

        # Move to CPU for comparison
        target_predictions_cpu = results["target_predictions"].cpu()
        assert torch.allclose(target_predictions_cpu, torch.tensor([[custom_target]]))

    def test_target_config_validation(self):
        """Test that target_config is properly used."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)
        target_config = {"tracks": [0], "signals": [3.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)

        # Verify target config is stored
        assert generator.target_configs[0]["signals"] == [3.0]
        assert generator.target_configs[0]["tracks"] == [0]

    def test_log_summary_stats(self):
        """Test summary statistics logging."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)
        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)

        # Create mock results
        results = {
            "improvements": torch.tensor([[2.5]]),
            "original_predictions": torch.tensor([[1.0]]),
            "designed_predictions": torch.tensor([[3.5]]),
        }

        # Should not raise error
        generator._log_summary_stats(results)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_log_results(self, mock_ledidi_with_callback):
        """Test W&B logging functionality with tables."""
        model = MockEnformer(output_shape=(896, 3))
        provider = RandomSequenceProvider(length=2048)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0, 0.5, 0.1], "output_loss": [2.0, 1.0, 0.2], "total_loss": [3.0, 1.5, 0.3]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=target_config,
            method_params={"return_history": True},
        )

        results = generator.generate()

        # Patch wandb where it's imported (inside log_results method)
        mock_summary = {}
        with patch("wandb.run") as mock_run, patch("wandb.log") as mock_log, patch("wandb.Table") as mock_table:
            mock_run.__bool__ = lambda self: True
            mock_run.summary = mock_summary
            generator.log_results(results)
            # Check that wandb.log was called with tables
            assert mock_log.called
            # Check that wandb.Table was called for summary tables
            assert mock_table.called

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_log_results_no_wandb(self, mock_ledidi_with_callback):
        """Test that logging handles missing W&B gracefully."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        # Patch wandb where it's imported (inside log_results method)
        with patch("wandb.run", None):
            # Should not raise error when wandb.run is None
            generator.log_results(results)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_results_structure(self, mock_ledidi_with_callback):
        """Test that results have the expected structure."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        # Check all expected keys are present
        expected_keys = [
            "original_sequences",
            "designed_sequences",
            "original_predictions",
            "designed_predictions",
            "target_predictions",
            "improvements",
            "edit_counts",
            "pairwise_edit_counts",
            "all_predictions_original",
            "all_predictions_designed",
            "optimization_history",
            "sequence_metadata",
            "model_info",
            "generation_params",
        ]

        for key in expected_keys:
            assert key in results

        # edit_counts should be a tensor with shape [n_seqs]
        assert results["edit_counts"].shape == (1,)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_cuda_availability(self, mock_ledidi_with_callback):
        """Test that generator handles CUDA availability."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)

        with patch("torch.cuda.is_available", return_value=False):
            results = generator.generate()

        assert results is not None
        assert mock_ledidi_with_callback.call_args.kwargs["device"] == torch.device("cpu")

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_explicit_ledidi_device_controls_pipeline(self, mock_ledidi_with_callback):
        model = MockEnformer(output_shape=(1, 1))
        provider = RandomSequenceProvider(length=16)
        captured = {}

        def capture_inputs(_oracle, sequence, targets, **kwargs):
            captured["sequence_device"] = sequence.device
            captured["target_device"] = targets.device
            captured["ledidi_device"] = kwargs["device"]
            return sequence.detach()

        mock_ledidi_with_callback.side_effect = capture_inputs
        generator = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs={"tracks": [0], "signals": [2.0]},
            method_params={"device": "cpu"},
        )

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.device_count") as mock_device_count,
            patch.object(MockEnformer, "to", return_value=model) as mock_to,
        ):
            generator.generate()

        mock_to.assert_called_once_with(torch.device("cpu"))
        mock_device_count.assert_not_called()
        assert captured == {
            "sequence_device": torch.device("cpu"),
            "target_device": torch.device("cpu"),
            "ledidi_device": "cpu",
        }

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_improvements_calculation(self, mock_ledidi_with_callback):
        """Test that improvements are calculated correctly."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=2048)

        # Create optimized sequence with higher prediction
        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        # Check improvement is calculated as difference
        expected_improvement = results["designed_predictions"] - results["original_predictions"]
        assert torch.allclose(results["improvements"], expected_improvement)


class TestGeneratorEdgeCases:
    """Test edge cases and error conditions."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_zero_improvement_target(self, mock_ledidi_with_callback):
        """Test generation with zero improvement target."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [0.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert results is not None

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_negative_improvement_target(self, mock_ledidi_with_callback):
        """Test generation with negative improvement (decrease activity)."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [-2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert results is not None

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_very_small_sequence(self, mock_ledidi_with_callback):
        """Test with very small design sequences."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=128)  # Minimum (1 bin)

        X_optimized = torch.randn(1, 4, 128)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert results["designed_sequences"].shape == (1, 4, 128)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_different_track_indices(self, mock_ledidi_with_callback):
        """Test that different track indices work correctly."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0, 100, 511], "signals": [2.0, 3.0, 1.5], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        # Should complete without error
        assert results is not None


class TestIntegrationWithSequenceProviders:
    """Test generator integration with different sequence providers."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_with_random_provider(self, mock_ledidi_with_callback):
        """Test generator with RandomSequenceProvider."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=2048, random_state=42)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert results["sequence_metadata"]["source"] == "random"

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_with_yaml_provider(self, mock_ledidi_with_callback):
        """Test generator with YamlSequenceProvider."""
        from regrex.data.inputs.sequences import YamlSequenceProvider

        model = MockEnformer()
        sequences = ["A" * 2048, "C" * 2048]
        provider = YamlSequenceProvider(sequences)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert results["sequence_metadata"]["source"] == "yaml"
        assert results["sequence_metadata"]["num_sequences"] == 2


class TestOracleRealExecution:
    """Test oracle with real execution paths."""

    def test_oracle_forward_real_execution(self):
        """Test that oracle forward pass actually executes."""
        enformer = MockEnformer(track_value=2.5)
        oracle = DesignOracle(model=enformer, target_tracks=[511], species="human", reduce="mean")

        # Create valid one-hot sequence
        x = torch.zeros(2, 4, 2048)
        x[:, 0, :] = 1.0  # All A's

        # Execute forward pass
        y = oracle(x)

        # Check output
        assert y.shape == (2, 1)
        assert torch.allclose(y, torch.tensor([[2.5], [2.5]]), atol=1e-5)


class TestPrepareTargetFromNames:
    """Test _prepare_target_from_names with different model types."""

    def _make_generator(self, model, track_targets):
        """Helper to create a SequenceGenerator with track name-based config."""
        provider = RandomSequenceProvider(length=2048)
        target_config = {
            "track_targets": track_targets,
            "sparsity_mode": "zero",
            "default_value": 0.0,
            "fuzzy_match": False,
            "species": "human",
            "reduce": "mean",
        }
        return SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)

    def test_flat_list_target_names(self):
        """Test with flat list target_names (finetuned model style)."""
        model = MockEnformer()
        model.target_names = ["track_A", "track_B", "track_C"]

        generator = self._make_generator(model, {"track_B": 5.0})
        target_tracks, y_bar, metadata = generator._prepare_target_from_names(
            torch.device("cpu"), model=generator.models[0], config=generator.target_configs[0]
        )

        # sparsity_mode="zero" returns all tracks
        assert target_tracks == [0, 1, 2]
        assert y_bar.shape[0] == 1  # batch dim
        assert y_bar.shape[1] == 3  # all 3 tracks
        assert metadata["n_specified_tracks"] == 1
        assert metadata["track_indices"] == [1]  # track_B is at index 1

    def test_fuzzy_names_resolving_to_same_track_raise(self):
        """Distinct requested names cannot select the same model output."""
        model = MockEnformer()
        model.target_names = ["ATAC:sample"]
        generator = self._make_generator(model, {"ATAC": 1.0, "atac:sample": 2.0})
        generator.target_configs[0]["fuzzy_match"] = True

        with pytest.raises(
            ValueError,
            match="Colliding requested/resolved names: 'ATAC' -> 'ATAC:sample'; 'atac:sample' -> 'ATAC:sample'",
        ):
            generator._prepare_target_from_names(
                torch.device("cpu"), model=generator.models[0], config=generator.target_configs[0]
            )

    def test_dict_target_names(self):
        """Test with dict target_names (pretrained/retrained model style)."""
        model = MockEnformer()
        model.target_names = {"human": ["track_X", "track_Y"], "mouse": ["track_Z"]}

        generator = self._make_generator(model, {"track_Y": 3.0})
        target_tracks, y_bar, metadata = generator._prepare_target_from_names(
            torch.device("cpu"), model=generator.models[0], config=generator.target_configs[0]
        )

        # sparsity_mode="zero" returns all tracks for the species
        assert target_tracks == [0, 1]
        assert y_bar.shape[0] == 1
        assert y_bar.shape[1] == 2  # 2 human tracks
        assert metadata["track_indices"] == [1]  # track_Y is at index 1

    def test_missing_target_names_raises(self):
        """Test that model without target_names raises ValueError."""
        model = MockEnformer()
        del model.target_names

        generator = self._make_generator(model, {"some_track": 1.0})
        with pytest.raises(ValueError, match="target_names"):
            generator._prepare_target_from_names(
                torch.device("cpu"), model=generator.models[0], config=generator.target_configs[0]
            )

    def test_wrong_species_raises(self):
        """Test that specifying a missing species raises ValueError."""
        model = MockEnformer()
        model.target_names = {"mouse": ["track_Z"]}

        generator = self._make_generator(model, {"track_Z": 1.0})
        # target_config has species="human" but model only has "mouse"
        with pytest.raises(ValueError, match="human"):
            generator._prepare_target_from_names(
                torch.device("cpu"), model=generator.models[0], config=generator.target_configs[0]
            )


class TestDesignOracle:
    """Test the DesignOracle wrapper."""

    def test_initialization(self):
        """Test basic DesignOracle initialization."""
        model = MockEnformer()
        oracle = DesignOracle(
            model=model,
            target_tracks=[0, 1],
            reduce="mean",
            padding_mode="random",
            species="human",
        )
        assert oracle.target_tracks == [0, 1]
        assert oracle.reduce == "mean"
        assert oracle.padding_mode == "random"
        assert oracle.species == "human"

    def test_forward_delegates_to_predict_on_design(self):
        """Test that forward() calls model.predict_on_design()."""
        model = MockEnformer(track_value=2.5)
        oracle = DesignOracle(
            model=model,
            target_tracks=[0],
            reduce="mean",
            species="human",
        )

        x = torch.zeros(2, 4, 2048)
        x[:, 0, :] = 1.0  # All A's
        y = oracle(x)

        assert y.shape == (2, 1)
        assert torch.allclose(y, torch.tensor([[2.5], [2.5]]))

    def test_forward_multiple_tracks(self):
        """Test with multiple target tracks."""
        model = MockEnformer(track_value=1.0)
        oracle = DesignOracle(
            model=model,
            target_tracks=[0, 100, 500],
            reduce="mean",
            species="human",
        )

        x = torch.zeros(1, 4, 2048)
        x[:, 0, :] = 1.0
        y = oracle(x)

        assert y.shape == (1, 3)

    def test_forward_no_reduce(self):
        """Test with reduce=None returns bins."""
        model = MockEnformer(track_value=1.0)
        oracle = DesignOracle(
            model=model,
            target_tracks=[0],
            reduce=None,
            species="human",
        )

        x = torch.zeros(1, 4, 2048)
        x[:, 0, :] = 1.0
        y = oracle(x)

        assert y.dim() == 3  # (B, bins, n_tracks)
        assert y.shape[0] == 1
        assert y.shape[2] == 1

    def test_all_tracks_when_none(self):
        """Test that target_tracks=None passes all tracks."""
        model = MockEnformer(output_shape=(896, 10), track_value=1.0)
        oracle = DesignOracle(
            model=model,
            target_tracks=None,
            reduce="mean",
            species="human",
        )

        x = torch.zeros(1, 4, 2048)
        x[:, 0, :] = 1.0
        y = oracle(x)

        assert y.shape == (1, 10)

    def test_freezes_model_parameters(self):
        """Test that DesignOracle freezes model parameters."""
        model = nn.Linear(4, 4)  # has real parameters
        # Give it predict_on_design
        model.predict_on_design = lambda x, **kw: torch.ones(x.shape[0], 1)

        oracle = DesignOracle(model=model, target_tracks=[0])

        for param in oracle.model.parameters():
            assert not param.requires_grad


class TestEditCounts:
    """Test edit count computation in generate()."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_edit_counts_present(self, mock_ledidi_with_callback):
        """Test that edit counts are computed."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert "edit_counts" in results
        assert results["edit_counts"].shape == (1,)
        assert results["edit_counts"][0].item() >= 0

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_edit_counts_multiple_sequences(self, mock_ledidi_with_callback):
        """Test edit counts with multiple designed sequences."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        X_optimized = torch.randn(3, 4, 256, device=device)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [1.0], "total_loss": [2.0]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert results["edit_counts"].shape == (3,)
        # Pairwise edit counts should be computed for multiple sequences
        assert results["pairwise_edit_counts"] is not None
        assert results["pairwise_edit_counts"].shape == (3, 3)
        # Diagonal should be zero
        for i in range(3):
            assert results["pairwise_edit_counts"][i, i] == 0
        # Should be symmetric
        assert results["pairwise_edit_counts"][0, 1] == results["pairwise_edit_counts"][1, 0]

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_pairwise_edit_counts_none_for_single(self, mock_ledidi_with_callback):
        """Test pairwise edit counts is None for single sequence."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert results["pairwise_edit_counts"] is None


class TestFastaOutput:
    """Test the new FASTA output format."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_fasta_with_target_names(self, mock_ledidi_with_callback, tmp_path):
        """Test FASTA output includes target names header."""
        model = MockEnformer(track_value=1.0)
        model.target_names = ["track_A", "track_B", "track_C"]
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {
            "track_targets": {"track_B": 5.0},
            "sparsity_mode": "zero",
            "default_value": 0.0,
            "fuzzy_match": False,
            "species": "human",
            "reduce": "mean",
        }
        generator = SequenceGenerator(
            models=[model], sequence_provider=provider, target_configs=target_config, output_path=str(tmp_path)
        )
        generator.generate()

        fasta_path = tmp_path / "sequences.fasta"
        assert fasta_path.exists()
        content = fasta_path.read_text()

        # Should have target names header
        assert ">target names: track_A, track_B, track_C" in content
        # Should have original sequence header
        assert ">original sequence" in content
        # Should have optimized_predictions line
        assert ">optimized_predictions:" in content
        assert "track_B:" in content
        # Should have edits line
        assert ">edits:" in content

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_fasta_no_all_predictions_by_default(self, mock_ledidi_with_callback, tmp_path):
        """Test FASTA output does not include all_predictions by default."""
        model = MockEnformer(track_value=1.0)
        model.target_names = ["track_A", "track_B", "track_C"]
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {
            "track_targets": {"track_B": 5.0},
            "sparsity_mode": "ignore",
            "fuzzy_match": False,
            "species": "human",
            "reduce": "mean",
        }
        generator = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=target_config,
            output_path=str(tmp_path),
            log_all_predictions=False,
        )
        generator.generate()

        fasta_path = tmp_path / "sequences.fasta"
        content = fasta_path.read_text()
        assert ">all_predictions:" not in content

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_fasta_with_all_predictions(self, mock_ledidi_with_callback, tmp_path):
        """Test FASTA output includes all_predictions when enabled."""
        model = MockEnformer(track_value=1.0)
        model.target_names = ["track_A", "track_B", "track_C"]
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {
            "track_targets": {"track_B": 5.0},
            "sparsity_mode": "zero",
            "default_value": 0.0,
            "fuzzy_match": False,
            "species": "human",
            "reduce": "mean",
        }
        generator = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=target_config,
            output_path=str(tmp_path),
            log_all_predictions=True,
        )
        generator.generate()

        fasta_path = tmp_path / "sequences.fasta"
        content = fasta_path.read_text()
        # sparsity_mode="zero" gives all predictions in designed_predictions
        assert ">all_predictions:" in content

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_fasta_legacy_format_still_works(self, mock_ledidi_with_callback, tmp_path):
        """Test that legacy (index-based) config still produces valid FASTA."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(
            models=[model], sequence_provider=provider, target_configs=target_config, output_path=str(tmp_path)
        )
        generator.generate()

        fasta_path = tmp_path / "sequences.fasta"
        assert fasta_path.exists()
        content = fasta_path.read_text()
        assert ">original sequence" in content
        assert ">designed" in content


class TestGetAllTrackNames:
    """Test the _get_all_track_names helper."""

    def test_flat_list(self):
        """Test with flat list target_names."""
        model = MockEnformer()
        model.target_names = ["track_A", "track_B"]
        provider = RandomSequenceProvider(length=256)
        target_config = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        assert generator._get_all_track_names() == [["track_A", "track_B"]]

    def test_dict_species(self):
        """Test with dict target_names (multi-species)."""
        model = MockEnformer()
        model.target_names = {"human": ["h1", "h2"], "mouse": ["m1"]}
        provider = RandomSequenceProvider(length=256)
        target_config = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        assert generator._get_all_track_names() == [["h1", "h2"]]

    def test_no_target_names(self):
        """Test with model without target_names raises ValueError."""
        model = MockEnformer()
        del model.target_names
        provider = RandomSequenceProvider(length=256)
        target_config = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        with pytest.raises(ValueError, match="does not have 'target_names'"):
            generator._get_all_track_names()

    def test_batch_processing(self):
        """Test that oracle handles different batch sizes."""
        model = MockEnformer(track_value=3.0)
        oracle = DesignOracle(model=model, target_tracks=[0], reduce="mean")

        for batch_size in [1, 4, 8]:
            x = torch.randn(batch_size, 4, 2048)
            y = oracle(x)
            assert y.shape == (batch_size, 1)


class TestComputeSequenceStats:
    """Test the compute_sequence_stats helper."""

    def test_all_a(self):
        """All A's: GC=0, frac_A=1."""
        x = torch.zeros(4, 100)
        x[0, :] = 1.0  # A channel
        stats = compute_sequence_stats(x)
        assert stats["gc_content"] == pytest.approx(0.0)
        assert stats["frac_A"] == pytest.approx(1.0)
        assert stats["frac_C"] == pytest.approx(0.0)
        assert stats["frac_G"] == pytest.approx(0.0)
        assert stats["frac_T"] == pytest.approx(0.0)

    def test_all_gc(self):
        """Half G, half C: GC=1."""
        x = torch.zeros(4, 100)
        x[1, :50] = 1.0  # C
        x[2, 50:] = 1.0  # G
        stats = compute_sequence_stats(x)
        assert stats["gc_content"] == pytest.approx(1.0)
        assert stats["frac_C"] == pytest.approx(0.5)
        assert stats["frac_G"] == pytest.approx(0.5)

    def test_equal_composition(self):
        """25% each nucleotide: GC=0.5."""
        x = torch.zeros(4, 100)
        x[0, :25] = 1.0  # A
        x[1, 25:50] = 1.0  # C
        x[2, 50:75] = 1.0  # G
        x[3, 75:] = 1.0  # T
        stats = compute_sequence_stats(x)
        assert stats["gc_content"] == pytest.approx(0.5)
        assert stats["frac_A"] == pytest.approx(0.25)
        assert stats["frac_C"] == pytest.approx(0.25)
        assert stats["frac_G"] == pytest.approx(0.25)
        assert stats["frac_T"] == pytest.approx(0.25)

    def test_batched_input(self):
        """3D input uses first sample only."""
        x = torch.zeros(2, 4, 100)
        x[0, 0, :] = 1.0  # first sample: all A
        x[1, 3, :] = 1.0  # second sample: all T
        stats = compute_sequence_stats(x)
        assert stats["frac_A"] == pytest.approx(1.0)
        assert stats["frac_T"] == pytest.approx(0.0)

    def test_fractions_sum_to_one(self):
        """Fractions should sum to 1."""
        x = torch.randn(4, 200)
        x = torch.softmax(x, dim=0)  # valid one-hot-ish
        stats = compute_sequence_stats(x)
        total = stats["frac_A"] + stats["frac_C"] + stats["frac_G"] + stats["frac_T"]
        assert total == pytest.approx(1.0)


class TestSequenceStatsInResults:
    """Test that sequence stats are included in generate() results."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_stats_in_results(self, mock_ledidi_with_callback):
        """Test that original_stats and designed_stats are in results."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert "original_stats" in results
        assert "designed_stats" in results
        assert "gc_content" in results["original_stats"]
        assert len(results["designed_stats"]) == 1
        assert "gc_content" in results["designed_stats"][0]
        # GC content should be between 0 and 1
        assert 0.0 <= results["original_stats"]["gc_content"] <= 1.0
        assert 0.0 <= results["designed_stats"][0]["gc_content"] <= 1.0


class _ConstantOracle(nn.Module):
    """Tiny oracle that returns a constant value regardless of input.

    Used to test early stopping tolerance in isolation: the output never
    changes, so output_loss is constant and early stopping must trigger.
    """

    def __init__(self, value: float = 1.5, n_tracks: int = 1):
        super().__init__()
        self._value = value
        self._n_tracks = n_tracks

    def forward(self, x):
        batch_size = x.shape[0]
        return torch.full((batch_size, self._n_tracks), self._value)


class TestTrajectoryCapture:
    def test_captures_pre_update_state_at_first_and_interval_iterations(self) -> None:
        designer = LedidiWithCallback(
            _ConstantOracle(value=1.0),
            shape=(4, 8),
            trajectory_interval=2,
            return_history=True,
            max_iter=4,
            early_stopping_iter=10,
            batch_size=3,
            verbose=False,
        )
        sequence = torch.zeros(1, 4, 8)
        sequence[:, 0, :] = 1.0

        _, history = designer.fit_transform(sequence, torch.tensor([[2.0]]))

        assert [entry["iteration"] for entry in history["trajectory"]] == [1, 2, 4]
        entry = history["trajectory"][0]
        assert entry["sequence_indices"].shape == (8,)
        assert entry["sampled_sequence_indices"].shape == (3, 8)
        assert entry["nucleotide_probabilities"].shape == (4, 8)
        assert entry["weights"].shape == (4, 8)
        assert entry["sampled_input_loss"].shape == (3,)
        assert entry["sampled_output_loss"].shape == (3,)
        assert entry["sampled_total_loss"].shape == (3,)

    def test_capture_is_off_by_default(self) -> None:
        designer = LedidiWithCallback(
            _ConstantOracle(value=1.0),
            shape=(4, 8),
            return_history=True,
            max_iter=1,
            early_stopping_iter=10,
            verbose=False,
        )
        sequence = torch.zeros(1, 4, 8)
        sequence[:, 0, :] = 1.0

        _, history = designer.fit_transform(sequence, torch.tensor([[2.0]]))

        assert history["trajectory"] == []

    def test_mean_input_loss_preserves_batch_scale_and_candidate_ranking(self) -> None:
        designer = LedidiWithCallback(
            _ConstantOracle(),
            shape=(4, 1),
            input_loss=torch.nn.L1Loss(reduction="mean"),
            batch_size=2,
        )
        references = torch.zeros(2, 4, 1)
        references[:, 0, :] = 1
        samples = references.clone()
        samples[1, 0, :] = 0
        samples[1, 1, :] = 1

        penalties = designer._per_sequence_input_loss(samples, references, torch.ones(1, dtype=torch.bool))
        batch_penalty = designer.input_loss(samples, references) / (samples.shape[0] * 2)
        sampled_totals = torch.tensor([0.2, 0.0]) + penalties

        torch.testing.assert_close(penalties, torch.tensor([0.0, 0.125]))
        torch.testing.assert_close(penalties.mean(), batch_penalty)
        assert sampled_totals.argmin().item() == 1

    def test_sum_input_loss_preserves_canonical_edit_count_scale(self) -> None:
        designer = LedidiWithCallback(
            _ConstantOracle(),
            shape=(4, 1),
            input_loss=torch.nn.L1Loss(reduction="sum"),
            batch_size=2,
        )
        references = torch.zeros(2, 4, 1)
        references[:, 0, :] = 1
        samples = references.clone()
        samples[1, 0, :] = 0
        samples[1, 1, :] = 1

        penalties = designer._per_sequence_input_loss(samples, references, torch.ones(1, dtype=torch.bool))
        batch_penalty = designer.input_loss(samples, references) / (samples.shape[0] * 2)

        torch.testing.assert_close(penalties, torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(penalties.mean(), batch_penalty)

    def test_sum_output_loss_matches_batch_scale_and_candidate_ranking(self) -> None:
        designer = LedidiWithCallback(
            _ConstantOracle(),
            shape=(4, 1),
            output_loss=torch.nn.MSELoss(reduction="sum"),
            batch_size=2,
        )
        predictions = torch.tensor([[1.0], [2.0]])
        targets = torch.zeros_like(predictions)

        output_contributions = designer._per_sequence_output_loss(predictions, targets)
        input_contributions = torch.tensor([4.0, 0.0])
        candidate_totals = output_contributions + input_contributions

        torch.testing.assert_close(output_contributions, torch.tensor([2.0, 8.0]))
        torch.testing.assert_close(candidate_totals.mean(), designer.output_loss(predictions, targets) + 2.0)
        assert candidate_totals.argmin().item() == 0

    def test_sum_output_loss_can_replace_baseline_with_batched_candidate(self) -> None:
        class FixedEditOracle(nn.Module):
            def forward(self, sequence: torch.Tensor) -> torch.Tensor:
                return sequence[:, 1, :1] * (1 - 0.75**0.5)

        initial_weights = torch.zeros(1, 4, 1)
        initial_weights[:, 1, :] = 100.0
        designer = LedidiWithCallback(
            FixedEditOracle(),
            shape=(4, 1),
            output_loss=torch.nn.MSELoss(reduction="sum"),
            initial_weights=initial_weights,
            l=0.0,
            batch_size=2,
            max_iter=1,
            early_stopping_iter=2,
            return_history=True,
            verbose=False,
        )
        sequence = torch.zeros(1, 4, 1)
        sequence[:, 0, :] = 1.0

        designed, history = designer.fit_transform(sequence, torch.ones(1, 1))

        torch.testing.assert_close(torch.tensor(history["output_loss"]), torch.tensor([1.5]))
        assert designed.shape == (2, 4, 1)
        assert torch.equal(designed.argmax(dim=1), torch.ones(2, 1, dtype=torch.long))

    def test_sum_per_sequence_output_loss_matches_scalar_candidate_scale(self) -> None:
        class SumPerSequenceLoss(torch.nn.Module):
            reduction = "sum"

            def per_sequence_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return (predictions - targets).square().mean(dim=-1)

            def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return self.per_sequence_loss(predictions, targets).sum()

        loss = SumPerSequenceLoss()
        designer = LedidiWithCallback(_ConstantOracle(), shape=(4, 1), output_loss=loss, batch_size=2)
        predictions = torch.tensor([[1.0], [2.0]])
        targets = torch.zeros_like(predictions)

        output_contributions = designer._per_sequence_output_loss(predictions, targets)
        candidate_totals = output_contributions + torch.tensor([4.0, 0.0])

        torch.testing.assert_close(output_contributions, torch.tensor([2.0, 8.0]))
        torch.testing.assert_close(candidate_totals.mean(), loss(predictions, targets) + 2.0)
        assert candidate_totals.argmin().item() == 0

    def test_ambiguous_per_sequence_output_loss_is_rejected_before_optimization(self) -> None:
        class AmbiguousPerSequenceLoss(torch.nn.Module):
            def per_sequence_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return (predictions - targets).square().mean(dim=-1)

            def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return self.per_sequence_loss(predictions, targets).mean()

        with pytest.raises(ValueError, match="output_loss.reduction='sum' or 'mean'"):
            LedidiWithCallback(
                _ConstantOracle(),
                shape=(4, 1),
                output_loss=AmbiguousPerSequenceLoss(),
                trajectory_interval=1,
            )

    def test_non_decomposable_output_loss_is_rejected_before_optimization(self) -> None:
        with pytest.raises(ValueError, match="trajectory capture requires output_loss"):
            LedidiWithCallback(
                _ConstantOracle(n_tracks=2),
                shape=(4, 1),
                output_loss=torch.nn.MSELoss(reduction="none"),
                trajectory_interval=1,
            )

    def test_non_decomposable_output_loss_is_rejected_for_trajectories(self) -> None:
        designer = LedidiWithCallback(
            _ConstantOracle(),
            shape=(4, 1),
            output_loss=torch.nn.MSELoss(reduction="none"),
            batch_size=2,
        )
        predictions = torch.zeros(2, 1)

        with pytest.raises(ValueError, match="trajectory capture requires output_loss"):
            designer._per_sequence_output_loss(predictions, predictions)

    def test_non_decomposable_input_loss_is_rejected_for_trajectories(self) -> None:
        designer = LedidiWithCallback(
            _ConstantOracle(),
            shape=(4, 1),
            input_loss=torch.nn.L1Loss(reduction="none"),
            batch_size=2,
        )
        references = torch.zeros(2, 4, 1)

        with pytest.raises(ValueError, match="reduction='sum' or 'mean'"):
            designer._per_sequence_input_loss(
                references,
                references,
                torch.ones(1, dtype=torch.bool),
            )

    def test_trajectory_does_not_require_scalar_history(self) -> None:
        designer = LedidiWithCallback(
            _ConstantOracle(value=1.0),
            shape=(4, 8),
            trajectory_interval=1,
            return_history=False,
            max_iter=1,
            early_stopping_iter=10,
            verbose=False,
        )
        sequence = torch.zeros(1, 4, 8)
        sequence[:, 0, :] = 1.0

        _, history = designer.fit_transform(sequence, torch.tensor([[2.0]]))

        assert len(history["trajectory"]) == 1
        assert history["input_loss"] == []

    def test_captures_named_component_losses(self) -> None:
        class ComponentObjective(torch.nn.Module):
            reduction = "mean"

            def forward(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return self.per_sequence_loss(predictions, targets).mean()

            def per_sequence_loss(self, predictions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                return (predictions - targets).square().mean(dim=-1)

            def component_per_sequence_losses(
                self,
                predictions: torch.Tensor,
                targets: torch.Tensor,
            ) -> dict[str, torch.Tensor]:
                return {"signal": self.per_sequence_loss(predictions, targets)}

        designer = LedidiWithCallback(
            _ConstantOracle(value=1.0, n_tracks=2),
            shape=(4, 8),
            output_loss=ComponentObjective(),
            trajectory_interval=1,
            return_history=True,
            max_iter=1,
            early_stopping_iter=10,
            batch_size=2,
            verbose=False,
        )
        sequence = torch.zeros(1, 4, 8)
        sequence[:, 0, :] = 1.0

        _, history = designer.fit_transform(sequence, torch.ones(1, 2))

        assert set(history["component_losses"]) == {"signal"}
        assert set(history["trajectory"][0]["component_losses"]) == {"signal"}
        assert history["trajectory"][0]["sampled_component_losses"]["signal"].shape == (2,)

    @pytest.mark.parametrize("value", [0, -1, 1.5, True])
    def test_interval_must_be_positive_integer(self, value: object) -> None:
        with pytest.raises(ValueError, match="trajectory_interval"):
            LedidiWithCallback(
                _ConstantOracle(),
                shape=(4, 8),
                trajectory_interval=value,
            )


class TestEarlyStoppingTolerance:
    """Test that LedidiWithCallback uses min_improvement for early stopping."""

    def test_min_improvement_stored(self):
        """min_improvement parameter is stored on the instance."""
        oracle = _ConstantOracle()
        designer = LedidiWithCallback(oracle, shape=(4, 100), min_improvement=0.05)
        assert designer.min_improvement == 0.05

    def test_min_improvement_default(self):
        """Default min_improvement is 1e-4."""
        oracle = _ConstantOracle()
        designer = LedidiWithCallback(oracle, shape=(4, 100))
        assert designer.min_improvement == 1e-4

    @pytest.mark.parametrize("min_improvement", [-0.1, float("nan"), float("inf"), float("-inf")])
    def test_non_finite_or_negative_min_improvement_raises(self, min_improvement):
        with pytest.raises(ValueError, match="min_improvement must be finite and non-negative"):
            LedidiWithCallback(_ConstantOracle(), shape=(4, 100), min_improvement=min_improvement)

    def test_improvement_tolerance_is_sign_safe(self):
        designer = LedidiWithCallback(_ConstantOracle(), shape=(4, 100), min_improvement=0.1)

        assert designer._is_improvement(-11.1, -10.0)
        assert not designer._is_improvement(-10.5, -10.0)
        assert designer._is_improvement(8.9, 10.0)

    def test_callback_receives_n_iter_wo_improvement(self):
        """Callback receives n_iter_wo_improvement as 6th argument."""
        callback_args = []

        def capture_callback(*args):
            callback_args.append(args)

        oracle = _ConstantOracle(value=1.0)

        designer = LedidiWithCallback(
            oracle,
            shape=(4, 10),
            callback=capture_callback,
            max_iter=3,
            early_stopping_iter=100,
            batch_size=1,
            verbose=False,
        )

        X = torch.zeros(1, 4, 10)
        X[0, 0, :] = 1.0  # all A's
        y_bar = torch.tensor([[2.0]])

        designer.fit_transform(X, y_bar)

        # Callback should have been called max_iter times
        assert len(callback_args) == 3
        # Each call should have 6 arguments
        for args in callback_args:
            assert len(args) == 6, f"Expected 6 callback args, got {len(args)}: {args}"
            _iteration, _input_loss, _output_loss, _total_loss, _mean_edits, n_iter_wo = args
            assert isinstance(n_iter_wo, int)

    def test_early_stopping_with_tolerance(self):
        """Early stopping triggers when loss improvement is below min_improvement threshold."""
        callback_args = []

        def capture_callback(*args):
            callback_args.append(args)

        oracle = _ConstantOracle(value=1.5)

        designer = LedidiWithCallback(
            oracle,
            shape=(4, 10),
            callback=capture_callback,
            min_improvement=0.1,  # Large tolerance: require 10% improvement
            max_iter=200,
            early_stopping_iter=5,  # Stop after 5 iterations without sufficient improvement
            batch_size=1,
            verbose=False,
        )

        X = torch.zeros(1, 4, 10)
        X[0, 0, :] = 1.0
        y_bar = torch.tensor([[2.0]])

        designer.fit_transform(X, y_bar)

        # Should have stopped early (well before max_iter=200) because
        # loss can't improve by 10% each step with constant model output
        assert len(callback_args) < 200, f"Expected early stopping before 200 iterations, ran {len(callback_args)}"
        # Callback is called before the patience counter increments,
        # so the last reported value is early_stopping_iter - 1
        last_n_iter_wo = callback_args[-1][5]
        assert last_n_iter_wo == 4


class TestMultiModelDesignOracle:
    """Test the MultiModelDesignOracle wrapper."""

    def test_initialization(self):
        """Test that MultiModelDesignOracle stores oracles in a ModuleList."""

        oracles = [
            DesignOracle(model=MockEnformer(track_value=1.0), target_tracks=[0], reduce="mean"),
            DesignOracle(model=MockEnformer(track_value=2.0), target_tracks=[0, 1], reduce="mean"),
        ]
        multi_oracle = MultiModelDesignOracle(oracles)
        assert len(multi_oracle.oracles) == 2

    def test_forward_concatenates_along_last_dim(self):
        """Outputs from all oracles must be concatenated on the last dim."""

        # Oracle 1: returns (B, 1)
        oracle1 = DesignOracle(
            model=MockEnformer(output_shape=(896, 5313), track_value=1.0), target_tracks=[0], reduce="mean"
        )
        # Oracle 2: returns (B, 2)
        oracle2 = DesignOracle(
            model=MockEnformer(output_shape=(896, 5313), track_value=2.0), target_tracks=[0, 1], reduce="mean"
        )

        multi_oracle = MultiModelDesignOracle([oracle1, oracle2])

        x = torch.zeros(3, 4, 2048)
        x[:, 0, :] = 1.0  # all A's
        y = multi_oracle(x)

        # Should be (B, 1 + 2) = (3, 3)
        assert y.shape == (3, 3)
        # First column comes from oracle1 (value 1.0)
        assert torch.allclose(y[:, :1], torch.ones(3, 1))
        # Last two columns come from oracle2 (value 2.0)
        assert torch.allclose(y[:, 1:], torch.full((3, 2), 2.0))

    def test_forward_single_oracle(self):
        """MultiModelDesignOracle with one oracle behaves like DesignOracle."""

        oracle = DesignOracle(model=MockEnformer(track_value=3.0), target_tracks=[0], reduce="mean")
        multi_oracle = MultiModelDesignOracle([oracle])

        x = torch.zeros(2, 4, 2048)
        x[:, 0, :] = 1.0
        y = multi_oracle(x)

        assert y.shape == (2, 1)
        assert torch.allclose(y, torch.full((2, 1), 3.0))


class TestMultiModelSequenceGenerator:
    """Test SequenceGenerator with multiple models."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_multimodel_generate_basic(self, mock_ledidi_with_callback):
        """Two models with separate index-based configs run to completion."""
        model1 = MockEnformer(track_value=1.0)
        model2 = MockEnformer(track_value=2.0)
        provider = RandomSequenceProvider(length=2048, random_state=42)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [0.5], "total_loss": [1.5]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_configs = [
            {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
            {"tracks": [0, 1], "signals": [3.0, 1.5], "species": "human", "reduce": "mean"},
        ]
        generator = SequenceGenerator(
            models=[model1, model2],
            sequence_provider=provider,
            target_configs=target_configs,
        )
        results = generator.generate()

        assert mock_ledidi_with_callback.called
        assert results is not None
        assert "designed_sequences" in results
        # Combined target: 1 track from model1 + 2 tracks from model2 = 3
        assert results["target_predictions"].shape == (1, 3)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_multimodel_combined_y_bar(self, mock_ledidi_with_callback):
        """Combined y_bar is the concatenation of per-model targets."""
        model1 = MockEnformer(track_value=1.0)
        model2 = MockEnformer(track_value=2.0)
        provider = RandomSequenceProvider(length=2048, random_state=42)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_configs = [
            {"tracks": [0], "signals": [5.0], "species": "human", "reduce": "mean"},
            {"tracks": [0], "signals": [7.0], "species": "human", "reduce": "mean"},
        ]
        generator = SequenceGenerator(
            models=[model1, model2],
            sequence_provider=provider,
            target_configs=target_configs,
        )
        results = generator.generate()

        # y_bar should be [5.0, 7.0] concatenated
        y_bar = results["target_predictions"].cpu()
        assert y_bar.shape == (1, 2)
        assert torch.allclose(y_bar, torch.tensor([[5.0, 7.0]]))

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_multimodel_shared_config(self, mock_ledidi_with_callback):
        """A single target_config dict is broadcast to all models."""
        model1 = MockEnformer(track_value=1.0)
        model2 = MockEnformer(track_value=2.0)
        provider = RandomSequenceProvider(length=2048, random_state=42)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        # Single config shared by both models
        target_config = {"tracks": [0], "signals": [4.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(
            models=[model1, model2],
            sequence_provider=provider,
            target_configs=target_config,
        )
        results = generator.generate()

        # Both models use the same 1-track config → combined target has 2 tracks
        assert results["target_predictions"].shape == (1, 2)

    def test_multimodel_mismatched_count_raises(self):
        """A list of models and a list of configs of different lengths raises ValueError."""
        model1 = MockEnformer()
        model2 = MockEnformer()
        provider = RandomSequenceProvider(length=2048)

        generator = SequenceGenerator(
            models=[model1, model2],
            sequence_provider=provider,
            target_configs=[
                {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"},
                {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                {"tracks": [0], "signals": [3.0], "species": "human", "reduce": "mean"},  # extra config
            ],
        )
        with pytest.raises(ValueError, match="Number of models"):
            generator.generate()

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_multimodel_target_metadata_is_list(self, mock_ledidi_with_callback):
        """target_metadata in results is a list when multiple models are used."""
        model1 = MockEnformer(track_value=1.0)
        model2 = MockEnformer(track_value=2.0)
        provider = RandomSequenceProvider(length=2048, random_state=42)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_configs = [
            {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
            {"tracks": [0], "signals": [3.0], "species": "human", "reduce": "mean"},
        ]
        generator = SequenceGenerator(
            models=[model1, model2],
            sequence_provider=provider,
            target_configs=target_configs,
        )
        results = generator.generate()

        assert isinstance(results["target_metadata"], list)
        assert len(results["target_metadata"]) == 2

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_single_model_unchanged(self, mock_ledidi_with_callback):
        """Single-model path is unchanged by the refactoring."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=2048, random_state=42)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        results = generator.generate()

        assert results["designed_sequences"].shape == (1, 4, 2048)
        assert isinstance(results["target_metadata"], list)
        assert len(results["target_metadata"]) == 1

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_multimodel_model_info_contains_list(self, mock_ledidi_with_callback):
        """model_info.model_class is a list of class names for multi-model."""
        model1 = MockEnformer(track_value=1.0)
        model2 = MockEnformer(track_value=2.0)
        provider = RandomSequenceProvider(length=2048, random_state=42)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_configs = [
            {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
            {"tracks": [0], "signals": [3.0], "species": "human", "reduce": "mean"},
        ]
        generator = SequenceGenerator(
            models=[model1, model2],
            sequence_provider=provider,
            target_configs=target_configs,
        )
        results = generator.generate()

        assert isinstance(results["model_info"]["model_class"], list)
        assert results["model_info"]["model_class"] == ["MockEnformer", "MockEnformer"]

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_multimodel_log_results_does_not_crash(self, mock_ledidi_with_callback):
        """log_results must not raise when target_metadata is a list (multi-model case).

        Regression test for AttributeError: 'list' object has no attribute 'get'
        that occurred in _log_sequence_analysis and log_results when called after
        a multi-model generation run.
        """
        model1 = MockEnformer(output_shape=(896, 3), track_value=1.0)
        model2 = MockEnformer(output_shape=(896, 3), track_value=2.0)
        provider = RandomSequenceProvider(length=2048, random_state=42)

        X_optimized = torch.randn(1, 4, 2048)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0, 0.5], "output_loss": [2.0, 1.0], "total_loss": [3.0, 1.5]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_configs = [
            {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
            {"tracks": [0], "signals": [3.0], "species": "human", "reduce": "mean"},
        ]
        generator = SequenceGenerator(
            models=[model1, model2],
            sequence_provider=provider,
            target_configs=target_configs,
            method_params={"return_history": True},
        )
        results = generator.generate()

        # Verify target_metadata is indeed a list (pre-condition for this test)
        assert isinstance(results["target_metadata"], list)

        mock_summary = {}
        with patch("wandb.run") as mock_run, patch("wandb.log") as mock_log:
            mock_run.__bool__ = lambda self: True
            mock_run.summary = mock_summary
            # Should not raise AttributeError
            generator.log_results(results)
            assert mock_log.called


# ---------------------------------------------------------------------------
# Additional coverage tests
# ---------------------------------------------------------------------------


def _make_generator(model=None, target_config=None):
    """Helper to create a SequenceGenerator with minimal config."""
    model = model or MockEnformer()
    provider = RandomSequenceProvider(length=256)
    target_config = target_config or {
        "tracks": [0],
        "signals": [2.0],
        "species": "human",
        "reduce": "mean",
    }
    return SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)


class TestOneHotToSequence:
    """Test one_hot_to_seq_torch and _one_hot_to_sequences."""

    def test_2d_all_a(self):
        x = torch.zeros(4, 10)
        x[0, :] = 1.0
        assert one_hot_to_seq_torch(x) == "A" * 10

    def test_2d_mixed(self):
        x = torch.zeros(4, 4)
        x[0, 0] = 1.0  # A
        x[1, 1] = 1.0  # C
        x[2, 2] = 1.0  # G
        x[3, 3] = 1.0  # T
        assert one_hot_to_seq_torch(x) == "ACGT"

    def test_3d_uses_first_sample(self):
        x = torch.zeros(2, 4, 5)
        x[0, 0, :] = 1.0
        x[1, 3, :] = 1.0
        # 3D input: first sample is all A
        assert one_hot_to_seq_torch(x[0]) == "A" * 5

    def test_sequences_batch(self):
        gen = _make_generator()
        x = torch.zeros(3, 4, 4)
        x[0, 0, :] = 1.0
        x[1, 1, :] = 1.0
        x[2, 2, :] = 1.0
        assert gen._one_hot_to_sequences(x) == ["AAAA", "CCCC", "GGGG"]

    def test_sequences_2d_returns_list(self):
        gen = _make_generator()
        x = torch.zeros(4, 3)
        x[3, :] = 1.0
        assert gen._one_hot_to_sequences(x) == ["TTT"]


class TestComputeTarget:
    """Test _compute_target."""

    def test_basic_addition(self):
        gen = _make_generator()
        y_orig = torch.tensor([[1.0, 2.0]])
        improvement = torch.tensor([[0.5, -0.5]])
        result = gen._compute_target(y_orig, improvement)
        assert torch.allclose(result, torch.tensor([[1.5, 1.5]]))


class TestPrepareTargetFromIndices:
    """Test _prepare_target_from_indices validation."""

    def test_missing_tracks_raises(self):
        gen = _make_generator(target_config={"signals": [1.0], "species": "human", "reduce": "mean"})
        with pytest.raises(ValueError, match="tracks"):
            gen._prepare_target_from_indices(torch.device("cpu"), config=gen.target_configs[0], model=gen.models[0])

    def test_missing_signals_raises(self):
        gen = _make_generator(target_config={"tracks": [0], "species": "human", "reduce": "mean"})
        with pytest.raises(ValueError, match="signals"):
            gen._prepare_target_from_indices(torch.device("cpu"), config=gen.target_configs[0], model=gen.models[0])

    def test_integer_tracks(self):
        gen = _make_generator(
            target_config={
                "tracks": 3,
                "signals": [1.0, 2.0, 3.0],
                "species": "human",
                "reduce": "mean",
            }
        )
        target_tracks, y_bar, metadata = gen._prepare_target_from_indices(
            torch.device("cpu"), config=gen.target_configs[0], model=gen.models[0]
        )
        assert target_tracks == [0, 1, 2]
        assert metadata["selected_tracks"] == [0, 1, 2]
        assert y_bar.shape == (1, 3)

    def test_list_tracks(self):
        gen = _make_generator(
            target_config={
                "tracks": [5, 10],
                "signals": [1.0, 2.0],
                "species": "human",
                "reduce": "mean",
            }
        )
        target_tracks, y_bar, metadata = gen._prepare_target_from_indices(
            torch.device("cpu"), config=gen.target_configs[0], model=gen.models[0]
        )
        assert target_tracks == [5, 10]
        assert metadata["selected_tracks"] == [5, 10]


class TestAnalyzeSequenceChanges:
    """Test _analyze_sequence_changes."""

    def test_identical_sequences(self):
        gen = _make_generator()
        x = torch.zeros(1, 4, 10)
        x[0, 0, :] = 1.0
        changes = gen._analyze_sequence_changes(x, x.clone())
        assert changes["n_changes"] == 0
        assert changes["positions"] == []

    def test_all_positions_changed(self):
        gen = _make_generator()
        orig = torch.zeros(1, 4, 10)
        orig[0, 0, :] = 1.0
        designed = torch.zeros(1, 4, 10)
        designed[0, 3, :] = 1.0
        changes = gen._analyze_sequence_changes(orig, designed)
        assert changes["n_changes"] == 10

    def test_with_snapshots(self):
        gen = _make_generator()
        L = 20
        orig = torch.zeros(1, 4, L)
        orig[0, 0, :] = 1.0
        designed = torch.zeros(1, 4, L)
        designed[0, 1, :] = 1.0
        snap_seq = torch.zeros(4, L)
        snap_seq[2, :] = 1.0
        snapshots = [{"sequence": snap_seq}]
        changes = gen._analyze_sequence_changes(orig, designed, sequence_snapshots=snapshots)
        assert "mutation_frequency" in changes
        assert "most_mutated_positions" in changes
        assert len(changes["mutation_frequency"]) == L

    def test_n_is_counted_and_padding_is_excluded(self):
        gen = _make_generator()
        reference, candidate = _reference_and_candidate_with_n_and_padding()

        changes = gen._analyze_sequence_changes(
            reference,
            candidate,
            sequence_snapshots=[{"sequence": candidate[0]}],
        )

        assert changes["n_changes"] == 1
        assert changes["positions"] == [1]
        assert changes["changes_per_position"] == [0, 1, 0]
        assert changes["mutation_frequency"] == [0, 1, 0]

    def test_partial_changes(self):
        gen = _make_generator()
        orig = torch.zeros(1, 4, 5)
        orig[0, 0, :] = 1.0
        designed = orig.clone()
        designed[0, :, 3] = 0.0
        designed[0, 1, 3] = 1.0  # pos 3: A→C
        designed[0, :, 4] = 0.0
        designed[0, 1, 4] = 1.0  # pos 4: A→C
        changes = gen._analyze_sequence_changes(orig, designed)
        assert changes["n_changes"] == 2
        assert changes["positions"] == [3, 4]


class TestLoggingWrapper:
    """Test the LoggingWrapper class."""

    def test_initialization(self):
        oracle = MockEnformer()
        x_orig = torch.zeros(1, 4, 100)
        wrapper = LoggingWrapper(oracle, x_orig, log_every_n=5, log_sequences=False)
        assert wrapper.call_count == 0
        assert wrapper.log_every_n == 5
        assert wrapper.log_sequences is False
        assert wrapper.sequence_snapshots == []
        assert wrapper.is_data_parallel is False

    def test_forward_increments_call_count(self):
        oracle = DesignOracle(model=MockEnformer(track_value=1.0), target_tracks=[0], reduce="mean")
        x_orig = torch.zeros(1, 4, 2048)
        x_orig[0, 0, :] = 1.0
        wrapper = LoggingWrapper(oracle, x_orig, log_every_n=100)
        x = torch.zeros(2, 4, 2048)
        x[:, 0, :] = 1.0
        with patch("wandb.run", None):
            wrapper(x)
            assert wrapper.call_count == 1
            wrapper(x)
            assert wrapper.call_count == 2

    def test_forward_returns_oracle_output(self):
        oracle = DesignOracle(model=MockEnformer(track_value=3.0), target_tracks=[0], reduce="mean")
        x_orig = torch.zeros(1, 4, 2048)
        x_orig[0, 0, :] = 1.0
        wrapper = LoggingWrapper(oracle, x_orig, log_every_n=100)
        x = torch.zeros(1, 4, 2048)
        x[:, 0, :] = 1.0
        with patch("wandb.run", None):
            y = wrapper(x)
        assert torch.allclose(y, torch.tensor([[3.0]]))

    def test_data_parallel_detection(self):
        oracle = torch.nn.DataParallel(MockEnformer())
        x_orig = torch.zeros(1, 4, 100)
        wrapper = LoggingWrapper(oracle, x_orig)
        assert wrapper.is_data_parallel is True

    def test_non_data_parallel(self):
        oracle = MockEnformer()
        x_orig = torch.zeros(1, 4, 100)
        wrapper = LoggingWrapper(oracle, x_orig)
        assert wrapper.is_data_parallel is False

    def test_logging_with_wandb(self):
        oracle = DesignOracle(model=MockEnformer(track_value=1.0), target_tracks=[0], reduce="mean")
        x_orig = torch.zeros(1, 4, 2048)
        x_orig[0, 0, :] = 1.0
        wrapper = LoggingWrapper(oracle, x_orig, log_every_n=1, log_sequences=True)
        x = torch.zeros(1, 4, 2048)
        x[:, 0, :] = 1.0
        with patch("wandb.run") as mock_run, patch("wandb.log") as mock_log:
            mock_run.__bool__ = lambda self: True
            wrapper(x)
        assert mock_log.called
        logged_keys = set(mock_log.call_args.args[0])
        assert logged_keys
        assert all(key.startswith("generation_realtime__") for key in logged_keys)
        assert all("/" not in key for key in logged_keys)
        assert len(wrapper.sequence_snapshots) == 1
        snap = wrapper.sequence_snapshots[0]
        assert snap["call_count"] == 1
        assert "prediction" in snap
        assert "n_edits" in snap

    def test_edit_logging_counts_n_and_excludes_padding(self):
        model = MockEnformer(output_shape=(1, 2))
        oracle = DesignOracle(model=model, target_tracks=[0, 1], reduce="mean")
        reference, candidate = _reference_and_candidate_with_n_and_padding()
        wrapper = LoggingWrapper(oracle, reference, log_every_n=1, log_sequences=True)

        with patch("wandb.run") as mock_run, patch("wandb.log") as mock_log:
            mock_run.__bool__ = lambda self: True
            wrapper(candidate)

        metrics = mock_log.call_args.args[0]
        assert metrics["generation_realtime__mean_edits"] == 1
        assert metrics["generation_realtime__min_edits"] == 1
        assert metrics["generation_realtime__max_edits"] == 1
        assert wrapper.sequence_snapshots[0]["n_edits"] == 1

    def test_no_snapshot_when_log_sequences_false(self):
        oracle = DesignOracle(model=MockEnformer(track_value=1.0), target_tracks=[0], reduce="mean")
        x_orig = torch.zeros(1, 4, 2048)
        x_orig[0, 0, :] = 1.0
        wrapper = LoggingWrapper(oracle, x_orig, log_every_n=1, log_sequences=False)
        x = torch.zeros(1, 4, 2048)
        x[:, 0, :] = 1.0
        with patch("wandb.run") as mock_run, patch("wandb.log"):
            mock_run.__bool__ = lambda self: True
            wrapper(x)
        assert wrapper.sequence_snapshots == []

    def test_no_log_when_not_multiple_of_log_every_n(self):
        oracle = DesignOracle(model=MockEnformer(track_value=1.0), target_tracks=[0], reduce="mean")
        x_orig = torch.zeros(1, 4, 2048)
        x_orig[0, 0, :] = 1.0
        wrapper = LoggingWrapper(oracle, x_orig, log_every_n=5, log_sequences=True)
        x = torch.zeros(1, 4, 2048)
        x[:, 0, :] = 1.0
        with patch("wandb.run") as mock_run, patch("wandb.log") as mock_log:
            mock_run.__bool__ = lambda self: True
            # Calls 1-4 should not trigger logging
            for _ in range(4):
                wrapper(x)
            assert not mock_log.called
            # Call 5 triggers logging
            wrapper(x)
            assert mock_log.called


class TestLogOptimizationHistory:
    """Test _log_optimization_history."""

    def test_no_wandb_run(self):
        gen = _make_generator()
        with patch("wandb.run", None):
            gen._log_optimization_history({"input_loss": [1.0], "output_loss": [1.0], "total_loss": [2.0]})

    def test_empty_history(self):
        gen = _make_generator()
        with patch("wandb.run") as mock_run:
            mock_run.__bool__ = lambda self: True
            gen._log_optimization_history({})
            gen._log_optimization_history(None)

    def test_logs_iterations(self):
        gen = _make_generator()
        history = {
            "input_loss": [1.0, 0.5],
            "output_loss": [2.0, 1.0],
            "total_loss": [3.0, 1.5],
            "mean_edits": [5.0, 3.0],
            "component_losses": {"signal": [2.0, 1.0]},
        }
        with patch("wandb.run") as mock_run, patch("wandb.log") as mock_log:
            mock_run.__bool__ = lambda self: True
            gen._log_optimization_history(history)
            assert mock_log.call_count == 2
            for iteration, call in enumerate(mock_log.call_args_list, start=1):
                assert "step" not in call.kwargs  # Never rewind W&B after live metrics.
                assert call.args[0]["generation__iteration"] == iteration
                assert (
                    call.args[0]["generation__component_loss__signal"]
                    == history["component_losses"]["signal"][iteration - 1]
                )
            mock_run.define_metric.assert_called_once_with("generation__*", step_metric="generation__iteration")

    def test_missing_mean_edits(self):
        gen = _make_generator()
        history = {
            "input_loss": [1.0],
            "output_loss": [2.0],
            "total_loss": [3.0],
        }
        with patch("wandb.run") as mock_run, patch("wandb.log") as mock_log:
            mock_run.__bool__ = lambda self: True
            gen._log_optimization_history(history)
            assert mock_log.call_count == 1
            logged_entry = mock_log.call_args_list[0][0][0]
            assert "generation__mean_edits" not in logged_entry


class TestLedidiWithCallbackFunction:
    """Test the ledidi_with_callback function validation."""

    def test_invalid_n_repeats_zero(self):
        with pytest.raises(ValueError, match="n_repeats"):
            ledidi_with_callback(Mock(), torch.zeros(1, 4, 10), torch.tensor([[1.0]]), n_repeats=0)

    def test_invalid_n_repeats_negative(self):
        with pytest.raises(ValueError, match="n_repeats"):
            ledidi_with_callback(Mock(), torch.zeros(1, 4, 10), torch.tensor([[1.0]]), n_repeats=-1)

    def test_invalid_n_repeats_float(self):
        with pytest.raises(ValueError, match="n_repeats"):
            ledidi_with_callback(Mock(), torch.zeros(1, 4, 10), torch.tensor([[1.0]]), n_repeats=1.5)

    def test_invalid_n_samples_zero(self):
        with pytest.raises(ValueError, match="n_samples"):
            ledidi_with_callback(Mock(), torch.zeros(1, 4, 10), torch.tensor([[1.0]]), n_samples=0)

    def test_invalid_n_samples_negative(self):
        with pytest.raises(ValueError, match="n_samples"):
            ledidi_with_callback(Mock(), torch.zeros(1, 4, 10), torch.tensor([[1.0]]), n_samples=-5)

    def test_trajectory_returns_records_without_scalar_history(self) -> None:
        sequence = torch.zeros(1, 4, 8)
        sequence[:, 0, :] = 1.0

        result = ledidi_with_callback(
            _ConstantOracle(value=1.0),
            sequence,
            torch.tensor([[2.0]]),
            trajectory_interval=1,
            return_history=False,
            max_iter=1,
            early_stopping_iter=10,
            verbose=False,
            device="cpu",
        )

        _, history = result
        assert len(history["trajectory"]) == 1
        assert history["total_loss"] == []

    @patch("regrex.generating.generator.LedidiWithCallback")
    def test_n_repeats_greater_than_one_returns_3d(self, MockLedidi):
        """Regression: n_repeats > 1 must not produce a 4D output tensor.

        Previously, the repeat dimension was not flattened, so the returned
        tensor had shape (n_repeats, n_samples, 4, L) instead of
        (n_repeats * n_samples, 4, L), crashing DesignOracle.forward().
        """
        L = 10
        n_repeats = 3
        per_run_shape = (1, 4, L)  # batch_size=1 per fit_transform call

        mock_designer = Mock()
        mock_designer.fit_transform.return_value = torch.ones(per_run_shape)
        mock_designer.to.return_value = mock_designer  # .to(device) must return self
        MockLedidi.return_value = mock_designer

        X = torch.zeros(1, 4, L)
        y_bar = torch.tensor([[1.0]])
        result = ledidi_with_callback(Mock(), X, y_bar, n_repeats=n_repeats, device="cpu")

        assert result.dim() == 3, f"Expected 3D tensor, got {result.dim()}D with shape {result.shape}"
        assert result.shape == (n_repeats * per_run_shape[0], 4, L)

    @patch("regrex.generating.generator.LedidiWithCallback")
    def test_ny_greater_than_one_with_n_repeats_greater_than_one(self, MockLedidi):
        """ny > 1 combined with n_repeats > 1 returns a 4D tensor (ny, n_repeats, 4, L).

        When multiple y_bar targets are provided AND n_repeats > 1, the ny dimension
        is NOT squeezed (because len(y_bar) > 1) and the repeat dimension IS flattened,
        yielding shape (ny, n_repeats * per_run_batch_size, 4, L).
        """
        L = 10
        ny = 2
        n_repeats = 3
        per_run_shape = (1, 4, L)  # batch_size=1 per fit_transform call

        mock_designer = Mock()
        mock_designer.fit_transform.return_value = torch.ones(per_run_shape)
        mock_designer.to.return_value = mock_designer
        MockLedidi.return_value = mock_designer

        X = torch.zeros(1, 4, L)
        y_bar = [torch.tensor([[1.0]]), torch.tensor([[2.0]])]
        result = ledidi_with_callback(Mock(), X, y_bar, n_repeats=n_repeats, device="cpu")

        assert result.dim() == 4, f"Expected 4D tensor, got {result.dim()}D with shape {result.shape}"
        assert result.shape == (ny, n_repeats * per_run_shape[0], 4, L)


class TestOptimizationTrajectoryPersistence:
    def test_saves_analysis_ready_archive(self, tmp_path) -> None:
        generator = _make_generator()
        generator.output_path = tmp_path
        history = {
            "trajectory": [
                {
                    "iteration": 1,
                    "best_sample_index": 0,
                    "sequence_indices": torch.tensor([0, 1, 2, 3]),
                    "sampled_sequence_indices": torch.tensor([[0, 1, 2, 3], [0, 1, 1, 3]]),
                    "nucleotide_probabilities": torch.full((4, 4), 0.25),
                    "weights": torch.zeros(4, 4),
                    "batch_input_loss": 1.0,
                    "batch_output_loss": 0.5,
                    "batch_total_loss": 0.7,
                    "input_loss": 1.0,
                    "sampled_input_loss": torch.tensor([1.0, 2.0]),
                    "output_loss": 0.5,
                    "sampled_output_loss": torch.tensor([0.5, 0.6]),
                    "edit_count": 1,
                    "sampled_edit_count": torch.tensor([1, 2]),
                    "total_loss": 0.7,
                    "sampled_total_loss": torch.tensor([0.7, 1.0]),
                    "component_losses": {"signal": 0.4},
                    "sampled_component_losses": {"signal": torch.tensor([0.4, 0.5])},
                }
            ]
        }

        paths = generator._save_optimization_trajectories(history)

        assert paths == [tmp_path / "optimization_trajectory.npz"]
        with np.load(paths[0]) as trajectory:
            np.testing.assert_array_equal(trajectory["iterations"], np.array([1]))
            assert trajectory["sampled_sequence_indices"].shape == (1, 2, 4)
            assert trajectory["nucleotide_probabilities"].shape == (1, 4, 4)
            assert trajectory["sampled_input_loss"].shape == (1, 2)
            np.testing.assert_allclose(trajectory["component__signal"], np.array([0.4]))
            assert trajectory["sampled_component__signal"].shape == (1, 2)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_generate_persists_captured_trajectory(self, mock_ledidi_with_callback, tmp_path) -> None:
        generator = _make_generator()
        generator.output_path = tmp_path
        designed = torch.zeros(1, 4, 256)
        designed[:, 0, :] = 1.0
        mock_ledidi_with_callback.return_value = [
            designed,
            {
                "trajectory": [
                    {
                        "iteration": 1,
                        "best_sample_index": 0,
                        "sequence_indices": torch.zeros(256, dtype=torch.long),
                        "sampled_sequence_indices": torch.zeros(1, 256, dtype=torch.long),
                        "nucleotide_probabilities": torch.full((4, 256), 0.25),
                        "weights": torch.zeros(4, 256),
                        "batch_input_loss": 0.0,
                        "batch_output_loss": 1.0,
                        "batch_total_loss": 1.0,
                        "input_loss": 0.0,
                        "sampled_input_loss": torch.zeros(1),
                        "output_loss": 1.0,
                        "sampled_output_loss": torch.ones(1),
                        "edit_count": 0,
                        "sampled_edit_count": torch.zeros(1, dtype=torch.long),
                        "total_loss": 1.0,
                        "sampled_total_loss": torch.ones(1),
                        "component_losses": {},
                        "sampled_component_losses": {},
                    }
                ]
            },
        ]

        results = generator.generate()

        trajectory_path = str(tmp_path / "optimization_trajectory.npz")
        assert results["save_paths"]["trajectory"] == [trajectory_path]
        assert (tmp_path / "optimization_trajectory.npz").exists()

        with (
            patch.object(generator, "_log_sequence_analysis"),
            patch("regrex.generating.generator.wandb.run") as mock_run,
            patch("regrex.generating.generator.wandb.log"),
            patch("regrex.generating.generator.wandb.Table"),
            patch("regrex.generating.generator.wandb.Artifact") as mock_artifact,
            patch("regrex.generating.generator.wandb.log_artifact") as mock_log_artifact,
        ):
            mock_run.__bool__ = lambda _self: True
            mock_run.summary = {}
            generator.log_results(results)

        mock_artifact.return_value.add_file.assert_any_call(trajectory_path)
        mock_log_artifact.assert_called_once_with(mock_artifact.return_value)

    def test_flattens_repeated_and_multi_target_histories(self, tmp_path) -> None:
        generator = _make_generator()
        generator.output_path = tmp_path

        paths = generator._save_optimization_trajectories([[{"trajectory": []}], [{"trajectory": []}]])

        assert paths == []


class TestSaveSequences:
    """Test _save_sequences output file contents."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_sequence_evolution_saved(self, mock_ledidi_with_callback, tmp_path):
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)
        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized
        target_config = {
            "tracks": [0],
            "signals": [2.0],
            "species": "human",
            "reduce": "mean",
        }
        gen = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=target_config,
            output_path=str(tmp_path),
        )
        results = gen.generate()

        # Inject fake snapshots and re-save
        snap_seq = torch.zeros(4, 256)
        snap_seq[0, :] = 1.0
        results["sequence_snapshots"] = [
            {"call_count": 10, "sequence": snap_seq, "prediction": 1.5, "n_edits": 3},
        ]
        paths = gen._save_sequences(results)

        evo_path = tmp_path / "sequence_evolution.txt"
        assert evo_path.exists()
        content = evo_path.read_text()
        assert "[10]" in content
        assert "[edits: 3]" in content
        assert "[pred: 1.5000]" in content
        assert paths["evolution"] is not None

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_multiple_designed_sequences_saved(self, mock_ledidi_with_callback, tmp_path):
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)
        X_optimized = torch.randn(3, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [1.0], "total_loss": [2.0]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]
        target_config = {
            "tracks": [0],
            "signals": [2.0],
            "species": "human",
            "reduce": "mean",
        }
        gen = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=target_config,
            output_path=str(tmp_path),
        )
        results = gen.generate()
        # No generation_objective, so the candidates are unordered draws, not ranks.
        assert (tmp_path / "designed_sequence_sample1.txt").exists()
        assert (tmp_path / "designed_sequence_sample2.txt").exists()
        assert (tmp_path / "designed_sequence_sample3.txt").exists()
        assert len(results["save_paths"]["designed"]) == 3

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_multimodel_fasta_legacy_format(self, mock_ledidi_with_callback, tmp_path):
        model1 = MockEnformer(track_value=1.0)
        model2 = MockEnformer(track_value=2.0)
        provider = RandomSequenceProvider(length=256, random_state=42)
        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized
        target_configs = [
            {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
            {"tracks": [0], "signals": [3.0], "species": "human", "reduce": "mean"},
        ]
        gen = SequenceGenerator(
            models=[model1, model2],
            sequence_provider=provider,
            target_configs=target_configs,
            output_path=str(tmp_path),
        )
        gen.generate()
        fasta_path = tmp_path / "sequences.fasta"
        assert fasta_path.exists()
        content = fasta_path.read_text()
        assert ">designed" in content
        assert ">original sequence" in content


class TestGetAllTrackNamesMultiModel:
    """Test _get_all_track_names with multi-model generator."""

    def test_multimodel_returns_first_model_names(self):
        model1 = MockEnformer()
        model1.target_names = ["h1", "h2", "h3"]
        model2 = MockEnformer()
        model2.target_names = ["m1"]
        provider = RandomSequenceProvider(length=256)
        target_configs = [
            {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"},
            {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"},
        ]
        gen = SequenceGenerator(
            models=[model1, model2],
            sequence_provider=provider,
            target_configs=target_configs,
        )
        assert gen._get_all_track_names() == [["h1", "h2", "h3"], ["m1"]]


class TestPrepareTargetFromNamesSparsityIgnore:
    """Test _prepare_target_from_names with sparsity_mode='ignore'."""

    def test_ignore_sparsity_returns_selected_tracks_only(self):
        model = MockEnformer()
        model.target_names = ["track_A", "track_B", "track_C"]
        provider = RandomSequenceProvider(length=256)
        target_config = {
            "track_targets": {"track_A": 3.0, "track_C": 7.0},
            "sparsity_mode": "ignore",
            "fuzzy_match": False,
            "species": "human",
            "reduce": "mean",
        }
        gen = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        target_tracks, y_bar, metadata = gen._prepare_target_from_names(
            torch.device("cpu"), model=gen.models[0], config=gen.target_configs[0]
        )
        assert target_tracks == [0, 2]
        assert y_bar.shape == (1, 2)
        assert metadata["n_specified_tracks"] == 2

    def test_empty_track_targets_raises(self):
        model = MockEnformer()
        model.target_names = ["track_A"]
        provider = RandomSequenceProvider(length=256)
        target_config = {
            "track_targets": {},
            "sparsity_mode": "ignore",
            "fuzzy_match": False,
            "species": "human",
            "reduce": "mean",
        }
        gen = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        with pytest.raises(ValueError, match="track_targets"):
            gen._prepare_target_from_names(torch.device("cpu"), model=gen.models[0], config=gen.target_configs[0])


class TestGenerateReturnDesigner:
    """Test generate() handling of return_designer ledidi param."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_return_designer_result_parsing(self, mock_ledidi_with_callback):
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)
        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_designer = Mock()
        history = {"input_loss": [1.0], "output_loss": [0.5], "total_loss": [1.5]}
        mock_ledidi_with_callback.return_value = [
            X_optimized,
            mock_designer,
            history,
        ]
        target_config = {
            "tracks": [0],
            "signals": [2.0],
            "species": "human",
            "reduce": "mean",
        }
        gen = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=target_config,
            method_params={"return_designer": True, "return_history": True},
        )
        results = gen.generate()
        assert results is not None
        assert results["optimization_history"] == history


class TestNormalisedListContract:
    """Regression tests verifying that model/config/metadata are always lists."""

    def test_single_model_stored_as_list(self):
        """A single model passed in a list stays as a list."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=256)
        target_config = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=target_config)
        assert isinstance(gen.models, list)
        assert len(gen.models) == 1
        assert gen.models[0] is model

    def test_single_config_broadcast_to_list(self):
        """A single target_config dict is broadcast to a list matching model count."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=256)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=tc)
        assert isinstance(gen.target_configs, list)
        assert len(gen.target_configs) == 1
        assert gen.target_configs[0] is tc

    def test_multi_config_broadcast(self):
        """A single dict broadcast to two models produces two identical entries."""
        m1 = MockEnformer()
        m2 = MockEnformer()
        provider = RandomSequenceProvider(length=256)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(models=[m1, m2], sequence_provider=provider, target_configs=tc)
        assert len(gen.target_configs) == 2
        assert gen.target_configs[0] == gen.target_configs[1]

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_target_metadata_always_list(self, mock_ledidi_with_callback):
        """target_metadata in results is always list[dict], even for a single model."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)
        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [0.5], "total_loss": [1.5]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        tc = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=tc)
        results = gen.generate()

        assert isinstance(results["target_metadata"], list)
        assert len(results["target_metadata"]) == 1
        assert isinstance(results["target_metadata"][0], dict)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_model_class_always_list(self, mock_ledidi_with_callback):
        """model_info['model_class'] is always a list, even for a single model."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)
        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        tc = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=tc)
        results = gen.generate()
        assert isinstance(results["model_info"]["model_class"], list)

    def test_get_all_track_names_fails_loudly(self):
        """_get_all_track_names raises ValueError when model lacks target_names."""
        model = MockEnformer()
        del model.target_names  # Remove default target_names to test fail path
        provider = RandomSequenceProvider(length=256)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(models=[model], sequence_provider=provider, target_configs=tc)

        with pytest.raises(ValueError, match="does not have 'target_names'"):
            gen._get_all_track_names()


class MockEnformerWithTracks(MockEnformer):
    """MockEnformer that exposes target_names for track-name tests."""

    def __init__(self, target_names, **kwargs):
        super().__init__(**kwargs)
        self.target_names = target_names


class TestHeterogeneousMultiModelTrackNames:
    """Regression tests for multi-model generators with different track names."""

    def test_get_all_track_names_concatenates(self):
        """_get_all_track_names returns names from ALL models, not just the first."""
        m1 = MockEnformerWithTracks(target_names=["alpha", "beta"])
        m2 = MockEnformerWithTracks(target_names=["gamma", "delta", "epsilon"])
        provider = RandomSequenceProvider(length=256)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(models=[m1, m2], sequence_provider=provider, target_configs=tc)

        names = gen._get_all_track_names()
        assert names == [["alpha", "beta"], ["gamma", "delta", "epsilon"]]

    def test_get_all_track_names_multispecies(self):
        """_get_all_track_names resolves species per model/config pair."""
        m1 = MockEnformerWithTracks(target_names={"human": ["h1", "h2"], "mouse": ["m1"]})
        m2 = MockEnformerWithTracks(target_names={"human": ["h3"], "mouse": ["m2", "m3"]})
        provider = RandomSequenceProvider(length=256)
        tc1 = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        tc2 = {"tracks": [0], "signals": [2.0], "species": "mouse", "reduce": "mean"}
        gen = SequenceGenerator(models=[m1, m2], sequence_provider=provider, target_configs=[tc1, tc2])

        names = gen._get_all_track_names()
        assert names == [["h1", "h2"], ["m2", "m3"]]

    def test_aggregate_metadata_concatenates(self):
        """_aggregate_metadata merges per-model metadata correctly."""
        meta1 = {
            "track_names_resolved": ["a", "b"],
            "track_indices": [0, 1],
            "on_target_prediction_indices": [0, 1],
            "selected_tracks": [0, 1],
            "signal_values": [1.0, 2.0],
            "track_spec": {"a": 1.0, "b": 2.0},
            "sparsity_mode": "ignore",
            "n_specified_tracks": 2,
            "n_total_tracks": 5,
        }
        meta2 = {
            "track_names_resolved": ["c"],
            "track_indices": [0],
            "on_target_prediction_indices": [0],
            "selected_tracks": None,
            "signal_values": [3.0],
            "track_spec": {"c": 3.0},
            "sparsity_mode": "zero",
            "n_specified_tracks": 1,
            "n_total_tracks": 3,
        }
        agg = SequenceGenerator._aggregate_metadata([meta1, meta2])

        assert agg["track_names_resolved"] == ["a", "b", "c"]
        # meta2 indices are offset by the two predictions selected from meta1
        assert agg["prediction_indices"] == [0, 1, 2]
        assert agg["signal_values"] == [1.0, 2.0, 3.0]
        assert agg["track_spec"] == {"a": 1.0, "b": 2.0, "c": 3.0}
        assert agg["sparsity_mode"] == "mixed"
        assert agg["n_prediction_tracks"] == 5
        assert agg["n_specified_tracks"] == 3
        assert agg["n_total_tracks"] == 8  # 5 + 3

    def test_aggregate_metadata_empty_list(self):
        """_aggregate_metadata with empty list returns sensible defaults."""
        agg = SequenceGenerator._aggregate_metadata([])
        assert agg["track_names_resolved"] is None
        assert agg["prediction_indices"] == []
        assert agg["signal_values"] == []
        assert agg["sparsity_mode"] == "ignore"

    def test_aggregate_metadata_zero_specified_tracks(self):
        """_aggregate_metadata when a model contributes zero specified tracks."""
        meta1 = {
            "track_names_resolved": ["a"],
            "track_indices": [0],
            "on_target_prediction_indices": [0],
            "selected_tracks": None,
            "signal_values": [1.0],
            "track_spec": {"a": 1.0},
            "sparsity_mode": "ignore",
            "n_specified_tracks": 1,
            "n_total_tracks": 3,
        }
        meta2 = {
            "track_names_resolved": None,
            "track_indices": [],
            "on_target_prediction_indices": [],
            "selected_tracks": None,
            "signal_values": [],
            "track_spec": {},
            "sparsity_mode": "ignore",
            "n_specified_tracks": 0,
            "n_total_tracks": 10,
        }
        agg = SequenceGenerator._aggregate_metadata([meta1, meta2])
        assert agg["track_names_resolved"] == ["a"]
        assert agg["prediction_indices"] == [0]
        assert agg["n_total_tracks"] == 13  # 3 + 10


class TestMultiModelTrackTargetsGenerate:
    """Test multi-model generate() with track_targets name-based configs."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_heterogeneous_name_based_generate(self, mock_ledidi_with_callback):
        """Two models with different track_targets configs generate successfully."""
        m1 = MockEnformerWithTracks(target_names=["alpha", "beta", "gamma"])
        m2 = MockEnformerWithTracks(target_names=["delta", "epsilon"])
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [0.5], "total_loss": [1.5]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_configs = [
            {
                "track_targets": {"beta": 5.0},
                "sparsity_mode": "ignore",
                "fuzzy_match": False,
                "species": "human",
                "reduce": "mean",
            },
            {
                "track_targets": {"delta": 3.0, "epsilon": 1.0},
                "sparsity_mode": "ignore",
                "fuzzy_match": False,
                "species": "human",
                "reduce": "mean",
            },
        ]
        gen = SequenceGenerator(
            models=[m1, m2],
            sequence_provider=provider,
            target_configs=target_configs,
        )
        results = gen.generate()

        assert mock_ledidi_with_callback.called
        # ignore mode: 1 track from m1 + 2 tracks from m2 = 3
        assert results["target_predictions"].shape == (1, 3)
        assert isinstance(results["target_metadata"], list)
        assert len(results["target_metadata"]) == 2
        # Each metadata should have track_names_resolved
        assert results["target_metadata"][0]["track_names_resolved"] == ["beta"]
        assert results["target_metadata"][1]["track_names_resolved"] == ["delta", "epsilon"]

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_mixed_config_styles_raises_or_works(self, mock_ledidi_with_callback):
        """Model 1 uses track_targets, model 2 uses legacy tracks indices."""
        m1 = MockEnformerWithTracks(target_names=["alpha", "beta"])
        m2 = MockEnformerWithTracks(target_names=["gamma", "delta"])
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [0.5], "total_loss": [1.5]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_configs = [
            {
                "track_targets": {"alpha": 2.0},
                "sparsity_mode": "ignore",
                "fuzzy_match": False,
                "species": "human",
                "reduce": "mean",
            },
            {
                "tracks": [0],
                "signals": [3.0],
                "species": "human",
                "reduce": "mean",
            },
        ]
        gen = SequenceGenerator(
            models=[m1, m2],
            sequence_provider=provider,
            target_configs=target_configs,
        )
        results = gen.generate()

        assert mock_ledidi_with_callback.called
        # 1 name-based track + 1 index-based track = 2
        assert results["target_predictions"].shape == (1, 2)
        # First model should have name-based metadata
        assert results["target_metadata"][0]["track_names_resolved"] == ["alpha"]
        # Index selection is resolved against the second oracle, not the first.
        assert results["target_metadata"][1]["track_names_resolved"] == ["gamma"]
        assert results["target_metadata"][1]["track_indices"] == [0]


class TestMultiModelFastaOutput:
    """Test FASTA output with multi-model track-name metadata."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_fasta_includes_per_model_track_names(self, mock_ledidi_with_callback, tmp_path):
        """FASTA header lists track names from all models."""
        m1 = MockEnformerWithTracks(target_names=["brain_D1", "brain_D2"])
        m2 = MockEnformerWithTracks(target_names=["liver_Hep"])
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        target_configs = [
            {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
            {"tracks": [0], "signals": [3.0], "species": "human", "reduce": "mean"},
        ]
        gen = SequenceGenerator(
            models=[m1, m2],
            sequence_provider=provider,
            target_configs=target_configs,
            output_path=str(tmp_path),
        )
        results = gen.generate()
        gen._save_sequences(results)

        fasta = (tmp_path / "sequences.fasta").read_text()
        # Header should contain track names from both models
        assert "brain_D1" in fasta
        assert "brain_D2" in fasta
        assert "liver_Hep" in fasta

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_fasta_track_name_header_with_name_based_config(self, mock_ledidi_with_callback, tmp_path):
        """FASTA uses track-aware headers when track_targets config is used."""
        m1 = MockEnformerWithTracks(target_names=["alpha", "beta", "gamma"])
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [0.5], "total_loss": [1.5]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_configs = [
            {
                "track_targets": {"beta": 5.0},
                "sparsity_mode": "ignore",
                "fuzzy_match": False,
                "species": "human",
                "reduce": "mean",
            },
        ]
        gen = SequenceGenerator(
            models=[m1],
            sequence_provider=provider,
            target_configs=target_configs,
            output_path=str(tmp_path),
        )
        results = gen.generate()
        gen._save_sequences(results)

        fasta = (tmp_path / "sequences.fasta").read_text()
        # Should contain track-aware header with resolved name
        assert "beta" in fasta
        assert "optimized_predictions" in fasta

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_single_model_fasta_names_selected_tracks(self, mock_ledidi_with_callback, tmp_path):
        """Index-selected FASTA predictions use their biological track names."""
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(1, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        mock_ledidi_with_callback.return_value = X_optimized

        tc = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=tc,
            output_path=str(tmp_path),
        )
        results = gen.generate()
        gen._save_sequences(results)

        fasta = (tmp_path / "sequences.fasta").read_text()
        assert ">original sequence" in fasta
        assert ">designed" in fasta
        assert ">optimized_predictions: track_0: 1.00" in fasta
        parsed = parse_design_fasta(str(tmp_path / "sequences.fasta"))
        assert parsed["opt_track_0"].tolist() == [1.0]


class TestEmptyModelsValidation:
    """Test that empty models list is caught early."""

    def test_empty_models_raises_on_eval(self):
        """Empty models list causes failure during __init__ (no models to eval)."""
        provider = RandomSequenceProvider(length=256)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        # Empty list means for-loop in __init__ is a no-op, but generate() should fail
        gen = SequenceGenerator(models=[], sequence_provider=provider, target_configs=tc)
        assert len(gen.models) == 0

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_empty_models_generate_raises(self, mock_ledidi_with_callback):
        """generate() with empty models raises due to config/model mismatch."""
        provider = RandomSequenceProvider(length=256, random_state=42)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(models=[], sequence_provider=provider, target_configs=tc)
        # target_configs is broadcast to [] (empty), but then len check should catch it
        # or zip(strict=True) raises for mismatched lengths
        with pytest.raises((ValueError, StopIteration)):
            gen.generate()


class TestResolveInputMask:
    """Tests for SequenceGenerator._resolve_input_mask."""

    def _make_generator(self) -> SequenceGenerator:
        """Create a minimal SequenceGenerator instance for testing _resolve_input_mask."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=256)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        return SequenceGenerator(models=[model], sequence_provider=provider, target_configs=tc)

    def test_none_returns_empty(self):
        gen = self._make_generator()
        assert gen._resolve_input_mask(None) == []

    def test_plain_list(self):
        gen = self._make_generator()
        result = gen._resolve_input_mask([5, 2, 8, 2])
        assert result == [2, 5, 8]

    def test_plain_tuple(self):
        gen = self._make_generator()
        result = gen._resolve_input_mask((3, 1, 1))
        assert result == [1, 3]

    def test_ranges_single(self):
        gen = self._make_generator()
        result = gen._resolve_input_mask({"ranges": [[0, 4]]})
        assert result == [0, 1, 2, 3, 4]

    def test_ranges_multiple_merged(self):
        gen = self._make_generator()
        result = gen._resolve_input_mask({"ranges": [[0, 2], [5, 7]]})
        assert result == [0, 1, 2, 5, 6, 7]

    def test_ranges_overlapping(self):
        gen = self._make_generator()
        result = gen._resolve_input_mask({"ranges": [[0, 5], [3, 8]]})
        assert result == [0, 1, 2, 3, 4, 5, 6, 7, 8]

    def test_ranges_single_position(self):
        gen = self._make_generator()
        result = gen._resolve_input_mask({"ranges": [[10, 10]]})
        assert result == [10]

    def test_invalid_type_raises(self):
        gen = self._make_generator()
        with pytest.raises(ValueError, match="must be null, a list"):
            gen._resolve_input_mask("bad")

    def test_dict_missing_ranges_key_raises(self):
        gen = self._make_generator()
        with pytest.raises(ValueError, match="must contain a 'ranges' key"):
            gen._resolve_input_mask({"bad_key": [[0, 5]]})

    def test_range_start_gt_end_raises(self):
        gen = self._make_generator()
        with pytest.raises(ValueError, match="must be <= end"):
            gen._resolve_input_mask({"ranges": [[10, 5]]})

    def test_range_wrong_length_raises(self):
        gen = self._make_generator()
        with pytest.raises(ValueError, match="must be \\[start, end\\]"):
            gen._resolve_input_mask({"ranges": [[1, 2, 3]]})

    def test_init_resolves_mask(self):
        """input_mask in method_params is resolved during __init__."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=256)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=tc,
            method_params={"input_mask": {"ranges": [[0, 9], [90, 99]]}},
        )
        expected = list(range(0, 10)) + list(range(90, 100))
        assert gen.method_params["input_mask"] == expected

    def test_omegaconf_listconfig(self):
        """ListConfig (Hydra-instantiated list) is accepted like a plain list."""
        from omegaconf import ListConfig

        gen = self._make_generator()
        result = gen._resolve_input_mask(ListConfig([5, 2, 8, 2]))
        assert result == [2, 5, 8]

    def test_omegaconf_dictconfig_ranges(self):
        """DictConfig (Hydra-instantiated dict) with ranges is accepted."""
        from omegaconf import DictConfig

        gen = self._make_generator()
        result = gen._resolve_input_mask(DictConfig({"ranges": [[0, 4]]}))
        assert result == [0, 1, 2, 3, 4]

    def test_generate_raises_on_out_of_range_mask(self):
        """input_mask indices beyond sequence length are caught at generate() time."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=256)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=tc,
            method_params={"input_mask": [0, 5, 999]},
        )
        with pytest.raises(ValueError, match="out-of-range indices"):
            gen.generate()

    def test_generate_raises_on_negative_mask_index(self):
        """Negative input_mask indices are rejected at generate() time."""
        model = MockEnformer()
        provider = RandomSequenceProvider(length=256)
        tc = {"tracks": [0], "signals": [1.0], "species": "human", "reduce": "mean"}
        gen = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=tc,
            method_params={"input_mask": [-1, 0, 10]},
        )
        with pytest.raises(ValueError, match="out-of-range indices"):
            gen.generate()


class TestBatchedInference:
    """Test that X_bar inference is chunked into ceil(N / batch_size) oracle calls."""

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_oracle_called_ceil_n_over_batch_size(self, mock_ledidi_with_callback):
        """oracle is called ceil(N / batch_size) times for X_bar when N > batch_size."""
        n_seqs = 5
        batch_size = 2
        model = MockEnformer(track_value=1.0)
        provider = RandomSequenceProvider(length=256, random_state=42)

        X_optimized = torch.randn(n_seqs, 4, 256)
        X_optimized = torch.softmax(X_optimized, dim=1)
        history = {"input_loss": [1.0], "output_loss": [0.5], "total_loss": [1.5]}
        mock_ledidi_with_callback.return_value = [X_optimized, history]

        target_config = {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"}
        generator = SequenceGenerator(
            models=[model],
            sequence_provider=provider,
            target_configs=target_config,
            method_params={"batch_size": batch_size},
        )

        original_forward = MultiModelDesignOracle.forward
        chunk_sizes = []

        def spy_forward(self_inner, x):
            chunk_sizes.append(x.shape[0])
            return original_forward(self_inner, x)

        with patch.object(MultiModelDesignOracle, "forward", spy_forward):
            generator.generate()

        # First call is oracle(X) for y_orig (1 sequence).
        # Remaining calls are the ceil(n_seqs / batch_size) chunks for X_bar.
        expected_chunks = (n_seqs + batch_size - 1) // batch_size
        assert len(chunk_sizes) == 1 + expected_chunks
        assert chunk_sizes[0] == 1  # y_orig: single input sequence
        for size in chunk_sizes[1:]:
            assert size <= batch_size


class TestDesignOracleFill:
    """DesignOracle forwards a fill config; _coerce_fill_config normalises inputs."""

    class _RecordingModel:
        def __init__(self):
            self.received_fill = "unset"

        def predict_on_design(self, x, reduce="mean", target_tracks=None, species=None, fill=None):
            self.received_fill = fill
            return torch.zeros(x.shape[0], 1)

        def eval(self):
            return self

        def parameters(self):
            return []

    class _ContextRecordingModel(BaseModel):
        def __init__(self):
            super().__init__()
            self.inputs = []
            self._dummy = nn.Parameter(torch.zeros(()))

        def forward(self, x):
            raise NotImplementedError

        def forward_onehot(self, x, species=None):
            self.inputs.append(x.detach().clone())
            return x.sum(dim=(1, 2)).view(-1, 1, 1)

        @property
        def target_names(self):
            return ["track"]

        @property
        def input_length(self):
            return 16

        @property
        def bin_size(self):
            return 16

        @property
        def output_bins(self):
            return 1

    def test_forward_passes_fill(self):
        from regrex.generating.generator import DesignOracle
        from regrex.utils.fill_strategies import FillConfig

        model = self._RecordingModel()
        cfg = FillConfig(strategy="dinucleotide_shuffle", seed=1)
        oracle = DesignOracle(model=model, target_tracks=[0], fill=cfg)
        oracle(torch.zeros(1, 4, 128))
        assert model.received_fill is cfg

    def test_coerce_fill_config_from_dict(self):
        from regrex.generating.generator import _coerce_fill_config
        from regrex.utils.fill_strategies import FillConfig

        assert _coerce_fill_config(None) is None
        built = _coerce_fill_config({"strategy": "N", "placement": "left"})
        assert isinstance(built, FillConfig)
        assert built.strategy == "N" and built.placement == "left"
        existing = FillConfig(strategy="random")
        assert _coerce_fill_config(existing) is existing

    def test_fixed_fill_is_reused_across_insert_edits_and_batch_sizes(self):
        from regrex.utils.fill_strategies import FillConfig

        model = self._ContextRecordingModel()
        oracle = DesignOracle(model=model, fill=FillConfig(strategy="random", seed=None))
        first = (
            torch.nn.functional.one_hot(torch.zeros((1, 8), dtype=torch.long), num_classes=4).float().permute(0, 2, 1)
        )
        second = (
            torch.nn.functional.one_hot(torch.ones((3, 8), dtype=torch.long), num_classes=4).float().permute(0, 2, 1)
        )

        oracle(first)
        oracle(second)

        first_context, second_context = model.inputs
        torch.testing.assert_close(second_context[:, :4], first_context[:, :4].expand(3, -1, -1))
        torch.testing.assert_close(second_context[:, 12:], first_context[:, 12:].expand(3, -1, -1))
        assert not torch.equal(second_context[0, 4:12], first_context[0, 4:12])

    @pytest.mark.parametrize("generator_name", ["ledidi_example", "ledidi_multi_model_example"])
    def test_generate_config_composes_fill_preset_into_target_configs(self, generator_name):
        from pathlib import Path

        from hydra import compose, initialize_config_dir
        from omegaconf import DictConfig, ListConfig

        config_dir = str(Path(__file__).parents[2] / "conf")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="config_generate",
                overrides=[f"generator={generator_name}", "fill=dinucleotide_shuffle"],
            )

        target_configs = cfg.generator.target_configs
        configs = target_configs if isinstance(target_configs, ListConfig) else [target_configs]
        assert all(isinstance(config, DictConfig) for config in configs)
        assert all(config.fill.strategy == "dinucleotide_shuffle" for config in configs)


class _StatefulComponent(ObjectiveComponent):
    def __init__(self) -> None:
        super().__init__(name="stateful")
        self.register_buffer("scale", torch.tensor(1.0))
        self.bias = torch.nn.Parameter(torch.tensor(0.0), requires_grad=False)

    def per_sequence_loss(self, predictions: torch.Tensor) -> torch.Tensor:
        self._validate_predictions(predictions)
        selected = predictions.index_select(1, self.on_target_indices)
        return -(selected * self.scale + self.bias).mean(dim=-1)


class _TrackingObjective(WeightedCompositeObjective):
    def __init__(self, component: ObjectiveComponent) -> None:
        super().__init__([component])
        self.moved_to: torch.device | None = None

    def to(self, device: torch.device) -> "_TrackingObjective":
        result = super().to(device)
        self.moved_to = device
        return result


def _first_three_a_prediction(x: torch.Tensor, **_kwargs) -> torch.Tensor:
    return x[:, 0, :3] + 1


class TestGenerationObjectiveIntegration:
    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_objective_drives_optimization_ranking_and_diagnostics(self, mock_ledidi_with_callback, tmp_path) -> None:
        model = MockEnformer(output_shape=(1, 3))

        model.predict_on_design = _first_three_a_prediction
        optimized = torch.zeros(3, 4, 16)
        optimized[:, 1, :] = 1
        optimized[:, 0, 0] = torch.tensor([0.1, 0.9, 0.5])
        optimized[:, 1, 0] = 1 - optimized[:, 0, 0]
        mock_ledidi_with_callback.return_value = optimized
        objective = WeightedCompositeObjective([MeanOnStrength()])
        generator = SequenceGenerator(
            models=[model],
            sequence_provider=RandomSequenceProvider(length=16, random_state=42),
            target_configs={
                "target_names": ["track_0"],
                "sparsity_mode": "zero",
                "fuzzy_match": False,
            },
            generation_objective=objective,
            output_path=str(tmp_path),
        )

        results = generator.generate()

        torch.testing.assert_close(
            results["designed_predictions"][:, 0],
            torch.tensor([1.9, 1.5, 1.1], device=results["designed_predictions"].device),
        )
        assert results["targets_derived_from_model"] is True
        assert results["target_predictions"] is None
        assert results["target_metadata"][0]["track_spec"] == {}
        assert results["target_metadata"][0]["signal_values"] == []
        assert results["target_metadata"][0]["track_names_resolved"] == ["track_0"]
        assert results["objective_losses"] is not None
        assert set(results["objective_component_losses"]) == {"mean_on_strength"}
        assert generator._objective_on_target_indices(results["target_metadata"]) == [0]
        adapted_loss = mock_ledidi_with_callback.call_args.kwargs["output_loss"]
        torch.testing.assert_close(
            adapted_loss(results["designed_predictions"], mock_ledidi_with_callback.call_args.args[2]),
            objective(results["designed_predictions"]),
        )
        internal_targets = mock_ledidi_with_callback.call_args.args[2]
        per_sequence_losses = adapted_loss.per_sequence_loss(
            results["designed_predictions"],
            internal_targets,
        )
        component_losses = adapted_loss.component_per_sequence_losses(
            results["designed_predictions"],
            internal_targets,
        )
        torch.testing.assert_close(per_sequence_losses, results["objective_losses"])
        assert set(component_losses) == {"mean_on_strength"}
        torch.testing.assert_close(component_losses["mean_on_strength"], results["objective_losses"])

        designed_text = (tmp_path / "designed_sequence_rank1.txt").read_text()
        fasta = (tmp_path / "sequences.fasta").read_text()
        assert "# Target:" not in designed_text
        assert "selected tracks: track_0" in fasta
        assert "track_0: 0.0" not in fasta
        assert "optimized_predictions: track_0: 1.90" in fasta

        reporting_results = dict(results, save_paths=None)
        with (
            patch.object(generator, "_log_sequence_analysis"),
            patch("regrex.generating.generator.wandb.run") as mock_run,
            patch("regrex.generating.generator.wandb.log"),
            patch("regrex.generating.generator.wandb.Table") as mock_table,
        ):
            mock_run.__bool__ = lambda _self: True
            mock_run.summary = {}
            generator.log_results(reporting_results)

        per_track_call = next(call for call in mock_table.call_args_list if call.kwargs["columns"][0] == "Track")
        assert "Target" not in per_track_call.kwargs["columns"]
        assert per_track_call.kwargs["data"][0][0] == "track_0"
        assert per_track_call.kwargs["data"][0][2] == "1.9000"
        summary_call = next(call for call in mock_table.call_args_list if call.kwargs["columns"] == ["Metric", "Value"])
        assert all(row[0] != "target_prediction (mean)" for row in summary_call.kwargs["data"])

        with (
            patch("regrex.generating.generator.wandb.run") as mock_run,
            patch("regrex.generating.generator.wandb.log"),
            patch("regrex.generating.generator.wandb.Image"),
            patch("regrex.plotting.plot_heatmap", return_value=Mock()) as mock_heatmap,
            patch("matplotlib.pyplot.close"),
        ):
            mock_run.__bool__ = lambda _self: True
            generator._log_sequence_analysis(results)

        assert all("Target" not in call.kwargs["row_labels"] for call in mock_heatmap.call_args_list)
        assert mock_heatmap.call_args_list[0].kwargs["col_labels"] == model.target_names
        assert mock_heatmap.call_args_list[1].kwargs["col_labels"] == model.target_names

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_objective_registered_state_moves_to_generation_device(self, mock_ledidi_with_callback, tmp_path) -> None:
        component = _StatefulComponent()
        objective = _TrackingObjective(component)
        mock_ledidi_with_callback.side_effect = lambda _oracle, x, _targets, **_kwargs: x.detach()
        generator = SequenceGenerator(
            models=[MockEnformer(output_shape=(1, 1))],
            sequence_provider=RandomSequenceProvider(length=16, random_state=42),
            target_configs={
                "target_names": ["track_0"],
                "sparsity_mode": "ignore",
                "fuzzy_match": False,
            },
            generation_objective=objective,
            output_path=str(tmp_path),
        )

        results = generator.generate()

        generation_device = results["original_predictions"].device
        assert objective.moved_to is not None
        assert objective.moved_to.type == generation_device.type
        assert component.scale.device == generation_device
        assert component.bias.device == generation_device

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_canonical_ledidi_losses_and_weight_are_untouched(self, mock_ledidi_with_callback, tmp_path) -> None:
        output_loss = torch.nn.MSELoss()
        input_loss = torch.nn.L1Loss(reduction="sum")
        mock_ledidi_with_callback.side_effect = lambda _oracle, x, _targets, **_kwargs: x.detach()
        generator = SequenceGenerator(
            models=[MockEnformer(output_shape=(1, 1))],
            sequence_provider=RandomSequenceProvider(length=16, random_state=42),
            target_configs={"tracks": [0], "signals": [2.0]},
            method_params={"output_loss": output_loss, "input_loss": input_loss, "l": 0.37},
            output_path=str(tmp_path),
        )

        results = generator.generate()

        kwargs = mock_ledidi_with_callback.call_args.kwargs
        assert kwargs["output_loss"] is output_loss
        assert kwargs["input_loss"] is input_loss
        assert kwargs["l"] == 0.37
        assert "objective_losses" not in results
        assert "objective_component_losses" not in results

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_objective_rejects_mixed_threshold_free_and_valued_models(
        self, mock_ledidi_with_callback, tmp_path
    ) -> None:
        generator = SequenceGenerator(
            models=[MockEnformer(output_shape=(1, 1)), MockEnformer(output_shape=(1, 1))],
            sequence_provider=RandomSequenceProvider(length=16, random_state=42),
            target_configs=[
                {"target_names": ["track_0"], "sparsity_mode": "ignore", "fuzzy_match": False},
                {"track_targets": {"track_0": 2.0}, "sparsity_mode": "ignore", "fuzzy_match": False},
            ],
            generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
            output_path=str(tmp_path),
        )

        with pytest.raises(ValueError, match="mixing threshold-free target_names with valued target configurations"):
            generator.generate()

        mock_ledidi_with_callback.assert_not_called()

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_objective_rejects_mixed_sparsity_modes(self, mock_ledidi_with_callback, tmp_path) -> None:
        generator = SequenceGenerator(
            models=[MockEnformer(output_shape=(1, 2)), MockEnformer(output_shape=(1, 2))],
            sequence_provider=RandomSequenceProvider(length=16, random_state=42),
            target_configs=[
                {"track_targets": {"track_0": 2.0}, "sparsity_mode": "ignore", "fuzzy_match": False},
                {"track_targets": {"track_0": 2.0}, "sparsity_mode": "zero", "fuzzy_match": False},
            ],
            generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
            output_path=str(tmp_path),
        )

        with pytest.raises(ValueError, match="mixing sparsity_mode='ignore' and 'zero'"):
            generator.generate()

        mock_ledidi_with_callback.assert_not_called()

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_threshold_free_multimodel_duplicate_tracks_round_trip(self, mock_ledidi_with_callback, tmp_path) -> None:
        mock_ledidi_with_callback.side_effect = lambda _oracle, x, _targets, **_kwargs: x.detach()
        generator = SequenceGenerator(
            models=[
                MockEnformer(output_shape=(1, 1), track_value=1.0),
                MockEnformer(output_shape=(1, 1), track_value=2.0),
            ],
            sequence_provider=RandomSequenceProvider(length=16, random_state=42),
            target_configs=[
                {"target_names": ["track_0"], "sparsity_mode": "ignore", "fuzzy_match": False},
                {"target_names": ["track_0"], "sparsity_mode": "ignore", "fuzzy_match": False},
            ],
            generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
            output_path=str(tmp_path),
        )

        generator.generate()
        row = parse_design_fasta(str(tmp_path / "sequences.fasta")).iloc[0]

        assert row["target_names"] == ["model_1/track_0", "model_2/track_0"]
        assert row["selected_tracks"] == ["model_1/track_0", "model_2/track_0"]
        assert row["opt_model_1/track_0"] == pytest.approx(1.0)
        assert row["opt_model_2/track_0"] == pytest.approx(2.0)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_threshold_free_multimodel_duplicate_tracks_zero_mode_round_trip(
        self, mock_ledidi_with_callback, tmp_path
    ) -> None:
        mock_ledidi_with_callback.side_effect = lambda _oracle, x, _targets, **_kwargs: x.detach()
        generator = SequenceGenerator(
            models=[
                MockEnformer(output_shape=(1, 3), track_value=1.0),
                MockEnformer(output_shape=(1, 3), track_value=2.0),
            ],
            sequence_provider=RandomSequenceProvider(length=16, random_state=42),
            target_configs=[
                {"target_names": ["track_1"], "sparsity_mode": "zero", "fuzzy_match": False},
                {"target_names": ["track_1"], "sparsity_mode": "zero", "fuzzy_match": False},
            ],
            generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
            output_path=str(tmp_path),
        )

        generator.generate()
        row = parse_design_fasta(str(tmp_path / "sequences.fasta")).iloc[0]

        assert row["selected_tracks"] == ["model_1/track_1", "model_2/track_1"]
        assert row["opt_model_1/track_1"] == pytest.approx(1.0)
        assert row["opt_model_2/track_1"] == pytest.approx(2.0)

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_off_target_component_rejects_ignore_mode_without_off_outputs(
        self, mock_ledidi_with_callback, tmp_path
    ) -> None:
        generator = SequenceGenerator(
            models=[MockEnformer(output_shape=(1, 3))],
            sequence_provider=RandomSequenceProvider(length=16, random_state=42),
            target_configs={
                "target_names": ["track_0"],
                "sparsity_mode": "ignore",
                "fuzzy_match": False,
            },
            generation_objective=WeightedCompositeObjective([QuietOff()]),
            output_path=str(tmp_path),
        )

        with pytest.raises(ValueError, match="at least one off-target"):
            generator.generate()

        mock_ledidi_with_callback.assert_not_called()

    def test_hydra_composes_objective_preset(self) -> None:
        from pathlib import Path

        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate

        config_dir = str(Path(__file__).parents[2] / "conf")
        with initialize_config_dir(config_dir=config_dir, version_base=None):
            cfg = compose(
                config_name="config_generate",
                overrides=["generation_objective@generator.generation_objective=composite_specificity"],
            )

        objective = instantiate(cfg.generator.generation_objective)
        assert isinstance(objective, WeightedCompositeObjective)
        assert [component.name for component in objective.components] == [
            "all_on",
            "mean_on_strength",
            "quiet_off",
        ]

    @patch("regrex.generating.generator.ledidi_with_callback")
    def test_iteration_callback_uses_project_wandb_keys(self, mock_ledidi_with_callback, tmp_path) -> None:
        def run_optimizer(_oracle, x, _targets, callback, **_kwargs):
            callback(1, 0.2, -0.4, -0.2, 3.0, 0)
            return x.detach()

        mock_ledidi_with_callback.side_effect = run_optimizer
        generator = SequenceGenerator(
            models=[MockEnformer(output_shape=(1, 1))],
            sequence_provider=RandomSequenceProvider(length=16, random_state=42),
            target_configs={"tracks": [0], "signals": [2.0]},
            output_path=str(tmp_path),
        )

        with (
            patch("regrex.generating.generator.wandb.run") as mock_run,
            patch("regrex.generating.generator.wandb.log") as mock_log,
        ):
            mock_run.configure_mock(id="test", project="test", entity="test", url=None)
            mock_run.__bool__ = lambda _self: True
            generator.generate()

        realtime = [call for call in mock_log.call_args_list if "generation_realtime__iteration" in call.args[0]]
        assert len(realtime) == 1
        assert "step" not in realtime[0].kwargs
        mock_run.define_metric.assert_called_once_with(
            "generation_realtime__*", step_metric="generation_realtime__iteration"
        )
        logged = realtime[0].args[0]
        assert set(logged) == {
            "generation_realtime__iteration",
            "generation_realtime__input_loss",
            "generation_realtime__output_loss",
            "generation_realtime__total_loss",
            "generation_realtime__mean_edits",
            "generation_realtime__patience_used",
        }


class TestDisplayTrackNames:
    """Prediction columns are named from each model's own selected tracks, never by local index."""

    @staticmethod
    def _generator(*models):
        return SequenceGenerator(
            models=list(models),
            sequence_provider=RandomSequenceProvider(length=16, random_state=0),
            target_configs={"tracks": [0], "signals": [1.0]},
        )

    def test_index_selection_resolves_against_the_model_track_names(self):
        model = MockEnformerWithTracks(target_names=["track_A", "track_B", "track_C", "track_D", "track_E"])
        generator = self._generator(model)
        metadata = [{"track_indices": [0, 1], "selected_tracks": [4, 1], "track_names_resolved": None}]
        assert generator._display_track_names(metadata, "ignore", 2) == ["track_E", "track_B"]

    def test_two_models_keep_their_boundaries_and_resolved_names(self):
        first = MockEnformerWithTracks(target_names=["alpha", "beta"])
        second = MockEnformerWithTracks(target_names=["gamma", "delta", "epsilon"])
        generator = self._generator(first, second)
        metadata = [
            {"selected_tracks": [1], "track_names_resolved": None},
            {"selected_tracks": [0, 2], "track_names_resolved": ["gamma", "epsilon"]},
        ]
        assert generator._display_track_names(metadata, "ignore", 3) == ["beta", "gamma", "epsilon"]
        assert generator._display_track_names(metadata, "zero", 5) == ["alpha", "beta", "gamma", "delta", "epsilon"]

    def test_unaccounted_columns_are_numbered_not_guessed(self):
        model = MockEnformerWithTracks(target_names=["track_A", "track_B", "track_C"])
        generator = self._generator(model)
        metadata = [{"selected_tracks": [2], "track_names_resolved": None}]
        assert generator._display_track_names(metadata, "ignore", 2) == ["track 0", "track 1"]
