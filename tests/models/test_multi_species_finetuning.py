"""Tests for multi-species finetuning in BaseLightningModule."""

from unittest.mock import patch

import pytest
import torch

from enhancerdesigner.models.enformer import EnformerWrapper
from enhancerdesigner.models.lightning_module import BaseLightningModule


def _make_small_enformer(output_heads: dict[str, int]) -> EnformerWrapper:
    """Create a small EnformerWrapper for testing (depth=1, standard dim)."""
    return EnformerWrapper(
        output_heads=output_heads,
        depth=1,
        heads=8,
        dim=1536,
        input_length=384,
        bin_size=128,
        output_bins=3,
        target_length=3,
    )


@pytest.fixture()
def pretrained_model() -> EnformerWrapper:
    """Pretrained model with human/mouse heads (original pretrained structure)."""
    model = _make_small_enformer({"human": 5313, "mouse": 1643})
    model.target_names = {
        "human": [f"human_track_{i}" for i in range(5313)],
        "mouse": [f"mouse_track_{i}" for i in range(1643)],
    }
    return model


@pytest.fixture()
def multi_species_target_names() -> dict[str, list[str]]:
    """Target names for a 3-species finetuning scenario."""
    return {
        "Homo_sapiens": [f"hs_track_{i}" for i in range(60)],
        "Macaca_mulatta": [f"mm_track_{i}" for i in range(58)],
        "Callithrix_jacchus": [f"cj_track_{i}" for i in range(55)],
    }


@pytest.fixture()
def finetuning_config() -> dict:
    """Finetuning config for multi-species."""
    return {
        "pretrained_model": {
            "_target_": "enhancerdesigner.models.checkpoint_utils.load_model_from_pretrained",
            "model_name": "EleutherAI/enformer-official-rough",
            "source": "huggingface",
        },
        "adapter": {"model_type": "enformer"},
        "freezing": {"unfreeze_groups": ["head"]},
    }


# Architecture params matching _make_small_enformer
SMALL_MODEL_CONFIG: dict = {"depth": 1, "heads": 8, "dim": 1536, "target_length": 3}


class TestMultiSpeciesFinetuningModel:
    """Test _build_multi_species_finetuning_model logic."""

    def test_returns_dict_output_with_correct_shapes(
        self, pretrained_model: EnformerWrapper, multi_species_target_names: dict[str, list[str]]
    ) -> None:
        """Model forward returns dict with correct species keys and tensor shapes."""
        module = object.__new__(BaseLightningModule)

        finetuning_config: dict = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": {"model_type": "enformer"},
            "freezing": {"unfreeze_groups": ["head"]},
        }

        new_model = module._build_multi_species_finetuning_model(
            pretrained_model, multi_species_target_names, finetuning_config, SMALL_MODEL_CONFIG
        )

        # Forward pass with integer-encoded input
        seq = torch.randint(0, 4, (2, 384))
        output = new_model(seq)

        assert isinstance(output, dict)
        assert set(output.keys()) == {"Homo_sapiens", "Macaca_mulatta", "Callithrix_jacchus"}
        assert output["Homo_sapiens"].shape == (2, 3, 60)
        assert output["Macaca_mulatta"].shape == (2, 3, 58)
        assert output["Callithrix_jacchus"].shape == (2, 3, 55)

    def test_backbone_weights_match_pretrained(
        self, pretrained_model: EnformerWrapper, multi_species_target_names: dict[str, list[str]]
    ) -> None:
        """Backbone weights are copied from the pretrained model."""
        module = object.__new__(BaseLightningModule)

        finetuning_config: dict = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": {"model_type": "enformer"},
        }

        new_model = module._build_multi_species_finetuning_model(
            pretrained_model, multi_species_target_names, finetuning_config, SMALL_MODEL_CONFIG
        )

        pretrained_state = pretrained_model.state_dict()
        new_state = new_model.state_dict()

        for key in pretrained_state:
            if key.startswith("model._heads."):
                continue
            if key in new_state:
                torch.testing.assert_close(
                    new_state[key],
                    pretrained_state[key],
                    msg=f"Backbone weight mismatch for key: {key}",
                )

    def test_head_weights_freshly_initialized(
        self, pretrained_model: EnformerWrapper, multi_species_target_names: dict[str, list[str]]
    ) -> None:
        """Head weights are NOT copied from pretrained (new random init)."""
        module = object.__new__(BaseLightningModule)

        finetuning_config: dict = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": {"model_type": "enformer"},
        }

        # Run twice — heads should be different due to random init
        torch.manual_seed(42)
        model_a = module._build_multi_species_finetuning_model(
            pretrained_model, multi_species_target_names, finetuning_config, SMALL_MODEL_CONFIG
        )
        torch.manual_seed(123)
        model_b = module._build_multi_species_finetuning_model(
            pretrained_model, multi_species_target_names, finetuning_config, SMALL_MODEL_CONFIG
        )

        # At least some head weights should differ between two runs with different seeds
        has_difference = False
        for key in model_a.state_dict():
            if key.startswith("model._heads."):
                if not torch.equal(model_a.state_dict()[key], model_b.state_dict()[key]):
                    has_difference = True
                    break

        assert has_difference, "Head weights should be randomly initialized (different across seeds)"

    def test_target_names_set_on_model(
        self, pretrained_model: EnformerWrapper, multi_species_target_names: dict[str, list[str]]
    ) -> None:
        """target_names property is set correctly on the resulting model."""
        module = object.__new__(BaseLightningModule)

        finetuning_config: dict = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": {"model_type": "enformer"},
        }

        new_model = module._build_multi_species_finetuning_model(
            pretrained_model, multi_species_target_names, finetuning_config, SMALL_MODEL_CONFIG
        )

        assert new_model.target_names == multi_species_target_names

    def test_rejects_non_enformer_pretrained_model(self, multi_species_target_names: dict[str, list[str]]) -> None:
        """Raises TypeError when pretrained model is not an EnformerWrapper."""
        module = object.__new__(BaseLightningModule)
        fake_model = torch.nn.Linear(10, 10)

        finetuning_config: dict = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": {"model_type": "enformer"},
        }

        with pytest.raises(TypeError, match="EnformerWrapper"):
            module._build_multi_species_finetuning_model(
                fake_model, multi_species_target_names, finetuning_config, SMALL_MODEL_CONFIG
            )

    def test_model_has_freezing_structure(
        self, pretrained_model: EnformerWrapper, multi_species_target_names: dict[str, list[str]]
    ) -> None:
        """Resulting model exposes freezing_structure for selective freezing."""
        module = object.__new__(BaseLightningModule)

        finetuning_config: dict = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": {"model_type": "enformer"},
        }

        new_model = module._build_multi_species_finetuning_model(
            pretrained_model, multi_species_target_names, finetuning_config, SMALL_MODEL_CONFIG
        )

        fs = new_model.freezing_structure
        assert "backbone" in fs
        assert "head" in fs

    def test_forward_onehot_preserves_gradients(
        self, pretrained_model: EnformerWrapper, multi_species_target_names: dict[str, list[str]]
    ) -> None:
        """forward_onehot path preserves gradients for design."""
        module = object.__new__(BaseLightningModule)

        finetuning_config: dict = {
            "pretrained_model": {"_target_": "dummy"},
            "adapter": {"model_type": "enformer"},
        }

        new_model = module._build_multi_species_finetuning_model(
            pretrained_model, multi_species_target_names, finetuning_config, SMALL_MODEL_CONFIG
        )

        x = torch.randn(1, 384, 4, requires_grad=True)
        out = new_model.forward_onehot(x, species="Homo_sapiens")

        assert out.requires_grad
        loss = out.sum()
        loss.backward()
        assert x.grad is not None


class TestMultiSpeciesStepIntegration:
    """Integration test: verify _multi_species_step runs with the finetuned model."""

    def test_multi_species_step_runs(
        self, pretrained_model: EnformerWrapper, multi_species_target_names: dict[str, list[str]]
    ) -> None:
        """Full _multi_species_step executes without error."""
        species_list = list(multi_species_target_names.keys())

        # Pre-instantiate the loss function so the mock doesn't need to recurse
        loss_fn = torch.nn.PoissonNLLLoss(log_input=False)

        def instantiate_side_effect(config, **kwargs):
            if isinstance(config, dict) and "load_model_from_pretrained" in config.get("_target_", ""):
                return pretrained_model
            if isinstance(config, dict) and "PoissonNLLLoss" in config.get("_target_", ""):
                return loss_fn
            if isinstance(config, dict) and "ReduceLROnPlateau" in config.get("_target_", ""):
                # Return a mock scheduler config — not needed for forward test
                return None
            if isinstance(config, dict) and "Adam" in config.get("_target_", ""):
                return None
            return None

        with patch(
            "enhancerdesigner.models.lightning_module.hydra.utils.instantiate",
            side_effect=instantiate_side_effect,
        ):
            module = BaseLightningModule(
                mode="multi-species",
                species=species_list,
                target_names=multi_species_target_names,
                model_config=SMALL_MODEL_CONFIG,
                optimizer_config={"_target_": "torch.optim.Adam", "lr": 1e-4},
                scheduler_config={
                    "_target_": "torch.optim.lr_scheduler.ReduceLROnPlateau",
                    "mode": "min",
                    "patience": 5,
                },
                loss_fn_config={"_target_": "torch.nn.PoissonNLLLoss", "log_input": False},
                learning_rate=1e-4,
                train_metrics_config=[],
                val_metrics_config=[],
                finetuning_config={
                    "pretrained_model": {
                        "_target_": "enhancerdesigner.models.checkpoint_utils.load_model_from_pretrained"
                    },
                    "adapter": {"model_type": "enformer"},
                    "freezing": {"unfreeze_groups": ["head"]},
                },
            )

        # Build a multi-species batch
        batch = {
            sp: {
                "seq": torch.randint(0, 4, (2, 384)),
                "target": torch.rand(2, 3, len(multi_species_target_names[sp])).abs(),
            }
            for sp in species_list
        }

        # Run training step (must not raise)
        loss = module.training_step(batch, batch_idx=0)
        assert loss.dim() == 0  # scalar
        assert torch.isfinite(loss)
