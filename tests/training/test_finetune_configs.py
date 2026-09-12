"""Composition-only checks for bundled single-stage fine-tuning presets."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.errors import ConfigCompositionException

from regrex.training.finetune_policy import build_policy

CONFIG_DIR = Path(__file__).resolve().parents[2] / "conf"


def test_documented_borzoi_partial_override():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(
            config_name="config_finetune_borzoi",
            overrides=[
                "finetune_policy@finetuning.policy=custom",
                "finetuning.policy.trainable_groups=[head,transformer]",
            ],
        )

    policy = build_policy(config.finetuning)
    assert policy.mode == "custom"
    assert policy.trainable_groups == ("head", "transformer")


@pytest.mark.parametrize("config_name", sorted(path.stem for path in CONFIG_DIR.glob("config_finetune*.yaml")))
def test_legacy_preset_override_requires_explicit_migration(config_name):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        with pytest.raises(ConfigCompositionException, match="finetuning.freezing.unfreeze_groups"):
            compose(config_name=config_name, overrides=["finetuning.freezing.unfreeze_groups=[head]"])

        conflicting = compose(config_name=config_name, overrides=["+finetuning.freezing.unfreeze_groups=[head]"])
        with pytest.raises(ValueError, match="both set"):
            build_policy(conflicting.finetuning)

        migrated = compose(
            config_name=config_name,
            overrides=[
                "~finetune_policy@finetuning.policy",
                "+finetuning.freezing.unfreeze_groups=[head,transformer]",
            ],
        )

    assert "policy" not in migrated.finetuning
    policy = build_policy(migrated.finetuning)
    assert policy.mode == "custom"
    assert policy.trainable_groups == ("head", "transformer")


@pytest.mark.parametrize(
    "config_name,frozen_groups",
    [("config_finetune", ["conv_tower", "transformer"]), ("config_finetune_dilated_cnn", ["backbone"])],
)
def test_documented_frozen_only_override(config_name, frozen_groups):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(
            config_name=config_name,
            overrides=[
                "finetune_policy@finetuning.policy=custom",
                "~finetuning.policy.trainable_groups",
                f"+finetuning.policy.frozen_groups=[{','.join(frozen_groups)}]",
            ],
        )

    assert "trainable_groups" not in config.finetuning.policy
    assert list(config.finetuning.policy.frozen_groups) == frozen_groups
    policy = build_policy(config.finetuning)
    assert policy.mode == "custom"
    assert policy.frozen_groups == tuple(frozen_groups)
    assert policy.trainable_groups == ()


@pytest.mark.parametrize("config_name", sorted(path.stem for path in CONFIG_DIR.glob("config_finetune*.yaml")))
@pytest.mark.parametrize("policy_name", ["head_only", "full", "custom"])
def test_presets_compose_with_single_stage_policies(config_name, policy_name):
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(config_name=config_name, overrides=[f"finetune_policy@finetuning.policy={policy_name}"])

    assert "two_stage" not in config
    assert build_policy(config.finetuning).mode == policy_name


def test_mpra_retains_initial_policy_and_training_settings():
    with initialize_config_dir(version_base=None, config_dir=str(CONFIG_DIR)):
        config = compose(config_name="config_finetune_alphagenome_mpra")

    assert config.finetuning.policy.mode == "head_only"
    assert config.trainer.max_epochs == 100
    assert config.learning_rate == 3e-4
    assert config.trainer.accumulate_grad_batches == 4
