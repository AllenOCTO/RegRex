"""Training-setup presets and their selection by the top-level training configs."""

import re
from pathlib import Path
from shutil import copytree

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig, OmegaConf

CONF = Path(__file__).resolve().parents[1] / "conf"
SETUPS = {
    "borzoi_reference": {
        "optimizer": "adam",
        "scheduler": "warmup",
        "learning_rate": 6e-5,
        "precision": "highest",
        "callbacks": ["learning_rate_monitor", "model_checkpoint", "early_stopping"],
    },
    "crested": {
        "optimizer": "adam",
        "scheduler": "warmup",
        "learning_rate": 1e-4,
        "precision": "highest",
        "callbacks": ["learning_rate_monitor", "model_checkpoint", "early_stopping"],
    },
    "default": {
        "optimizer": "adamw",
        "scheduler": "warmup",
        "learning_rate": 1e-4,
        "precision": "highest",
        "callbacks": ["learning_rate_monitor", "model_checkpoint", "early_stopping"],
    },
    "finetune": {
        "optimizer": "adam",
        "scheduler": "warmup",
        "learning_rate": 1e-4,
        "precision": "medium",
        "callbacks": ["learning_rate_monitor", "model_checkpoint", "early_stopping"],
    },
    "mpra_probe_then_unfreeze": {
        "optimizer": "adam",
        "scheduler": "constant_lr",
        "learning_rate": 3e-4,
        "precision": "medium",
        "callbacks": ["model_checkpoint", "early_stopping"],
    },
}
CALLERS = {
    "config_train": "default",
    "config_finetune": "finetune",
    "config_finetune_alphagenome": "finetune",
    "config_finetune_borzoi": "finetune",
    "config_finetune_specific": "finetune",
    "config_finetune_dilated_cnn": "finetune",
    "config_finetune_classification_dilated_cnn": "finetune",
    "config_finetune_alphagenome_mpra": "mpra_probe_then_unfreeze",
}
TRAINING_NODES = ["trainer", "optimizer", "scheduler", "callbacks", "learning_rate", "matmul_precision"]
TRAINING_CALLBACKS = {"learning_rate_monitor", "model_checkpoint", "early_stopping"}


def _compose(config_name: str | None, overrides: list[str] | None = None) -> DictConfig:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        return compose(config_name=config_name, overrides=overrides or [], return_hydra_config=True)


def _training_nodes(cfg: DictConfig) -> dict:
    nodes = OmegaConf.to_container(OmegaConf.masked_copy(cfg, TRAINING_NODES))
    nodes["callbacks"] = {key: value for key, value in nodes["callbacks"].items() if key in TRAINING_CALLBACKS}
    return nodes


@pytest.mark.parametrize("setup", SETUPS)
def test_setup_discovery_and_contents(setup: str) -> None:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        assert GlobalHydra.instance().config_loader().get_group_options("training") == sorted(SETUPS)
    cfg = _compose(None, [f"+training={setup}"])
    expected = SETUPS[setup]
    choices = cfg.hydra.runtime.choices
    assert choices.optimizer == expected["optimizer"]
    assert choices.scheduler == expected["scheduler"]
    assert choices.trainer == "default"
    assert cfg.learning_rate == expected["learning_rate"]
    assert cfg.matmul_precision == {
        "_target_": "torch.set_float32_matmul_precision",
        "precision": expected["precision"],
    }
    assert list(cfg.callbacks) == expected["callbacks"]
    assert "task" not in cfg and "loss" not in cfg
    if setup in ("default", "crested", "borzoi_reference"):
        assert "finetuning" not in cfg
    else:
        assert cfg.finetuning == {"freezing": {"unfreeze_groups": ["head"]}}
    if setup == "mpra_probe_then_unfreeze":
        assert cfg.optimizer.weight_decay == 1e-6
        assert cfg.trainer.accumulate_grad_batches == 4
        assert cfg.callbacks.model_checkpoint.save_top_k == 1
        assert cfg.callbacks.model_checkpoint.save_last is False
        assert cfg.callbacks.early_stopping.patience == 5
        assert cfg.two_stage == {
            "enabled": True,
            "second_stage_lr": 3e-4,
            "second_stage_epochs": 50,
            "unfreeze_groups": ["encoder"],
        }
    else:
        assert "two_stage" not in cfg
    if setup == "crested":
        assert cfg.regularization.l2.kernels == 1e-5
        assert cfg.optimizer.weight_decay == 0
    elif setup == "borzoi_reference":
        assert cfg.regularization.l2 == {"kernels": 2e-8, "transformer": 1e-8}
    else:
        assert not any(cfg.regularization.l2.values())


def test_borzoi_reference_resolves_optimizer_schedule_clipping_and_l2() -> None:
    cfg = _compose("config_train", ["model=borzoi", "training=borzoi_reference"])
    assert cfg.optimizer._target_ == "torch.optim.Adam"
    assert cfg.optimizer.lr == 6e-5
    assert cfg.optimizer.weight_decay == 0
    assert cfg.scheduler._target_ == "torch.optim.lr_scheduler.LinearLR"
    assert cfg.scheduler.total_iters == 20_000
    assert cfg.trainer.gradient_clip_algorithm == "norm"
    assert cfg.trainer.gradient_clip_val == 0.15
    assert cfg.regularization.l2 == {"kernels": 2e-8, "transformer": 1e-8}
    # Reference model selection: see tests/training/test_borzoi_selection_preset.py for stop parity.
    assert cfg.callbacks.early_stopping._target_ == "regrex.training.callbacks.MinEpochsEarlyStopping"
    assert cfg.callbacks.model_checkpoint._target_ == "regrex.training.callbacks.FiniteScoreModelCheckpoint"
    assert cfg.callbacks.early_stopping.patience == 31
    for name in ("model_checkpoint", "early_stopping"):
        assert (cfg.callbacks[name].monitor, cfg.callbacks[name].mode) == ("val__weighted_r_r2", "max")
    assert (cfg.trainer.min_epochs, cfg.trainer.max_epochs, cfg.trainer.sync_batchnorm) == (130, 180, True)
    assert cfg.hydra.runtime.choices.loss == "poisson"
    assert cfg.data.augmentations == ["reverse_complement"]


def test_borzoi_model_defaults_to_kernel_l2_without_switching_training_setup() -> None:
    cfg = _compose("config_train", ["model=borzoi"])
    assert cfg.optimizer._target_ == "torch.optim.AdamW"
    assert OmegaConf.to_container(cfg.regularization.l2, resolve=True) == {"kernels": 2e-8, "transformer": 1e-8}

    overridden = _compose("config_train", ["model=borzoi", "regularization.l2.transformer=0"])
    assert overridden.regularization.l2.kernels == 2e-8
    assert overridden.regularization.l2.transformer == 0


def test_crested_model_defaults_to_kernel_l2_without_switching_training_setup() -> None:
    cfg = _compose("config_train", ["model=crested", "task=peak_regression_poisson"])
    assert cfg.optimizer._target_ == "torch.optim.AdamW"
    assert cfg.regularization.l2.kernels == 1e-5
    assert cfg.model_regularization.l2 == {"kernels": 1e-5}
    assert "model_regularization" not in cfg.model

    overridden = _compose("config_train", ["model=crested", "regularization.l2.kernels=0"])
    assert overridden.regularization.l2.kernels == 0


@pytest.mark.parametrize(("config_name", "setup"), CALLERS.items())
def test_caller_selects_setup(config_name: str, setup: str) -> None:
    cfg = _compose(config_name)
    assert cfg.hydra.runtime.choices.training == setup
    assert _training_nodes(cfg) == _training_nodes(_compose(None, [f"+training={setup}"]))
    if config_name == "config_train":
        assert "finetuning" not in cfg
    elif config_name == "config_finetune_specific":
        # Full fine-tuning: nothing frozen, the head-only default is disabled.
        assert cfg.finetuning.freezing == {"freeze_groups": [], "unfreeze_groups": None}
    else:
        assert cfg.finetuning.freezing == {"unfreeze_groups": ["head"]}
    assert ("two_stage" in cfg) == (setup == "mpra_probe_then_unfreeze")


@pytest.mark.parametrize(
    ("config_name", "optimizer", "target"),
    [
        ("config_train", "adam", "torch.optim.Adam"),
        ("config_finetune", "adamw", "torch.optim.AdamW"),
        ("config_finetune_alphagenome_mpra", "adamw", "torch.optim.AdamW"),
    ],
)
def test_building_block_and_value_overrides(config_name: str, optimizer: str, target: str) -> None:
    cfg = _compose(
        config_name,
        [
            f"optimizer={optimizer}",
            "scheduler=linear_warmup_cosine_annealing",
            "learning_rate=5e-5",
            "matmul_precision.precision=high",
            "trainer.max_epochs=2",
            "callbacks.model_checkpoint.save_top_k=3",
            "callbacks.early_stopping=null",
        ],
    )
    assert cfg.hydra.runtime.choices.optimizer == optimizer
    assert cfg.optimizer._target_ == target
    assert cfg.scheduler == OmegaConf.load(CONF / "scheduler" / "linear_warmup_cosine_annealing.yaml")
    assert cfg.learning_rate == 5e-5
    assert cfg.matmul_precision.precision == "high"
    assert cfg.trainer.max_epochs == 2
    assert cfg.callbacks.model_checkpoint.save_top_k == 3
    assert cfg.callbacks.early_stopping is None
    assert "early_stopping" in cfg.callbacks


def test_setup_values_override_selected_building_blocks() -> None:
    cfg = _compose("config_finetune_alphagenome_mpra", ["optimizer=adamw"])
    assert cfg.optimizer._target_ == "torch.optim.AdamW"
    assert cfg.optimizer.weight_decay == 1e-6


def test_setup_can_be_switched_from_the_command_line() -> None:
    cfg = _compose("config_finetune_alphagenome_mpra", ["training=finetune"])
    assert cfg.hydra.runtime.choices.scheduler == "warmup"
    assert list(cfg.callbacks) == ["learning_rate_monitor", "model_checkpoint", "early_stopping"]
    assert "two_stage" not in cfg
    assert cfg.finetuning.pretrained_model == OmegaConf.load(CONF / "checkpoint" / "alphagenome_all_folds.yaml")


def test_finetuning_freezing_and_two_stage_overrides() -> None:
    freezing = _compose("config_finetune_borzoi", ["finetuning.freezing.unfreeze_groups=[head,transformer]"])
    assert freezing.finetuning.freezing.unfreeze_groups == ["head", "transformer"]

    swapped = _compose(
        "config_finetune",
        ["finetuning.freezing.unfreeze_groups=null", "+finetuning.freezing.freeze_groups=[conv_tower]"],
    )
    assert swapped.finetuning.freezing == {"unfreeze_groups": None, "freeze_groups": ["conv_tower"]}

    mpra = _compose(
        "config_finetune_alphagenome_mpra",
        [
            "two_stage.second_stage_lr=1e-5",
            "two_stage.second_stage_epochs=3",
            "two_stage.unfreeze_groups=[encoder,transformer]",
        ],
    )
    assert mpra.two_stage == {
        "enabled": True,
        "second_stage_lr": 1e-5,
        "second_stage_epochs": 3,
        "unfreeze_groups": ["encoder", "transformer"],
    }
    disabled = _compose("config_finetune_alphagenome_mpra", ["two_stage.enabled=false"])
    assert disabled.two_stage.enabled is False


@pytest.mark.parametrize(
    ("config_name", "overrides", "learning_rate", "precision", "unfreeze_groups"),
    [
        ("config_finetune", [], 5e-5, "high", ["encoder"]),
        ("experiment", [], 1e-4, "highest", ["head", "encoder"]),
        (
            "experiment",
            [
                "learning_rate=2e-5",
                "matmul_precision.precision=medium",
                "finetuning.freezing.unfreeze_groups=[head]",
            ],
            2e-5,
            "medium",
            ["head"],
        ),
    ],
)
def test_downstream_yaml_precedence(
    tmp_path: Path,
    config_name: str,
    overrides: list[str],
    learning_rate: float,
    precision: str,
    unfreeze_groups: list[str],
) -> None:
    conf = copytree(CONF, tmp_path / "conf")
    (conf / "task" / "custom.yaml").write_text(
        "# @package _global_\n"
        "defaults:\n"
        "  - profile_regression\n"
        "  - _self_\n"
        "learning_rate: 5e-5\n"
        "matmul_precision:\n"
        "  precision: high\n"
        "finetuning:\n"
        "  freezing:\n"
        "    unfreeze_groups: [encoder]\n"
    )
    (conf / "experiment.yaml").write_text(
        "defaults:\n"
        "  - config_finetune\n"
        "  - _self_\n"
        "learning_rate: 1e-4\n"
        "matmul_precision:\n"
        "  precision: highest\n"
        "finetuning:\n"
        "  freezing:\n"
        "    unfreeze_groups: [head, encoder]\n"
    )

    with initialize_config_dir(config_dir=str(conf), version_base=None):
        cfg = compose(config_name=config_name, overrides=["task=custom", *overrides])

    assert cfg.learning_rate == learning_rate
    assert cfg.matmul_precision.precision == precision
    assert cfg.finetuning.freezing.unfreeze_groups == unfreeze_groups


@pytest.mark.parametrize("devices", [1, 2])
@pytest.mark.parametrize(
    ("config_name", "species", "distributed_strategy"),
    [
        ("enformer_phase1", ["human", "mouse"], "ddp"),
        ("enformer_phase2", ["human"], "ddp_find_unused_parameters_true"),
    ],
)
def test_enformer_tutorial_training_configs(
    tmp_path: Path,
    devices: int,
    config_name: str,
    species: list[str],
    distributed_strategy: str,
) -> None:
    source = (CONF.parent / "tutorials" / "enformer" / "train_enformer.py").read_text()
    yaml_blocks = re.findall(r"^# ```yaml\n(.*?)^# ```$", source, flags=re.MULTILINE | re.DOTALL)
    assert len(yaml_blocks) == 2
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    for phase, block in enumerate(yaml_blocks, start=1):
        yaml = "\n".join(line[2:] if line.startswith("# ") else "" for line in block.splitlines())
        (config_dir / f"enformer_phase{phase}.yaml").write_text(yaml + "\n")

    strategy = "auto" if devices == 1 else distributed_strategy
    overrides = [
        f"hydra.searchpath=[file://{CONF}]",
        f"data.zarr_root={tmp_path / 'dataset.zarr'}",
        f"trainer.devices={devices}",
        f"trainer.strategy={strategy}",
    ]
    warm_start = tmp_path / "phase1" / "checkpoints" / "last.ckpt"
    if config_name == "enformer_phase2":
        overrides.append(f"warm_start_from={warm_start}")
    with initialize_config_dir(config_dir=str(config_dir), version_base=None):
        cfg = compose(config_name=config_name, overrides=overrides)

    assert cfg.data.species == species
    assert cfg.trainer.max_epochs == 1
    assert cfg.trainer.devices == devices
    assert cfg.trainer.strategy == strategy
    assert cfg.data.batch_size == 1
    assert cfg.trainer.accumulate_grad_batches == 1
    assert cfg.callbacks.model_checkpoint.save_last is True
    assert cfg.callbacks.model_checkpoint.every_n_epochs == 1
    if config_name == "enformer_phase2":
        assert cfg.warm_start_from == str(warm_start)
        assert cfg.scheduler.start_factor == cfg.scheduler.end_factor == 1.0
