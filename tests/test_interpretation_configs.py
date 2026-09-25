"""Composition checks for the live interpretation and inference presets."""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

CONF_DIR = Path(__file__).resolve().parents[1] / "conf"
INTERPRETATION_TASKS = (
    "contributions",
    "seqlets",
    "saturation_mutagenesis",
    "marginalization",
    "genomic_region",
)


@pytest.mark.parametrize("task", INTERPRETATION_TASKS)
def test_interpretation_task_presets(task: str) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config_interpret", overrides=[f"task={task}"])

    expected = OmegaConf.load(CONF_DIR / "task" / f"{task}.yaml")
    assert OmegaConf.to_container(cfg[task], resolve=True) == OmegaConf.to_container(expected[task], resolve=True)
    assert set(cfg) & set(INTERPRETATION_TASKS) == {task}


def test_interpretation_defaults_to_contributions() -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="config_interpret")

    assert set(cfg) & set(INTERPRETATION_TASKS) == {"contributions"}


@pytest.mark.parametrize("overrides", [[], ["task=embeddings"]], ids=["default", "explicit-task"])
def test_inference_uses_complete_embeddings_preset(overrides: list[str]) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(
            config_name="config_inference",
            overrides=[*overrides, "data.metadata_columns=[cell_type]"],
        )

    expected = OmegaConf.merge({"data": cfg.data}, OmegaConf.load(CONF_DIR / "task" / "embeddings.yaml"))
    assert OmegaConf.to_container(cfg.embeddings, resolve=True) == OmegaConf.to_container(
        expected.embeddings, resolve=True
    )
    assert cfg.save_embeddings is True


@pytest.mark.parametrize("overrides", [[], ["task=marginalization"]], ids=["default", "explicit-task"])
def test_marginalization_example_selects_one_task(overrides: list[str]) -> None:
    with initialize_config_dir(config_dir=str(CONF_DIR), version_base=None):
        cfg = compose(config_name="example_marginalization", overrides=overrides)
        base = compose(config_name="config_interpret", overrides=["task=marginalization"])

    assert set(cfg) & set(INTERPRETATION_TASKS) == {"marginalization"}
    assert cfg.seed == base.seed
    assert cfg.device == base.device
    assert cfg.species == base.species
    assert cfg.marginalization.motifs == ["GATAA", "CACGTG", "CANNTG", "TATAAA", "CAAT"]
    assert cfg.marginalization.batch_size == 16
    assert cfg.marginalization.position_testing.enabled is True
    assert cfg.marginalization.position_testing.motif_index == base.marginalization.position_testing.motif_index
    assert [position.fraction for position in cfg.marginalization.position_testing.positions] == [0.4, 0.5, 0.6]
