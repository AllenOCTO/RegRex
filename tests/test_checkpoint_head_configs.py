"""Checkpoint and head descriptors compose into the legacy finetuning keys."""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import OmegaConf

CONF = Path(__file__).resolve().parents[1] / "conf"
CHECKPOINT = "checkpoint@finetuning.pretrained_model"
HEAD = "head@finetuning.adapter"
# caller -> (checkpoint descriptor or None when inline, head descriptor or None when inline/null)
CALLERS = {
    "config_finetune": ("enformer_official", "enformer"),
    "config_finetune_borzoi": ("borzoi_replicate_0", "borzoi"),
    "config_finetune_alphagenome": ("alphagenome_all_folds", "alphagenome"),
    "config_finetune_alphagenome_mpra": ("alphagenome_all_folds", "mpra"),
    "config_finetune_dilated_cnn": (None, "dilated_cnn"),
    "config_finetune_classification_dilated_cnn": (None, "dilated_cnn_logits"),
    "config_finetune_specific": (None, None),
}


def _compose(config_name: str, overrides: list[str] | None = None):
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        return compose(config_name=config_name, overrides=overrides or [])


def _plain(node) -> dict:
    return OmegaConf.to_container(node, resolve=False)


def test_descriptor_groups_are_discoverable() -> None:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        loader = GlobalHydra.instance().config_loader()
        # Zoo names live in the checkpoint/zoo subgroup, not among the descriptors.
        assert loader.get_group_options("checkpoint") == [
            "alphagenome_all_folds",
            "bg_human_dilated_cnn",
            "bg_human_enformer",
            "bg_macaque_dilated_cnn",
            "borzoi_replicate_0",
            "borzoi_replicate_1",
            "borzoi_replicate_2",
            "borzoi_replicate_3",
            "deep_biccn",
            "deep_biccn2",
            "enformer_official",
        ]
        assert loader.get_group_options("head") == [
            "alphagenome",
            "borzoi",
            "dilated_cnn",
            "dilated_cnn_logits",
            "enformer",
            "mpra",
        ]


@pytest.mark.parametrize(("config_name", "descriptors"), CALLERS.items())
def test_caller_selects_descriptors_into_legacy_keys(config_name: str, descriptors: tuple) -> None:
    checkpoint, head = descriptors
    cfg = _compose(config_name)
    assert set(cfg.finetuning) == {"pretrained_model", "adapter", "freezing"}
    assert "checkpoint" not in cfg and "head" not in cfg
    if checkpoint is not None:
        expected = OmegaConf.load(CONF / "checkpoint" / f"{checkpoint}.yaml")
        assert _plain(cfg.finetuning.pretrained_model) == _plain(expected)
    if head is not None:
        assert _plain(cfg.finetuning.adapter) == _plain(OmegaConf.load(CONF / "head" / f"{head}.yaml"))
    elif config_name == "config_finetune_specific":
        assert cfg.finetuning.adapter is None


def test_mpra_head_leaves_bin_count_to_the_builder() -> None:
    cfg = _compose("config_finetune_alphagenome_mpra")
    assert cfg.finetuning.adapter.attach == "encoder"
    assert cfg.finetuning.adapter.pooling.n_bins == "auto"


def test_legacy_key_overrides_still_apply() -> None:
    cfg = _compose(
        "config_finetune_alphagenome_mpra",
        ["finetuning.pretrained_model.model_name=/local/weights.safetensors", "finetuning.adapter.dropout=0.2"],
    )
    assert cfg.finetuning.pretrained_model.model_name == "/local/weights.safetensors"
    assert cfg.finetuning.pretrained_model.source == "alphagenome"
    assert cfg.finetuning.adapter.dropout == 0.2
    assert cfg.finetuning.adapter.hidden_sizes == [1024]


def test_group_override_replaces_only_its_block() -> None:
    default = _compose("config_finetune")
    cfg = _compose("config_finetune", [f"{CHECKPOINT}=borzoi_replicate_0", f"{HEAD}=borzoi"])
    assert _plain(cfg.finetuning.pretrained_model) == _plain(
        OmegaConf.load(CONF / "checkpoint" / "borzoi_replicate_0.yaml")
    )
    assert _plain(cfg.finetuning.adapter) == {"_target_": "regrex.models.head_adapters.BorzoiAdapter"}
    assert cfg.finetuning.freezing == default.finetuning.freezing


def test_alphagenome_finetune_selects_the_organism_trunk() -> None:
    """The organism override reaches the loaded trunk, and a misspelled key fails composition."""
    from hydra.errors import ConfigCompositionException
    from hydra.utils import instantiate

    from regrex.models.alphagenome import ALPHAGENOME_ORGANISM_HUMAN, ALPHAGENOME_ORGANISM_MOUSE

    default = _compose("config_finetune_alphagenome")
    assert default.finetuning.pretrained_model.organism_index == ALPHAGENOME_ORGANISM_HUMAN

    cfg = _compose(
        "config_finetune_alphagenome",
        [
            f"finetuning.pretrained_model.organism_index={ALPHAGENOME_ORGANISM_MOUSE}",
            "finetuning.pretrained_model.model_name=/local/model_all_folds.safetensors",
        ],
    )
    with patch("regrex.models.alphagenome.AlphaGenome") as alphagenome_cls:
        alphagenome_cls.from_pretrained.return_value = MagicMock(heads={"atac": MagicMock()})
        model = instantiate(cfg.finetuning.pretrained_model)
    alphagenome_cls.from_pretrained.assert_called_once_with("/local/model_all_folds.safetensors")
    assert model.organism_index == ALPHAGENOME_ORGANISM_MOUSE

    with pytest.raises(ConfigCompositionException):
        _compose("config_finetune_alphagenome", ["finetuning.pretrained_model.organism=1"])


# caller -> (backbone class, head class) the composed head block selects.
HEAD_CLASSES = {
    "config_finetune": ("regrex.models.enformer.EnformerWrapper", "regrex.models.head_adapters.EnformerAdapter"),
    "config_finetune_borzoi": ("regrex.models.borzoi.BorzoiWrapper", "regrex.models.head_adapters.BorzoiAdapter"),
    "config_finetune_alphagenome": (
        "regrex.models.alphagenome.AlphaGenomeWrapper",
        "regrex.models.head_adapters.AlphaGenomeAdapter",
    ),
    "config_finetune_alphagenome_mpra": (
        "regrex.models.alphagenome.AlphaGenomeWrapper",
        "regrex.models.readout_head.ScalarReadoutHead",
    ),
    "config_finetune_dilated_cnn": (
        "regrex.models.dilated_cnn.DilatedCNN",
        "regrex.models.head_adapters.DilatedCNNAdapter",
    ),
    "config_finetune_classification_dilated_cnn": (
        "regrex.models.dilated_cnn.DilatedCNN",
        "regrex.models.head_adapters.DilatedCNNAdapter",
    ),
}


@pytest.mark.parametrize(("config_name", "classes"), HEAD_CLASSES.items())
def test_packaged_head_selects_its_class_and_accepts_the_backbone(config_name: str, classes: tuple) -> None:
    from hydra.utils import get_class

    from regrex.models.head_builder import resolve_head_config

    backbone, head = classes
    cfg = _compose(config_name)
    assert cfg.finetuning.adapter._target_ == head
    # Output heads keep the checkpoint's geometry; only a cut-point head reads the data length.
    resolved = resolve_head_config(
        cfg.finetuning.adapter, get_class(backbone), input_length=cfg.data.get("input_length")
    )
    assert "auto" not in str(resolved)
