"""The packaged ``enformer`` preset declares the upstream width options a reduced model needs."""

import hydra
import pytest
import torch
from omegaconf import OmegaConf

import regrex as rr
from regrex._config import _config_root
from regrex.models.enformer import EnformerWrapper

SMALL = {"dim": 48, "dim_divisible_by": 8, "depth": 1, "heads": 2, "attn_dim_key": 8}


def test_public_model_accepts_dim_divisible_by():
    model = rr.Model("enformer", **SMALL)
    assert model.config["model"]["dim_divisible_by"] == 8


@pytest.mark.slow
def test_default_matches_upstream_and_a_reduced_width_builds():
    config = OmegaConf.create(_config_root().joinpath("model", "enformer.yaml").read_text())
    assert config.dim_divisible_by == 128  # enformer-pytorch's default: unchanged full-size model

    small = OmegaConf.to_container(OmegaConf.merge(config, SMALL))
    model = hydra.utils.instantiate(small, target_names=["t0", "t1"], _recursive_=False, _convert_="all")
    assert isinstance(model, EnformerWrapper)
    with torch.no_grad():
        output = model.eval()(torch.randint(0, 4, (1, model.input_length)))
    assert output.shape == (1, model.output_bins, 2)
