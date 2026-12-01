"""Configuration execution for ``regrex/generate.py``.

Covers the two ways a generation run can silently lose work: a generator subtree
that is detached from the config root before its interpolations are resolved, and
sweep jobs that all write to the same output directory.
"""

from pathlib import Path

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import OmegaConf, open_dict

from regrex.generate import _detached_generator_config, main

CONF = Path(__file__).resolve().parents[2] / "conf"
_DESIGN_LENGTH = 32

_LOSS_OVERRIDES = [
    "loss@generator.method_params.input_loss=l1",
    "loss@generator.method_params.output_loss=poisson",
]


class _RecordingModel(torch.nn.Module):
    """Oracle stand-in that records the arguments its config was built with."""

    built: list[dict] = []

    def __init__(self, **kwargs):
        super().__init__()
        self.kwargs = kwargs
        self.linear = torch.nn.Linear(4, 4)
        self.target_names = kwargs.get("target_names", ["t0"])
        type(self).built.append(kwargs)

    def predict_on_design(self, x, padding_mode="random", reduce="mean", target_tracks=None, species=None, **_):
        n_tracks = len(target_tracks) if target_tracks is not None else len(self.target_names)
        return torch.full((x.shape[0], n_tracks), 1.0, device=x.device)


def _compose_generate(overrides: list[str], output_dir: Path):
    """Compose ``config_generate`` with a controlled per-job output directory."""
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(config_name="config_generate", overrides=overrides, return_hydra_config=True)
    with open_dict(cfg):
        cfg.hydra.runtime.output_dir = str(output_dir)
    return cfg


def _resolved_output_path(generator: str, output_dir: Path) -> str:
    cfg = _compose_generate([f"generator={generator}", *_LOSS_OVERRIDES], output_dir)
    HydraConfig.instance().set_config(cfg)
    try:
        return _detached_generator_config(cfg).output_path
    finally:
        HydraConfig.instance().cfg = None


# ---------------------------------------------------------------------------
# Root interpolation survives detachment
# ---------------------------------------------------------------------------
def test_root_interpolation_in_a_non_model_generator_field_resolves():
    cfg = OmegaConf.create(
        {
            "seed": 11,
            "fill": {"_target_": "regrex.utils.fill_strategies.FillConfig", "strategy": "random"},
            "generator": {
                "models": [{"_target_": "unused", "input_length": "${design_length}"}],
                "target_configs": [{"fill": "${fill}"}],
                "noise_seed": "${seed}",
            },
            "design_length": 64,
        }
    )

    detached = _detached_generator_config(cfg)

    assert "models" not in detached, "models are instantiated separately and must not be built twice"
    assert detached.noise_seed == 11
    assert detached.target_configs[0].fill._target_ == "regrex.utils.fill_strategies.FillConfig"


def test_detaching_without_resolving_first_loses_the_root(monkeypatch):
    """A masked copy of the generator subtree cannot resolve ``${fill}``, which lives at the root."""
    cfg = OmegaConf.create({"fill": {"strategy": "random"}, "generator": {"target_configs": [{"fill": "${fill}"}]}})

    masked = OmegaConf.masked_copy(cfg.generator, list(cfg.generator))

    with pytest.raises(Exception, match="fill"):
        OmegaConf.to_container(masked, resolve=True)


def test_a_mandatory_value_left_unset_fails_with_its_key():
    cfg = OmegaConf.create("generator:\n  method_params:\n    output_loss: ???\n")

    with pytest.raises(Exception, match="generator.method_params.output_loss"):
        _detached_generator_config(cfg)


def test_multi_model_entries_resolve_root_references_and_build_once(tmp_path):
    """A root reference inside a model entry resolves, and each model is constructed exactly once."""
    _RecordingModel.built = []
    cfg = OmegaConf.create(
        {
            "seed": 3,
            "design_length": _DESIGN_LENGTH,
            "data": {
                "_target_": "regrex.data.inputs.sequences.RandomSequenceProvider",
                "length": "${design_length}",
                "random_state": "${seed}",
            },
            "generator": {
                "_target_": "regrex.generating.generator.SequenceGenerator",
                "models": [
                    {"_target_": f"{__name__}._RecordingModel", "target_names": ["a"], "tag": "${seed}"},
                    {"_target_": f"{__name__}._RecordingModel", "target_names": ["b"], "tag": "${design_length}"},
                ],
                "target_configs": [
                    {"tracks": [0], "signals": [2.0], "species": "human", "reduce": "mean"},
                    {"tracks": [0], "signals": [0.0], "species": "human", "reduce": "mean"},
                ],
                "max_iter": 2,
                "method_params": {"batch_size": 2, "lr": 0.5, "verbose": False},
                "output_path": str(tmp_path / "generated_sequences"),
            },
        }
    )

    main.__wrapped__(cfg)

    assert [entry["tag"] for entry in _RecordingModel.built] == [3, _DESIGN_LENGTH]
    assert len(_RecordingModel.built) == 2, "models must be instantiated once, not again inside the generator"
    assert (tmp_path / "generated_sequences" / "sequences.fasta").exists()


# ---------------------------------------------------------------------------
# Per-job output directories
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("generator", ["ledidi_example", "ledidi_multi_model_example"])
def test_shipped_generator_writes_into_the_job_output_directory(generator, tmp_path):
    first = _resolved_output_path(generator, tmp_path / "job0")
    second = _resolved_output_path(generator, tmp_path / "job1")

    assert first == str(tmp_path / "job0" / "generated_sequences")
    assert second == str(tmp_path / "job1" / "generated_sequences")
    assert first != second, "sweep jobs must not share one generated_sequences directory"


def test_sweep_gives_every_job_its_own_directory():
    """``hydra.sweep.subdir`` keeps a ``--multirun`` job's artifacts separate from its siblings."""
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(config_name="config_generate", overrides=_LOSS_OVERRIDES, return_hydra_config=True)

    subdir = OmegaConf.to_container(cfg.hydra.sweep, resolve=False)["subdir"]
    assert "hydra.job.num" in subdir


@pytest.mark.parametrize("multiple_models", [False, True])
def test_cli_cpu_device_never_moves_models_to_cuda(tmp_path, monkeypatch, multiple_models):
    """An explicit CPU job stays on CPU even on a CUDA-capable host."""
    devices = []
    original_to = _RecordingModel.to

    def observe_to(self, device, *args, **kwargs):
        devices.append(torch.device(device).type)
        # Observe an unwanted CUDA transfer without requiring GPU hardware.
        if torch.device(device).type == "cuda":
            return self
        return original_to(self, device, *args, **kwargs)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(_RecordingModel, "to", observe_to)
    model_config = {"_target_": f"{__name__}._RecordingModel"}
    cfg = OmegaConf.create(
        {
            "seed": 3,
            "model": model_config,
            "data": {"_target_": "regrex.data.inputs.sequences.RandomSequenceProvider", "length": 32},
            "generator": {
                "_target_": "regrex.generating.generator.SequenceGenerator",
                "device": "cpu",
                "max_iter": 2,
                "target_configs": {"tracks": [0], "signals": [2.0]},
                "method_params": {"batch_size": 2, "verbose": False},
                "output_path": str(tmp_path / "run"),
                **({"models": [model_config, model_config]} if multiple_models else {}),
            },
        }
    )
    main.__wrapped__(cfg)
    assert devices and set(devices) == {"cpu"}, f"CPU job requested model transfers to {devices}"
    assert (tmp_path / "run" / "generation.yaml").exists()
