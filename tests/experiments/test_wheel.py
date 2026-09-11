"""Smoke-test composition from installed wheel resources outside the checkout."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.integration
def test_installed_wheel_composes_outside_checkout(tmp_path):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("Wheel smoke test requires uv")
    repository = Path(__file__).resolve().parents[2]
    wheel_dir = tmp_path / "wheels"
    installed = tmp_path / "installed"
    custom_configs = tmp_path / "custom configs"
    custom_configs.mkdir()
    (custom_configs / "custom.yaml").write_text(
        "defaults:\n  - config_evaluate\n  - _self_\nseed: 42\n", encoding="utf-8"
    )
    environment = {**os.environ, "UV_NO_SOURCES": "1"}
    subprocess.run(
        [uv, "build", "--wheel", "--out-dir", str(wheel_dir), str(repository)],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel = next(wheel_dir.glob("*.whl"))
    subprocess.run(
        [uv, "pip", "install", "--python", sys.executable, "--no-deps", "--target", str(installed), str(wheel)],
        cwd=tmp_path,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    script = """
import sys
from importlib.resources import files
from pathlib import Path

installed = Path(sys.argv[1])
sys.path.insert(0, str(installed))
import regrex
from hydra.core.hydra_config import HydraConfig
from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.paths import resolve_output_dir

assert Path(regrex.__file__).is_relative_to(installed)
assert files("regrex").joinpath("conf/config_evaluate.yaml").is_file()
config = compose_experiment_config("config_evaluate")
assert resolve_output_dir(config) == Path("hydraruns/eval")
custom = compose_experiment_config("custom", config_dir="custom configs")
assert custom.seed == 42
assert resolve_output_dir(custom) == Path("hydraruns/eval")
assert not HydraConfig.initialized()
"""
    result = subprocess.run(
        [sys.executable, "-I", "-c", script, str(installed)],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
