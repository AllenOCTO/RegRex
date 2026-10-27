"""Regression tests for lightweight and lazy package imports."""

import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).parents[1]


def _run_python(script: str, *python_args: str) -> None:
    """Run a subprocess against the source tree."""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPO_ROOT)
    subprocess.run(
        [sys.executable, *python_args, "-c", script],
        check=True,
        cwd=REPO_ROOT,
        env=environment,
    )


def test_logger_import_does_not_load_heavy_dependencies() -> None:
    """Importing the logger submodule should not load data or model libraries."""
    _run_python(
        """
import sys

from regrex.utils.logger import setup_logger
from regrex.utils import setup_logger as public_setup_logger

assert callable(setup_logger)
assert public_setup_logger is setup_logger
assert not {"pandas", "numpy", "torch"} & {name.split(".", 1)[0] for name in sys.modules}
"""
    )


def test_public_exports_load_lazily_with_existing_identities() -> None:
    """Root modules and utility functions retain their public exports and identities."""
    _run_python(
        """
import regrex
from regrex import utils
from regrex.utils import parse_design_header, seq_to_indices
from regrex.utils.generation_output_utils import parse_design_header as direct_parse_design_header
from regrex.utils.sequence_encoding import seq_to_indices as direct_seq_to_indices

module_exports = {"evaluation", "generating", "hub", "models", "training", "utils"}
assert module_exports <= set(regrex.__all__)
assert set(regrex.__all__) <= set(dir(regrex))
assert utils is regrex.utils
assert regrex.list_models is regrex.models.list_models
assert set(utils.__all__) <= set(dir(utils))
assert "__all__" in dir(utils)
for name in utils.__all__:
    getattr(utils, name)
assert parse_design_header is direct_parse_design_header
assert seq_to_indices is direct_seq_to_indices
assert seq_to_indices("ACGT").tolist() == [0, 1, 2, 3]
assert parse_design_header(">designed seq 1 | selected tracks: H3K27ac:liver")["design_id"] == 1
"""
    )


def test_lazy_exports_preserve_dependency_errors_and_attribute_errors() -> None:
    """Lazy access should expose genuine dependency and unknown-attribute errors."""
    _run_python(
        """
import regrex
from regrex import utils

try:
    utils.seq_to_indices
except ModuleNotFoundError as error:
    assert error.name == "numpy"
else:
    raise AssertionError("missing numpy dependency was swallowed")

for module in (regrex, utils):
    try:
        module.not_a_public_export
    except AttributeError:
        pass
    else:
        raise AssertionError("unknown attribute did not raise AttributeError")
""",
        # -S skips site-packages, simulating a missing dependency without uninstalling it.
        "-S",
    )
