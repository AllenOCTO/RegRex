"""Regression tests for lightweight and lazy package imports."""

import ast
import os
import subprocess
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parents[1]

# The literal 26-name public contract predates the ownership migration. Do not
# derive this expectation from the facade's __all__ or its lazy dispatch table.
DATA_EXPORT_OWNERS = {
    "BaseSequenceData": "regrex.data.inputs.base",
    "RegRexDataset": "regrex.data.storage.dataset",
    "open_dataset": "regrex.data.storage.dataset",
    "resolve_store_path": "regrex.data.storage.dataset",
    "DATASET_SCHEMA_VERSION": "regrex.data.storage.dataset_store",
    "UnsupportedDatasetError": "regrex.data.storage.dataset_store",
    "AnnotationEntry": "regrex.data.storage.dataset_store",
    "AnnotationInventory": "regrex.data.storage.dataset_store",
    "AnnotationStatus": "regrex.data.storage.dataset_store",
    "InvalidAnnotationError": "regrex.data.storage.annotations",
    "MissingAnnotationError": "regrex.data.storage.annotations",
    "read_inventory": "regrex.data.storage.dataset_store",
    "GenomicData": "regrex.data.inputs.genomic_data",
    "SequenceData": "regrex.data.inputs.sequence_data",
    "VariantData": "regrex.data.inputs.variant_data",
    "BorzoiSquashedScale": "regrex.data.targets.target_transforms",
    "SoftClipParams": "regrex.data.targets.target_transforms",
    "TargetTransform": "regrex.data.targets.target_processing",
    "SequenceProvider": "regrex.data.inputs.sequences",
    "RandomSequenceProvider": "regrex.data.inputs.sequences",
    "FileSequenceProvider": "regrex.data.inputs.sequences",
    "YamlSequenceProvider": "regrex.data.inputs.sequences",
    "GenomicRegionProvider": "regrex.data.inputs.sequences",
    "generate_synthetic_sequence": "regrex.data.inputs.synthetic",
    "generate_synthetic_sequences_batch": "regrex.data.inputs.synthetic",
    "load_synthetic_sequences": "regrex.data.inputs.synthetic",
}

# Explicit moved paths, not a scan of today's files: deleting an owner must not
# silently remove its migration check. Encoding is new, not a moved flat module.
MOVED_MODULES = {
    "inputs": (
        "base",
        "genomic_data",
        "labeled_sequence_data",
        "regression_sequence_data",
        "sequence_data",
        "sequences",
        "synthetic",
        "variant_data",
    ),
    "storage": (
        "annotation_access",
        "annotations",
        "data_view",
        "dataset",
        "dataset_store",
        "memory_store",
        "store_assembly",
        "store_export",
        "target_storage",
        "validation",
        "validation_session",
    ),
    "loading": (
        "augmentations",
        "lightning_datamodule",
        "sequence_classification",
        "sequence_regression",
        "sequence_table",
        "zarr_dataset",
    ),
    "preparation": (
        "bigwig_backend",
        "bigwig_signal",
        "mpra_preparation",
        "orthology",
        "splitters",
        "table_export",
        "table_preparation",
        "table_source",
        "target_conversion",
        "tfr_to_zarr",
        "zarr_build",
    ),
    "targets": ("specificity", "target_geometry", "target_processing", "target_transforms"),
}


def _run_python(script: str, *python_args: str) -> None:
    """Run a subprocess against the source tree."""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPO_ROOT)
    result = subprocess.run(
        [sys.executable, *python_args, "-c", script],
        check=False,
        cwd=REPO_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert result.returncode == 0, result.stdout + result.stderr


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


def test_data_initializer_is_lazy_without_site_packages() -> None:
    """Import and discovery must not resolve owners or require scientific libraries."""
    _run_python(
        f"""
import sys
import regrex.data as data

expected = {list(DATA_EXPORT_OWNERS)!r}
assert data.__all__ == expected
assert set(expected) <= set(dir(data))
assert "__all__" in dir(data)
assert not set(expected) & vars(data).keys()
assert not any(name.startswith("regrex.data.") for name in sys.modules)
heavy = {{"numpy", "pandas", "torch", "lightning", "pytorch_lightning", "zarr", "xarray",
          "pyfaidx", "Bio", "sklearn", "scipy", "h5py", "tensorflow", "pyBigWig", "pybigtools"}}
assert not heavy & {{name.split(".", 1)[0] for name in sys.modules}}
""",
        "-S",
    )


def test_data_type_checking_imports_cover_the_public_contract() -> None:
    """Static type discovery names the same real owners without executing them."""
    path = REPO_ROOT / "regrex/data/__init__.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    declarations = {}
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Name) and node.test.id == "TYPE_CHECKING":
            for statement in ast.walk(node):
                if isinstance(statement, ast.ImportFrom):
                    owner = resolve_name("." * statement.level + (statement.module or ""), "regrex.data")
                    for alias in statement.names:
                        declarations[alias.asname or alias.name] = owner
    assert declarations == DATA_EXPORT_OWNERS


@pytest.mark.parametrize("order", ["facade-first", "owners-first", "loading-first", "api-first", "attribution-first"])
def test_data_exports_and_root_api_keep_owner_identity_in_fresh_processes(order: str) -> None:
    """Exercise eager/lazy crossings without inheriting pytest's module cache."""
    _run_python(
        f"""
from importlib import import_module

owners = {DATA_EXPORT_OWNERS!r}
order = {order!r}
if order == "owners-first":
    for module in reversed(list(dict.fromkeys(owners.values()))):
        import_module(module)
elif order == "loading-first":
    for module in (
        "regrex.data.loading.lightning_datamodule",
        "regrex.data.loading.sequence_table",
        "regrex.data.preparation.table_export",
        "regrex.data.inputs.genomic_data",
    ):
        import_module(module)
elif order == "api-first":
    from regrex import Data, TargetMetadata
elif order == "attribution-first":
    from regrex import ContributionScores, contributions

import regrex.data as data
assert data.__all__ == list(owners)
assert set(owners) <= set(dir(data))
for name, module in owners.items():
    public = getattr(data, name)
    owned = getattr(import_module(module), name)
    assert public is owned, (name, module)
    assert getattr(data, name) is public
    if callable(owned):
        assert owned.__module__ == module, (name, owned.__module__)

from regrex.data.targets.target_transforms import TargetTransform
assert TargetTransform is data.TargetTransform

import regrex
import regrex.api as api
from regrex.api.data import Data
from regrex.api.attribution import ContributionScores, contributions
from regrex.data.storage.target_storage import TargetMetadata
assert regrex.Data is api.Data is Data
assert regrex.TargetMetadata is api.TargetMetadata is TargetMetadata
assert regrex.ContributionScores is api.ContributionScores is ContributionScores
assert regrex.contributions is api.contributions is contributions
assert Data.__module__ == "regrex.api.data"
assert TargetMetadata.__module__ == "regrex.data.storage.target_storage"
"""
    )


@pytest.mark.parametrize(
    ("export", "dependency"),
    [("BaseSequenceData", "pandas"), ("RegRexDataset", "zarr"), ("BorzoiSquashedScale", "numpy")],
)
def test_data_lazy_exports_propagate_missing_dependencies(export: str, dependency: str) -> None:
    """A real missing third-party dependency is not disguised as a missing export."""
    _run_python(
        f"""
import regrex.data as data

try:
    getattr(data, {export!r})
except ModuleNotFoundError as error:
    assert error.name == {dependency!r}, error
else:
    raise AssertionError("missing dependency was swallowed")
assert {export!r} not in vars(data)
""",
        "-S",
    )


def test_data_lazy_exports_propagate_dependency_import_errors() -> None:
    """A dependency's ImportError (not just ModuleNotFoundError) reaches the caller."""
    _run_python(
        """
import sys
import regrex.data as data

failure = ImportError("dependency initialization failed", name="numpy")

class BrokenDependency:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "numpy":
            raise failure

sys.meta_path.insert(0, BrokenDependency())
try:
    data.BorzoiSquashedScale
except ImportError as error:
    assert error is failure
else:
    raise AssertionError("dependency ImportError was swallowed")
assert "BorzoiSquashedScale" not in vars(data)
""",
        "-S",
    )


def test_data_unknown_export_raises_attribute_error() -> None:
    """Unknown attributes fail without attempting to load an owning module."""
    _run_python(
        """
import sys
import regrex.data as data

before = set(sys.modules)
try:
    data.not_a_public_export
except AttributeError as error:
    assert "not_a_public_export" in str(error)
else:
    raise AssertionError("unknown export did not raise AttributeError")
assert set(sys.modules) == before
""",
        "-S",
    )


def test_data_root_contains_only_the_public_facade() -> None:
    """New implementation modules must live in an ownership package, not beside it."""
    assert sorted(path.name for path in (REPO_ROOT / "regrex/data").glob("*.py")) == ["__init__.py"]


@pytest.mark.parametrize("load_public_exports", [False, True], ids=["cold", "after-public-imports"])
def test_moved_modules_have_no_flat_files_or_import_shims(load_public_exports: bool) -> None:
    """Both filesystem shims and aliases installed by public imports are forbidden."""
    _run_python(
        f"""
import sys
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
import regrex.data as data

if {load_public_exports!r}:
    for name in data.__all__:
        getattr(data, name)
    from regrex import Data, TargetMetadata

root = Path(data.__file__).parent
for owner, modules in {MOVED_MODULES!r}.items():
    for module in modules:
        assert (root / owner / (module + ".py")).is_file(), (owner, module)
        assert not (root / (module + ".py")).exists(), module
        assert not (root / (module + ".pyc")).exists(), module
        assert not (root / module).exists(), module
        old = "regrex.data." + module
        assert old not in sys.modules, old
        assert find_spec(old) is None, old
        try:
            import_module(old)
        except ModuleNotFoundError as error:
            assert error.name == old, (old, error.name)
        else:
            raise AssertionError("flat import shim: " + old)
"""
    )
