"""AST-only ownership audit: parsing, preparation, persistence and numerical targets."""

from __future__ import annotations

import ast
import sys
from importlib.util import resolve_name
from pathlib import Path

import pytest

PACKAGE = Path(__file__).parents[2] / "regrex"

# annotations is a schema module, despite living alongside persistence. It may
# be used by preparation; annotation_access and the store operations may not.
ANNOTATION_SCHEMA = ("regrex.data.storage.annotations",)
PERSISTENCE = {
    "regrex.data.storage",
    "regrex.data.preparation.table_export",
    "zarr",
    "xarray",
}
LIGHTNING = {"lightning", "pytorch_lightning", "regrex.data.loading"}
DOMAIN = {
    "regrex.data.preparation.splitters",
    "regrex.data.preparation.target_conversion",
    "regrex.data.preparation.table_preparation",
    "regrex.data.inputs",
    "regrex.data.targets",
    "regrex.utils.sequence_encoding",
    "regrex.utils.sequence_utils",
    "torch",
}
TARGET_FORBIDDEN = {
    "regrex.data.storage",
    "regrex.data.loading",
    "regrex.data.preparation",
    "zarr",
    "xarray",
}


def imports_in_source(source: str, module: str, *, is_package: bool = False) -> set[str]:
    """Resolve lexical import paths, including function-local and TYPE_CHECKING imports.

    A from-import contributes each qualified imported name, not just its parent:
    ``from ..storage import dataset_store`` must not hide the persistence dependency.
    These are lexical paths (possibly symbols), not runtime module resolution.
    """
    tree = ast.parse(source, filename=module)
    package = module if is_package else module.rpartition(".")[0]
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = resolve_name("." * node.level + base, package)
            found.update(base if alias.name == "*" else f"{base}.{alias.name}" for alias in node.names)
    return found


def imports_of(module: str) -> set[str]:
    """Read module/package source without importing it or any dependencies."""
    path = PACKAGE.joinpath(*module.split(".")[1:])
    is_package = path.is_dir()
    path = path / "__init__.py" if is_package else path.with_suffix(".py")
    return imports_in_source(path.read_text(), module, is_package=is_package)


def matches(name: str, prefixes: set[str] | tuple[str, ...]) -> bool:
    """Match a dependency or its members, never a similarly prefixed sibling."""
    return any(name == prefix or name.startswith(prefix + ".") for prefix in prefixes)


def violations(imports: set[str], forbidden: set[str], *, allowed: tuple[str, ...] = ()) -> list[str]:
    """Find disallowed dependencies with narrow schema exceptions."""
    return sorted(name for name in imports if matches(name, forbidden) and not matches(name, allowed))


def modules_in(owner: str) -> list[str]:
    """Include every source module and initializer, so new files enter the audit."""
    modules = []
    for path in sorted((PACKAGE / "data" / owner).rglob("*.py")):
        relative = path.relative_to(PACKAGE.parent).with_suffix("")
        if relative.name == "__init__":
            relative = relative.parent
        modules.append(".".join(relative.parts))
    assert modules, owner
    return modules


def facade_imports(imports: set[str]) -> list[str]:
    """Reject facade access while allowing imports of the actual owning packages."""
    owners = {"inputs", "storage", "loading", "preparation", "targets"}
    return sorted(
        name
        for name in imports
        if name == "regrex.data" or (name.startswith("regrex.data.") and name.split(".")[2] not in owners)
    )


def test_internal_imports_use_data_owners_directly() -> None:
    for path in PACKAGE.rglob("*.py"):
        relative = path.relative_to(PACKAGE.parent).with_suffix("")
        is_package = relative.name == "__init__"
        module = ".".join((relative.parent if is_package else relative).parts)
        imports = imports_in_source(path.read_text(), module, is_package=is_package)
        assert not facade_imports(imports), (module, facade_imports(imports))


@pytest.mark.parametrize(
    "source",
    [
        "from regrex.data import open_dataset",
        "from regrex.data import RegRexDataset as Dataset",
        "from regrex.data import *",
        "import regrex.data as data",
        "from regrex import data as data_api",
        "from .. import open_dataset",
        "from ... import data",
    ],
)
@pytest.mark.parametrize("wrapper", ["{}", "def deferred():\n    {}", "if TYPE_CHECKING:\n    {}"])
def test_facade_audit_catches_indirect_storage_imports(source: str, wrapper: str) -> None:
    imports = imports_in_source(wrapper.format(source), "regrex.data.preparation.table_preparation")
    assert facade_imports(imports)


@pytest.mark.parametrize(
    "source",
    ["from regrex.data import storage", "from ..storage.dataset import open_dataset", "from .. import inputs"],
)
def test_facade_audit_allows_direct_owner_imports(source: str) -> None:
    assert not facade_imports(imports_in_source(source, "regrex.data.preparation.table_preparation"))


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("regrex.data.preparation.table_preparation", PERSISTENCE | LIGHTNING),
        ("regrex.data.preparation.table_source", PERSISTENCE | LIGHTNING | DOMAIN),
        (
            "regrex.data.preparation.target_conversion",
            PERSISTENCE | LIGHTNING | {"regrex.data.preparation.table_preparation", "torch"},
        ),
        (
            "regrex.data.preparation.splitters",
            PERSISTENCE
            | LIGHTNING
            | {"regrex.data.preparation.table_preparation", "regrex.data.preparation.table_source"},
        ),
        (
            "regrex.data.inputs.labeled_sequence_data",
            {"regrex.data.preparation", "regrex.data.storage.store_assembly"},
        ),
        (
            "regrex.data.inputs.sequence_data",
            {"regrex.data.preparation", "regrex.data.storage.store_assembly"},
        ),
        (
            "regrex.data.storage.store_assembly",
            {"regrex.data.preparation", "regrex.data.loading"},
        ),
        (
            "regrex.data.storage.sequence_inputs",
            {"regrex.api", "regrex.data.preparation", "regrex.data.loading"},
        ),
        ("regrex.data.preparation.table_export", LIGHTNING | {"torch"}),
        # Xarray is genuinely used by the schema's validators, not store I/O.
        (
            "regrex.data.storage.annotations",
            (PERSISTENCE - {"xarray"}) | LIGHTNING | {"regrex.data.preparation"},
        ),
    ],
)
def test_module_imports_stay_below_their_layer(module: str, forbidden: set[str]) -> None:
    assert violations(imports_of(module), forbidden, allowed=ANNOTATION_SCHEMA) == []


@pytest.mark.parametrize("module", modules_in("inputs"))
def test_input_containers_do_not_depend_on_preparation(module: str) -> None:
    assert violations(imports_of(module), {"regrex.data.preparation"}) == []


@pytest.mark.parametrize("module", modules_in("targets"))
def test_numerical_targets_do_not_depend_on_storage_or_loading(module: str) -> None:
    # Torch/pandas are legitimate here; only encoding has the NumPy-only contract.
    assert violations(imports_of(module), TARGET_FORBIDDEN) == []


def test_target_encoding_is_numpy_only_apart_from_logging() -> None:
    imports = imports_of("regrex.data.targets.encoding")
    unexpected = {
        name
        for name in imports
        if name.split(".", 1)[0] not in sys.stdlib_module_names and not matches(name, {"numpy", "regrex.utils.logger"})
    }
    assert unexpected == set()


@pytest.mark.parametrize(
    ("source", "module", "expected"),
    [
        (
            "import regrex.data.storage.dataset_store as store",
            "regrex.data.preparation.table_preparation",
            "regrex.data.storage.dataset_store",
        ),
        (
            "from regrex.data.storage import dataset_store as store",
            "regrex.data.preparation.table_preparation",
            "regrex.data.storage.dataset_store",
        ),
        ("from regrex.data import storage", "regrex.data.preparation.table_preparation", "regrex.data.storage"),
        (
            "from ..storage import annotation_access as access",
            "regrex.data.preparation.table_preparation",
            "regrex.data.storage.annotation_access",
        ),
        (
            "from ..storage.dataset_store import open_store",
            "regrex.data.preparation.table_preparation",
            "regrex.data.storage.dataset_store.open_store",
        ),
        (
            "from . import table_export as export",
            "regrex.data.preparation.table_preparation",
            "regrex.data.preparation.table_export",
        ),
        (
            "from .table_export import *",
            "regrex.data.preparation.table_preparation",
            "regrex.data.preparation.table_export",
        ),
        ("from .. import preparation", "regrex.data.inputs.sequence_data", "regrex.data.preparation"),
        ("from ..loading import zarr_dataset", "regrex.data.targets.encoding", "regrex.data.loading.zarr_dataset"),
        ("from zarr import open_group", "regrex.data.targets.specificity", "zarr.open_group"),
        ("import xarray as xr", "regrex.data.targets.specificity", "xarray"),
    ],
)
@pytest.mark.parametrize("wrapper", ["{}", "def deferred():\n    {}", "if TYPE_CHECKING:\n    {}"])
def test_ast_audit_catches_absolute_relative_and_deferred_imports(
    source: str,
    module: str,
    expected: str,
    wrapper: str,
) -> None:
    # The unconditional raise and undefined TYPE_CHECKING guard also ensure these
    # snippets are only parsed, never executed to discover their dependencies.
    imports = imports_in_source("raise RuntimeError('do not execute')\n" + wrapper.format(source), module)
    assert imports == {expected}
    forbidden = PERSISTENCE | LIGHTNING | {"regrex.data.preparation"}
    assert violations(imports, forbidden, allowed=ANNOTATION_SCHEMA) == [expected]


@pytest.mark.parametrize(
    "source",
    [
        "from regrex.data.storage.annotations import VariableInfo",
        "from regrex.data.storage import annotations as schema",
        "from ..storage.annotations import AxisName",
        "from ..storage import annotations",
        "if TYPE_CHECKING:\n    from ..storage.annotations import VariableInfo",
        "def deferred():\n    from ..storage import annotations",
    ],
)
def test_preparation_can_import_annotation_schema_but_not_persistence(source: str) -> None:
    module = "regrex.data.preparation.table_preparation"
    imports = imports_in_source(source, module)
    assert imports
    assert violations(imports, PERSISTENCE, allowed=ANNOTATION_SCHEMA) == []
    # The exception belongs to preparation, not the storage-free numerical layer.
    assert violations(imports, TARGET_FORBIDDEN)
    mixed = imports_in_source(source + "\nfrom ..storage.annotation_access import publish_frame", module)
    assert violations(mixed, PERSISTENCE, allowed=ANNOTATION_SCHEMA) == [
        "regrex.data.storage.annotation_access.publish_frame",
    ]


def test_ast_audit_resolves_relative_imports_in_package_initializers() -> None:
    imports = imports_in_source("from . import table_export", "regrex.data.preparation", is_package=True)
    assert violations(imports, PERSISTENCE) == ["regrex.data.preparation.table_export"]


def test_ast_audit_does_not_match_similarly_named_modules_or_import_strings() -> None:
    imports = imports_in_source(
        '"from ..storage import dataset_store"\nimport xarray_helpers\nimport regrex.data.storage_helpers',
        "regrex.data.preparation.table_preparation",
    )
    assert violations(imports, PERSISTENCE) == []
