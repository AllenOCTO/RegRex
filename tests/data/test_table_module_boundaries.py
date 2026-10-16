"""Import-direction audit for the table modules: preparation below persistence, the reader below everything."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

import regrex

PACKAGE = Path(regrex.__file__).parent

PERSISTENCE = {
    "regrex.data.dataset_store",
    "regrex.data.store_assembly",
    "regrex.data.store_export",
    "regrex.data.table_export",
    "regrex.data.annotation_access",
    "regrex.data.target_storage",
    "regrex.data.memory_store",
    "zarr",
    "xarray",
}
LIGHTNING = {"lightning", "pytorch_lightning", "regrex.data.sequence_table", "regrex.data.lightning_datamodule"}
DOMAIN = {
    "regrex.data.splitters",
    "regrex.data.target_conversion",
    "regrex.data.table_preparation",
    "regrex.utils.sequence_encoding",
    "regrex.utils.sequence_utils",
    "torch",
}


def imports_of(module: str) -> set[str]:
    path = PACKAGE / Path(*module.split(".")[1:]).with_suffix(".py")
    tree = ast.parse(path.read_text(), filename=str(path))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
    return found


def violations(module: str, forbidden: set[str]) -> list[str]:
    return sorted(name for name in imports_of(module) if any(name == f or name.startswith(f + ".") for f in forbidden))


@pytest.mark.parametrize(
    ("module", "forbidden"),
    [
        ("regrex.data.table_preparation", PERSISTENCE | LIGHTNING),
        ("regrex.data.table_source", PERSISTENCE | LIGHTNING | DOMAIN),
        ("regrex.data.target_conversion", PERSISTENCE | LIGHTNING | {"regrex.data.table_preparation", "torch"}),
        (
            "regrex.data.splitters",
            PERSISTENCE | LIGHTNING | {"regrex.data.table_preparation", "regrex.data.table_source"},
        ),
        (
            "regrex.data.labeled_sequence_data",
            {"regrex.data.table_export", "regrex.data.table_preparation", "regrex.data.store_assembly"},
        ),
        (
            "regrex.data.sequence_data",
            {"regrex.data.table_export", "regrex.data.table_preparation", "regrex.data.store_assembly"},
        ),
        (
            "regrex.data.store_assembly",
            {"regrex.data.table_preparation", "regrex.data.table_export", "regrex.data.sequence_table"},
        ),
    ],
)
def test_module_imports_stay_below_their_layer(module: str, forbidden: set[str]) -> None:
    assert violations(module, forbidden) == []
