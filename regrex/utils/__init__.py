from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .generation_output_utils import parse_design_fasta, parse_design_header
    from .logger import setup_logger
    from .sequence_encoding import (
        create_random_one_hot_torch,
        indices_to_seq,
        one_hot_to_indices,
        one_hot_to_seq_torch,
        reverse_complement,
        seq_to_indices,
        seq_to_one_hot_numpy,
        seq_to_one_hot_torch,
        to_one_hot,
        validate_dna_sequence,
    )
    from .versioning import get_git_info, log_version_info

_LAZY_EXPORTS: dict[str, str] = {
    "setup_logger": ".logger",
    "get_git_info": ".versioning",
    "log_version_info": ".versioning",
    "parse_design_header": ".generation_output_utils",
    "parse_design_fasta": ".generation_output_utils",
    "seq_to_indices": ".sequence_encoding",
    "indices_to_seq": ".sequence_encoding",
    "to_one_hot": ".sequence_encoding",
    "one_hot_to_indices": ".sequence_encoding",
    "seq_to_one_hot_numpy": ".sequence_encoding",
    "seq_to_one_hot_torch": ".sequence_encoding",
    "one_hot_to_seq_torch": ".sequence_encoding",
    "create_random_one_hot_torch": ".sequence_encoding",
    "reverse_complement": ".sequence_encoding",
    "validate_dna_sequence": ".sequence_encoding",
}

__all__ = [
    "setup_logger",
    "get_git_info",
    "log_version_info",
    "parse_design_header",
    "parse_design_fasta",
    "seq_to_indices",
    "indices_to_seq",
    "to_one_hot",
    "one_hot_to_indices",
    "seq_to_one_hot_numpy",
    "seq_to_one_hot_torch",
    "one_hot_to_seq_torch",
    "create_random_one_hot_torch",
    "reverse_complement",
    "validate_dna_sequence",
]


def __getattr__(name: str) -> object:
    """Load an exported utility on access without hiding dependency errors."""
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    value = getattr(import_module(module_name, __name__), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the public exports and the module's dunder attributes."""
    dunders = {name for name in globals() if name.startswith("__") and name.endswith("__")}
    return sorted({*__all__, *dunders})
