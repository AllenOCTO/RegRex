"""Data preparation & data loading tools."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from regrex.data.inputs.base import BaseSequenceData
    from regrex.data.inputs.genomic_data import GenomicData, GenomicRegionError
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.data.inputs.sequences import (
        FileSequenceProvider,
        GenomicRegionProvider,
        RandomSequenceProvider,
        SequenceProvider,
        YamlSequenceProvider,
    )
    from regrex.data.inputs.synthetic import (
        generate_synthetic_sequence,
        generate_synthetic_sequences_batch,
        load_synthetic_sequences,
    )
    from regrex.data.inputs.variant_data import VariantData
    from regrex.data.storage.annotation_storage import AnnotationStatus
    from regrex.data.storage.annotations import InvalidAnnotationError, MissingAnnotationError
    from regrex.data.storage.dataset import RegRexDataset, open_dataset, resolve_store_path
    from regrex.data.storage.dataset_store import (
        DATASET_SCHEMA_VERSION,
        AnnotationEntry,
        AnnotationInventory,
        UnsupportedDatasetError,
        read_inventory,
    )
    from regrex.data.targets.target_processing import TargetTransform
    from regrex.data.targets.target_transforms import BorzoiSquashedScale, SoftClipParams

_EXPORT_MODULES = {
    "BaseSequenceData": ".inputs.base",
    "RegRexDataset": ".storage.dataset",
    "open_dataset": ".storage.dataset",
    "resolve_store_path": ".storage.dataset",
    "DATASET_SCHEMA_VERSION": ".storage.dataset_store",
    "UnsupportedDatasetError": ".storage.dataset_store",
    "AnnotationEntry": ".storage.dataset_store",
    "AnnotationInventory": ".storage.dataset_store",
    "AnnotationStatus": ".storage.annotation_storage",
    "InvalidAnnotationError": ".storage.annotations",
    "MissingAnnotationError": ".storage.annotations",
    "read_inventory": ".storage.dataset_store",
    "GenomicData": ".inputs.genomic_data",
    "GenomicRegionError": ".inputs.genomic_data",
    "SequenceData": ".inputs.sequence_data",
    "VariantData": ".inputs.variant_data",
    "BorzoiSquashedScale": ".targets.target_transforms",
    "SoftClipParams": ".targets.target_transforms",
    "TargetTransform": ".targets.target_processing",
    "SequenceProvider": ".inputs.sequences",
    "RandomSequenceProvider": ".inputs.sequences",
    "FileSequenceProvider": ".inputs.sequences",
    "YamlSequenceProvider": ".inputs.sequences",
    "GenomicRegionProvider": ".inputs.sequences",
    "generate_synthetic_sequence": ".inputs.synthetic",
    "generate_synthetic_sequences_batch": ".inputs.synthetic",
    "load_synthetic_sequences": ".inputs.synthetic",
}

__all__ = [
    "BaseSequenceData",
    "RegRexDataset",
    "open_dataset",
    "resolve_store_path",
    "DATASET_SCHEMA_VERSION",
    "UnsupportedDatasetError",
    "AnnotationEntry",
    "AnnotationInventory",
    "AnnotationStatus",
    "InvalidAnnotationError",
    "MissingAnnotationError",
    "read_inventory",
    "GenomicData",
    "GenomicRegionError",
    "SequenceData",
    "VariantData",
    "BorzoiSquashedScale",
    "SoftClipParams",
    "TargetTransform",
    "SequenceProvider",
    "RandomSequenceProvider",
    "FileSequenceProvider",
    "YamlSequenceProvider",
    "GenomicRegionProvider",
    "generate_synthetic_sequence",
    "generate_synthetic_sequences_batch",
    "load_synthetic_sequences",
]


def __getattr__(name: str) -> object:
    """Load a public declaration on access without hiding dependency errors."""
    if name in _EXPORT_MODULES:
        exported = getattr(import_module(_EXPORT_MODULES[name], __name__), name)
        globals()[name] = exported
        return exported
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    """List the public exports and the module's dunder attributes."""
    dunders = {name for name in globals() if name.startswith("__") and name.endswith("__")}
    return sorted({*__all__, *dunders})
