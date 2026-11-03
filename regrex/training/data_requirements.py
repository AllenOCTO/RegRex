"""Enforce task-dependent dataset declarations for both API and CLI training."""

from collections.abc import Sequence
from typing import cast

from omegaconf import DictConfig

from regrex._config import _config_error
from regrex._config.facts import SpeciesFacts, TargetFacts
from regrex._config.requirements import evaluate_training, validate_training_requires
from regrex._config.task import _requires
from regrex.data.loading.augmentations import ReverseComplement
from regrex.data.loading.lightning_datamodule import ZarrDataModule
from regrex.data.loading.zarr_dataset import MultiSpecieRandomDataset, SingleSpecieDataset
from regrex.data.storage.dataset import open_dataset


def validate_data_requirements(
    cfg: DictConfig,
    datamodule: ZarrDataModule,
    *,
    training: SingleSpecieDataset | MultiSpecieRandomDataset | None = None,
) -> None:
    """Check loaded training metadata before publishing datasets or consuming any batches.

    Unknown kind is allowed unless the task needs it. Unknown strand is allowed unless
    RC has positive probability. Stranded RC additionally needs task permission and a
    reciprocal pairing that exchanges opposite strands (unstranded tracks pair to themselves).
    Geometry and pairing-index validation remain owned by ``ReverseComplement.validate``.
    """
    requires = _requires(cfg, "training")
    if requires is not None:
        validate_training_requires(requires, "training")
    training = training if training is not None else datamodule.train_dataset
    if training is None:
        raise _config_error(ValueError, "Dataset requirements must be checked after datamodule.setup().")
    datasets = training.datasets if isinstance(training, MultiSpecieRandomDataset) else {training.species: training}
    infos = {info.name: info for info in open_dataset(datamodule.zarr_root).species}
    for species, dataset in datasets.items():
        info = infos[species]
        tracks = dataset._tracks_ref.read()
        strands = None if info.strand_variable is None else tracks[info.strand_variable].tolist()
        stranded = None if strands is None else any(value != "." for value in strands)
        metadata = info.target_metadata.get(dataset.target_array, {})
        # open_dataset validates kinds and class names; its frozen mappings expose object values.
        target: TargetFacts = {
            "kind": cast(str | None, metadata.get("kind")),
            "output_bins": dataset.targets.shape[1],
            "num_tracks": dataset.targets.shape[2],
        }
        if "class_order" in metadata:
            target["class_order"] = list(cast(Sequence[str], metadata["class_order"]))
        facts: SpeciesFacts = {
            "targets": {dataset.target_array: target},
            "track_ids": tuple(dataset.celltype_names),
            "stranded": stranded,
        }
        rc = [aug for aug in dataset.augmentations if isinstance(aug, ReverseComplement) and aug.p > 0]
        pairing_verified = True
        for augmentation in rc:
            augmentation.validate(dataset)
            pair = augmentation.strand_pair
            if strands is not None and not stranded and pair is not None and pair.tolist() != list(range(len(strands))):
                raise _config_error(
                    ValueError,
                    f"Training [{species}]: track_strand_pair must pair unstranded tracks to themselves. "
                    "Remove the pairing metadata or replace it with one self index per track.",
                )
            if stranded:
                if pair is None:
                    pairing_verified = False
                else:
                    opposite = {"+": "-", "-": "+", ".": "."}
                    assert strands is not None
                    pairing_verified &= all(
                        strands[partner] == opposite[strand] and (strand != "." or partner == index)
                        for index, (strand, partner) in enumerate(zip(strands, pair.tolist(), strict=True))
                    )
        results = evaluate_training(
            requires,
            target_array=dataset.target_array,
            data={species: facts},
            augment={"reverse_complement": bool(rc), "strand_pairing_verified": pairing_verified},
        )
        problems = [
            f"{result.rule}: {result.reason}. Fix: {result.fix}" for result in results if result.outcome != "PASS"
        ]
        if problems:
            raise _config_error(ValueError, f"Training [{species}]: " + "\n".join(problems))
