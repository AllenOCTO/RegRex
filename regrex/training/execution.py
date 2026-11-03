"""Execute a :class:`~regrex.training.composition.TrainingComposition` on the core training path.

:func:`execute` builds (or takes) the caller's model, trains it with :func:`regrex.train.fit`,
the same path as ``python -m regrex.train``, restores the selected best checkpoint into it and
describes the Model by that checkpoint from then on (a borrowed module stays borrowed).
Execution checks the composition could not perform are enforced here: built-model facts are
bound again, each target and prediction obligation is checked on every batch, and an
obligation this runner cannot check stops the run before it starts. The caller's random
generators, environment and matmul precision are restored afterwards; the run itself is seeded
from the config, as the CLI seeds it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, cast

import lightning as L
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from omegaconf import OmegaConf

from regrex._config import _config_error
from regrex.data.loading.augmentations import ReverseComplement
from regrex.models.base import BaseModel, model_output_geometry
from regrex.training.batch_utils import _resolve_and_check_content_mask, prepare_targets
from regrex.training.composition import TrainingComposition
from regrex.utils.global_state import preserved_global_state
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

_Check = Callable[[torch.Tensor], str | None]


def _finite(values: torch.Tensor) -> str | None:
    return None if bool(torch.isfinite(values).all()) else "a NaN or infinite value"


def _finite_nonnegative(values: torch.Tensor) -> str | None:
    return None if bool(torch.isfinite(values).all() and (values >= 0).all()) else "a non-finite or negative value"


def _integers(values: torch.Tensor) -> str | None:
    return None if bool((values == values.round()).all()) else "a non-integer value"


def _one_hot(values: torch.Tensor) -> str | None:
    binary = bool(((values == 0) | (values == 1)).all())
    return None if binary and bool((values.sum(dim=-1) == 1).all()) else "a row that is not one-hot"


def _nonnegative(values: torch.Tensor) -> str | None:
    return None if bool((values >= 0).all()) else "a negative value"


# Checked for every run, whatever the task: no loss or metric is meaningful on these.
_ALWAYS = {"targets.finite": _finite}
# Obligations checked on every training and validation batch, keyed by obligation check.
_TARGET_CHECKS: dict[str, _Check] = {
    "targets.finite_nonnegative": _finite_nonnegative,
    "targets.integer_counts": _integers,
    "targets.one_hot": _one_hot,
}
_PREDICTION_CHECKS: dict[str, _Check] = {"predictions.nonnegative": _nonnegative}
# Obligations the run itself enforces: apply_freezing_config rejects unknown groups,
# _BatchContract.on_fit_start requires train and validation rows whose track axis is the built
# model's target_names in order (binding.target_names on the loaded datasets), and the
# datamodule's setup re-evaluates the task's data rules (regrex.training.data_requirements),
# among them the declared class_order against the loaded training dataset's track axis.
_ENFORCED_BY_RUN = frozenset({"freezing.groups", "partitions.membership", "targets.class_order_labels"})
# Checked by _BatchContract outside the per-value tables: the effective mask of every batch.
_VALID_SCALAR_BINS = "target_mask.valid_scalar_bins"
# Deferred metadata rules must have a named execution-time validator. Built rules
# are re-evaluated after materialization; strand pairing is checked on the actual
# training dataset before Lightning reads even its first sanity-validation batch.
_BUILT_RULES = frozenset(
    {"binding.input_length", "binding.target_names", "binding.output_bins", "requires.model.output"}
)
_STRAND_PAIRING_RULE = "requires.augment.reverse_complement"


@dataclass(frozen=True)
class TrainingRun:
    """What :func:`execute` did: the trained module (holding the best weights) and the run's records."""

    composition: TrainingComposition  # frozen for replay before training
    network: BaseModel
    metrics: Mapping[str, float | torch.Tensor]
    config: Mapping[str, Any]
    provenance: Mapping[str, Any]
    artifacts: Mapping[str, Path]  # each checkpoint written, by its path within the checkpoint directory
    best_checkpoint: Path
    last_checkpoint: Path | None


def execute(composition: TrainingComposition) -> TrainingRun:
    """Train the composition's Model in place and restore its best checkpoint into it.

    Raises:
        ValueError: The composition has failures or missing declarations, the built model
            does not fit the Data, or a batch breaks a target or prediction obligation.
        NotImplementedError: An obligation this runner cannot check yet, such as a Data
            ``selection`` or an in-memory Data, or a Model recipe the core training path cannot
            run yet (an untrained architecture with a head).
        FileExistsError: The output directory already holds checkpoints.
        RuntimeError: The run selected no best checkpoint.
    """
    _require_ready(composition)
    if not composition.model_config.runnable:  # before the Model is built or anything is written
        raise _config_error(NotImplementedError, f"Training.run: {composition.model_config.reason}")
    checks = _batch_checks(composition)
    cfg = composition.run_config()
    checkpoint_dir = _checkpoint_dir(cfg)
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise _config_error(
            FileExistsError,
            f"Training.run: {checkpoint_dir} already holds checkpoints. Choose a new output_dir (or "
            "checkpoint dirpath); resuming a run is not supported yet.",
        )
    stale_recipe = composition.model_recipe_reason()
    if stale_recipe is not None:
        raise _config_error(ValueError, f"Training.run: {stale_recipe}")
    frozen = composition.for_run()
    state = composition.model.state
    with preserved_global_state():
        network = state.materialize(seed=composition.seed, declaration=composition.model.declaration)
        _require_built_fit(composition)
        modes = {module: module.training for module in network.modules()}
        device = next(network.parameters()).device
        from regrex.train import fit

        try:
            outcome = fit(
                cfg,
                run_dir=composition.output_dir,
                network=network,
                resume=False,
                callbacks=[checks],
                loss=composition.task.live_loss,  # type: ignore[arg-type]
                provenance=_run_provenance(composition),
            )
        finally:  # the caller's modes and device, also when the run fails
            for module, training in modes.items():
                module.training = training
            network.to(device)
    callback = outcome.trainer.checkpoint_callback
    if not isinstance(callback, ModelCheckpoint):
        callback = None
    best = Path(callback.best_model_path) if callback is not None and callback.best_model_path else None
    if best is None or not best.is_file():
        raise _config_error(
            RuntimeError,
            "Training.run: the run selected no best checkpoint, so no best weights can be restored. "
            "Keep the model_checkpoint callback and a validation split that logs its monitored metric.",
        )
    metrics = {name: _captured(value) for name, value in outcome.trainer.callback_metrics.items()}
    saved = torch.load(best, map_location="cpu", weights_only=False)["state_dict"]
    network.load_state_dict(
        {key.removeprefix("model."): value for key, value in saved.items() if key.startswith("model.")}
    )
    block = outcome.metadata.block  # what every checkpoint of this run carries
    provenance = {**block["provenance"], "selected_checkpoint": best}
    # The Model is now the best checkpoint, with its saved run metadata; a next Training replays from it.
    state.adopt_checkpoint(best, metadata=block)
    last = Path(callback.last_model_path) if callback is not None and callback.last_model_path else None
    written = Path(callback.dirpath) if callback is not None and callback.dirpath else checkpoint_dir
    artifacts = {str(path.relative_to(written)): path for path in sorted(written.rglob("*.ckpt")) if path.is_file()}
    return TrainingRun(
        composition=frozen,
        network=network,
        metrics=metrics,
        config=block["training_config"],  # the same resolved config every checkpoint carries
        provenance=provenance,
        artifacts=artifacts,
        best_checkpoint=best,
        last_checkpoint=last if last is not None and last.is_file() else None,
    )


def _checkpoint_dir(cfg: Any) -> Path:
    """Where the ``model_checkpoint`` callback writes; selecting the best weights needs it."""
    dirpath = OmegaConf.select(cfg, "callbacks.model_checkpoint.dirpath")
    if not dirpath:
        raise _config_error(
            ValueError,
            "Training.run selects the best weights with the model_checkpoint callback; keep it, "
            "with a dirpath, in the config.",
        )
    return Path(str(dirpath)).expanduser().resolve()


def _require_ready(composition: TrainingComposition) -> None:
    problems = [
        f"{result.rule}: {result.reason}" + (f" Fix: {result.fix}" if result.fix else "")
        for result in composition.results
        if result.outcome == "FAIL" or (result.outcome == "UNKNOWN" and result.cause == "undeclared")
    ]
    if problems:
        raise _config_error(
            ValueError,
            "Training.run: the composition is not runnable:\n" + "\n".join(f"  - {p}" for p in problems),
        )


def _require_built_fit(composition: TrainingComposition) -> None:
    """Re-evaluate all Model-dependent requirements, not just the Model/Data binding."""
    problems = [
        f"{result.rule}: {result.reason}"
        for result in composition.recheck()
        if result.outcome != "PASS"
        and not (result.outcome == "UNKNOWN" and result.cause == "deferred" and result.rule == _STRAND_PAIRING_RULE)
    ]
    if problems:
        raise _config_error(
            ValueError,
            "Training.run: the built model does not fit the Data or task:\n" + "\n".join(f"  - {p}" for p in problems),
        )


def _batch_checks(composition: TrainingComposition) -> _BatchContract:
    deferred = [r for r in composition.results if r.outcome == "UNKNOWN" and r.cause == "deferred"]
    unsupported = [
        f"{obligation.check}: {obligation.reason}"
        for obligation in composition.obligations
        if obligation.check not in _TARGET_CHECKS
        and obligation.check not in _PREDICTION_CHECKS
        and obligation.check not in _ENFORCED_BY_RUN
        and obligation.check != _VALID_SCALAR_BINS
    ]
    unsupported.extend(
        f"{result.rule}: {result.reason}"
        for result in deferred
        if result.rule not in _BUILT_RULES and result.rule != _STRAND_PAIRING_RULE
    )
    if unsupported:
        raise _config_error(
            NotImplementedError,
            "Training.run cannot check these requirements yet, so it does not start:\n"
            + "\n".join(f"  - {u}" for u in unsupported),
        )
    checks = {obligation.check for obligation in composition.obligations}
    if _target_kind(composition) != "counts":
        checks.discard("targets.integer_counts")  # applies to counts targets only
    return _BatchContract(
        {**_ALWAYS, **{name: check for name, check in _TARGET_CHECKS.items() if name in checks}},
        {name: check for name, check in _PREDICTION_CHECKS.items() if name in checks},
        strand_pairing=any(result.rule == _STRAND_PAIRING_RULE for result in deferred),
        valid_bins=_VALID_SCALAR_BINS in checks,
    )


def _target_kind(composition: TrainingComposition) -> object:
    entry = composition.data.preview["species"][composition.species]["target_metadata"]
    metadata = entry.get(OmegaConf.select(composition.config, "data.target_array")) or {}
    return metadata.get("kind")


class _BatchContract(L.Callback):
    """Check target and prediction obligations on every training and validation batch.

    Batch checks run at batch start, before the batch reaches the loss, an optimizer step or a
    metric. ``valid_bins`` requires every target bin to be supervised under the loss's effective
    mask (an explicit ``target_mask``, else the ``content_mask``).
    """

    def __init__(
        self,
        targets: Mapping[str, _Check],
        predictions: Mapping[str, _Check],
        *,
        strand_pairing: bool = False,
        valid_bins: bool = False,
    ) -> None:
        self.targets, self.predictions = dict(targets), dict(predictions)
        self.strand_pairing, self.valid_bins = strand_pairing, valid_bins
        self._hook: Any = None

    def on_fit_start(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        datamodule: Any = getattr(trainer, "datamodule", None)
        model = cast(BaseModel, pl_module.model)
        for split in ("train", "val"):
            dataset = getattr(datamodule, f"{split}_dataset", None)
            if dataset is None or len(dataset) == 0:
                raise _config_error(ValueError, f"Training.run: the Data split selects no {split} rows.")
            for species_dataset in _species_datasets(dataset):
                _require_bound_targets(model, species_dataset, split)
        if self.strand_pairing:
            dataset = datamodule.train_dataset
            augmentations = [aug for aug in dataset.augmentations if isinstance(aug, ReverseComplement)]
            if not augmentations:
                raise _config_error(ValueError, "Training.run: the required reverse-complement augmentation is absent.")
            for augmentation in augmentations:
                augmentation.validate(dataset)
                if augmentation.strand_pair is None:
                    raise _config_error(
                        ValueError,
                        "Training.run: stranded reverse complement requires track_strand_pair metadata. "
                        "Provide one reciprocal partner index per track before training.",
                    )
        if self.predictions:
            network = cast(torch.nn.Module, pl_module.model)
            self._hook = network.register_forward_hook(self._check_predictions)

    def on_fit_end(self, trainer: L.Trainer, pl_module: L.LightningModule) -> None:
        if self._hook is not None:
            self._hook.remove()
            self._hook = None

    def on_exception(self, trainer: L.Trainer, pl_module: L.LightningModule, exception: BaseException) -> None:
        self.on_fit_end(trainer, pl_module)

    def on_train_batch_start(self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int):
        self._check_batch(batch, cast(BaseModel, pl_module.model))

    def on_validation_batch_start(
        self, trainer: L.Trainer, pl_module: L.LightningModule, batch: Any, batch_idx: int, dataloader_idx: int = 0
    ):
        self._check_batch(batch, cast(BaseModel, pl_module.model))

    def _check_batch(self, batch: dict[str, torch.Tensor], model: BaseModel) -> None:
        target, mask = _effective_targets(batch, model)
        supervised = mask.all(dim=-1)  # (B, output_bins), as select_valid_bins keeps bins
        if self.valid_bins and not bool(supervised.all()):
            source = "target_mask" if batch.get("target_mask") is not None else "content_mask (no target_mask)"
            raise _config_error(
                ValueError,
                f"Training.run: a target batch breaks {_VALID_SCALAR_BINS}: {int((~supervised).sum())} target "
                f"bin(s) are invalid in its {source}. Classification metrics do not apply masks yet, so every "
                "row must be supervised; exclude these rows from the split or correct their padding or "
                "target-invalidity annotation.",
            )
        self._check(self.targets, target[supervised], "target")

    def _check_predictions(self, _module: torch.nn.Module, _inputs: Any, output: torch.Tensor) -> None:
        self._check(self.predictions, output.detach(), "prediction")

    @staticmethod
    def _check(checks: Mapping[str, _Check], values: torch.Tensor, label: str) -> None:
        for name, check in checks.items():
            problem = check(values)
            if problem is not None:
                raise _config_error(ValueError, f"Training.run: a {label} batch breaks {name}: it holds {problem}.")


def _species_datasets(dataset: Any) -> list[Any]:
    """The per-species datasets behind a loaded split: one for a single species."""
    datasets = getattr(dataset, "datasets", None)
    return list(datasets.values()) if isinstance(datasets, Mapping) else [dataset]


def _require_bound_targets(model: BaseModel, dataset: Any, split: str) -> None:
    """Re-evaluate ``binding.target_names`` on a loaded split: its track axis is the model's names, in order.

    The composition bound the model to the Data's tracks as captured at construction; the
    loaded store is authoritative for the columns the loss and metrics see. A store whose
    tracks were reordered or renamed since would otherwise train under the captured names
    and save checkpoints whose outputs mean other tracks than they are labelled.
    """
    names = model.target_names
    if isinstance(names, Mapping):
        names = names.get(dataset.species, [])
    tracks = list(dataset.celltype_names)
    if list(names) != tracks:
        raise _config_error(
            ValueError,
            f"Training.run [{dataset.species}]: the loaded {split} rows' tracks {tracks[:10]} differ from the "
            f"model's target names {list(names)[:10]} (binding.target_names). The store's tracks changed after "
            "this Training was composed; compose it again on the current store.",
        )


def _effective_targets(batch: dict[str, torch.Tensor], model: BaseModel) -> tuple[torch.Tensor, torch.Tensor]:
    """Crop targets ``(B, output_bins, C)`` and resolve their mask exactly as the core loss does."""
    return prepare_targets(
        batch["target"],
        batch.get("target_mask"),
        _resolve_and_check_content_mask(batch, batch["seq"]),
        output_bins=model.output_bins,
        bin_size=model.bin_size,
        target_coordinates=batch.get("target_coordinates"),
        output_geometry=model_output_geometry(model),
    )


def _captured(value: torch.Tensor | float) -> float | torch.Tensor:
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        return float(value) if value.numel() == 1 else value.clone()
    return float(value)


def _run_provenance(composition: TrainingComposition) -> dict[str, Any]:
    """Provenance entries the API adds to the run's checkpoints: what the run started from."""
    state = composition.model.state
    return {
        "model": {"origin": state.origin, "description": state.describe(), "module_id": id(state.module())},
        "task": composition.task.label,
        "results": [asdict(result) for result in composition.results],
    }
