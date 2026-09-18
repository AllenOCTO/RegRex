"""``InferenceExperiment``: config-driven plain-prediction runs (``task=predict``).

Wraps the existing :func:`regrex.inference_tasks.run_predict` task runner (itself a
thin artifact layer over :func:`regrex.models.prediction.predict_sequences`) with the
uniform experiment surface -- ``config``, ``experiment_id``, ``preview()``,
``save_config()``, ``run()`` -- described in the experiment design plan. No
prediction loop, model loader, or config hasher is reimplemented here: model
resolution mirrors ``regrex/inference.py`` (``hydra.utils.instantiate``), sequence
loading delegates to :func:`regrex.data.inference_inputs.load_seq_data`, artifact
writing delegates to :func:`regrex.inference_tasks.run_predict`, and
identity/provenance delegate to :mod:`regrex.experiments.identity`/
:mod:`regrex.experiments.provenance`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import hydra.utils
import torch
from omegaconf import DictConfig, OmegaConf

from regrex.data.base import BaseSequenceData
from regrex.data.inference_inputs import load_seq_data
from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import compute_experiment_id
from regrex.experiments.paths import resolve_output_dir
from regrex.experiments.preview import ExperimentPreview, NonSerializableInput, check_serializability
from regrex.experiments.provenance import Provenance, build_provenance, resolve_run_config, write_provenance
from regrex.inference_tasks.prediction import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_CONFIG_FILENAME,
    DEFAULT_PREDICTIONS_FILENAME,
    DEFAULT_TABLE_FILENAME,
    run_predict,
)
from regrex.models.base import BaseModel
from regrex.models.prediction import PredictionResult, as_sequence_data
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

DEFAULT_CONFIG_NAME = "config_inference"

SequenceInput = BaseSequenceData | torch.Tensor | Sequence[str]


@dataclass(frozen=True)
class InferenceExperimentResult:
    """Result of :meth:`InferenceExperiment.run`.

    Wraps the shared :class:`PredictionResult` with the run's identity, output
    location, artifact paths, and provenance record, instead of re-deriving any of
    the fields ``PredictionResult``/``Provenance`` already carry.
    """

    prediction: PredictionResult
    experiment_id: str
    output_dir: Path
    artifacts: dict[str, Path]
    provenance: Provenance

    @property
    def config(self) -> dict[str, object]:
        """Canonicalized scientific config, sourced from ``provenance.config``."""
        return self.provenance.config


class InferenceExperiment:
    """Config-driven plain-prediction experiment.

    ``regrex/inference.py`` is a thin adapter over this class for ``task=predict``;
    other tasks (``embeddings``, ...) are dispatched unchanged. Live ``model``/
    ``sequences`` objects can be injected for notebook use, and are reused as-is by
    the CLI (which already loads both before task dispatch) instead of being
    resolved a second time.

    Args:
        config: Resolved inference config (as produced by ``@hydra.main`` or
            :meth:`from_config`).
        model: Optional already-loaded model. When given, ``config.model`` is not
            instantiated.
        sequences: Optional already-loaded sequences. When given, ``config.data``
            is not read and no sequence file is loaded.
    """

    def __init__(
        self,
        config: DictConfig,
        *,
        model: BaseModel | None = None,
        sequences: SequenceInput | None = None,
    ) -> None:
        self.config = config
        self._model = model
        self._sequences = sequences

    @classmethod
    def from_inputs(
        cls,
        *,
        model: BaseModel,
        sequences: str | SequenceInput,
        output: str | Path,
        batch_size: int = DEFAULT_BATCH_SIZE,
        species: str | None = None,
        seed: int = 42,
        show_progress: bool = True,
        save_predictions: bool = True,
        save_table: bool = True,
    ) -> InferenceExperiment:
        """Create a prediction experiment without constructing a configuration manually.

        Args:
            model: Loaded model, reused on its current device without loading weights.
            sequences: DNA string, sequence of strings, integer tensor ``(N, L)``,
                or sequence container compatible with the model.
            output: Directory for prediction artifacts and provenance.
            batch_size: Number of sequences per forward pass; must be a positive integer.
            species: Required head name for models with species-keyed targets.
            seed: Random seed applied when the experiment runs.
            show_progress: Whether to display prediction batch progress.
            save_predictions: Whether to save the raw prediction tensor.
            save_table: Whether to save the prediction table.

        Returns:
            An experiment with inspectable configuration. Construction performs no I/O
            or prediction. Injected inputs must be supplied again after saving/reloading
            the configuration, as reported by :meth:`preview`.

        Raises:
            ValueError: If batch_size is not a positive integer.
        """
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            message = "batch_size must be a positive integer"
            logger.error(message)
            raise ValueError(message)

        config = OmegaConf.create(
            {
                "name": "inference",
                "task": "predict",
                "seed": seed,
                "species": species,
                "hydra": {"run": {"dir": str(output)}},
                "predict": {
                    "batch_size": batch_size,
                    "show_progress": show_progress,
                    "save_predictions": save_predictions,
                    "save_table": save_table,
                },
            }
        )
        return cls(config, model=model, sequences=[sequences] if isinstance(sequences, str) else sequences)

    @classmethod
    def from_config(
        cls,
        overrides: Mapping[str, object] | None = None,
        *,
        config_name: str = DEFAULT_CONFIG_NAME,
        model: BaseModel | None = None,
        sequences: SequenceInput | None = None,
    ) -> InferenceExperiment:
        """Compose ``config_name`` (forcing ``task=predict``) via the Hydra Compose API.

        Args:
            overrides: Dotted-key/value overrides; a ``None`` value keeps the
                composed default (see :func:`compose_experiment_config`).
            config_name: Name of a config under ``conf/`` to compose.
            model: Optional already-loaded model to inject.
            sequences: Optional already-loaded sequences to inject.

        Returns:
            An :class:`InferenceExperiment` over the composed config.
        """
        config = compose_experiment_config(config_name, overrides, extra_overrides=["task=predict"])
        return cls(config, model=model, sequences=sequences)

    @classmethod
    def from_config_file(
        cls,
        path: str | Path,
        *,
        model: BaseModel | None = None,
        sequences: SequenceInput | None = None,
    ) -> InferenceExperiment:
        """Rebuild an experiment from a config file previously written by :meth:`save_config`."""
        loaded = OmegaConf.load(path)
        if not isinstance(loaded, DictConfig):
            msg = f"{path} does not contain a top-level mapping; cannot rebuild an InferenceExperiment from it."
            logger.error(msg)
            raise TypeError(msg)
        return cls(loaded, model=model, sequences=sequences)

    @property
    def experiment_id(self) -> str:
        """Deterministic id over the scientific config (unaffected by injected live objects)."""
        return compute_experiment_id(self.config)

    @property
    def output_dir(self) -> Path:
        """Resolved output directory, honouring an active Hydra runtime when present."""
        return resolve_output_dir(self.config)

    def preview(self) -> ExperimentPreview:
        """Summarize the run without loading weights, sequence files, or running compute."""
        predict_cfg = self.config.get("predict") or OmegaConf.create({})
        resolved_choices = {
            "model": str(self.config.model.get("_target_", "unknown")) if "model" in self.config else "<injected>",
            "data_source": str(self.config.data.get("source", "tabular")) if "data" in self.config else "<injected>",
            "species": str(self.config.get("species")),
        }
        estimated_work: dict[str, int] = {"batch_size": int(predict_cfg.get("batch_size", 8))}
        n_sequences = self._known_sequence_count()
        if n_sequences is not None:
            estimated_work["n_sequences"] = n_sequences

        non_serializable = check_serializability({"model": self._model})
        if self._sequences is not None:
            non_serializable += (
                NonSerializableInput(
                    name="sequences",
                    type_name=f"{type(self._sequences).__module__}.{type(self._sequences).__qualname__}",
                    reason="Injected sequences are not saved in the config; re-inject them after reloading.",
                ),
            )

        return ExperimentPreview(
            experiment_id=self.experiment_id,
            output_dir=self.output_dir,
            resolved_choices=resolved_choices,
            non_serializable=non_serializable,
            compatibility=(),
            estimated_work=estimated_work,
        )

    def _known_sequence_count(self) -> int | None:
        """Sequence count if already known without touching the filesystem, else ``None``."""
        if self._sequences is None:
            return None
        if isinstance(self._sequences, torch.Tensor):
            return int(self._sequences.shape[0])
        return len(self._sequences)

    def save_config(self, path: str | Path) -> Path:
        """Save configuration as YAML; injected models and sequences must be supplied again on reload."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(self.config, path)
        return path

    def _resolve_model(self) -> BaseModel:
        if self._model is not None:
            return self._model
        model = hydra.utils.instantiate(self.config.model)
        device = _resolve_device(str(self.config.get("device", "auto")))
        model.to(device)
        model.eval()
        return model

    def _resolve_sequences(self, model: BaseModel) -> BaseSequenceData:
        if self._sequences is not None:
            return as_sequence_data(self._sequences, model)
        return load_seq_data(self.config, model)

    def _artifact_paths(self, output_dir: Path) -> dict[str, Path]:
        predict_cfg = self.config.get("predict") or OmegaConf.create({})
        candidates = {
            "config": output_dir / str(predict_cfg.get("config_filename", DEFAULT_CONFIG_FILENAME)),
        }
        if bool(predict_cfg.get("save_predictions", True)):
            candidates["predictions"] = output_dir / str(
                predict_cfg.get("predictions_filename", DEFAULT_PREDICTIONS_FILENAME)
            )
        if bool(predict_cfg.get("save_table", True)):
            candidates["table"] = output_dir / str(predict_cfg.get("table_filename", DEFAULT_TABLE_FILENAME))
        return {name: path for name, path in candidates.items() if path.exists()}

    def run(self) -> InferenceExperimentResult:
        """Run plain prediction and return the typed result plus artifact/provenance info.

        Returns:
            An :class:`InferenceExperimentResult` wrapping the
            :class:`~regrex.models.prediction.PredictionResult` produced by
            :func:`regrex.inference_tasks.run_predict`.
        """
        started_at = datetime.now()
        seed = self.config.get("seed")
        if seed is not None:
            torch.manual_seed(int(seed))
        model = self._resolve_model()
        seq_data = self._resolve_sequences(model)
        output_dir = self.output_dir

        prediction = run_predict(model, seq_data, self.config, output_dir)

        experiment_id = self.experiment_id
        artifacts = self._artifact_paths(output_dir)
        device = str(next(model.parameters()).device) if any(True for _ in model.parameters()) else None
        provenance = build_provenance(
            resolve_run_config(self.config),
            experiment_id,
            started_at=started_at,
            completed_at=datetime.now(),
            seed=self.config.get("seed"),
            device=device,
            artifacts=artifacts,
        )
        provenance_path = write_provenance(output_dir, provenance)
        artifacts = {**artifacts, "provenance": provenance_path}

        return InferenceExperimentResult(
            prediction=prediction,
            experiment_id=experiment_id,
            output_dir=output_dir,
            artifacts=artifacts,
            provenance=provenance,
        )


def _resolve_device(device: str) -> str:
    """Mirror ``regrex/inference.py``'s device resolution for the notebook/config path."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device
