"""``BenchmarkExperiment``: a config-driven facade over manifest evaluation.

This module wraps the existing manifest-driven evaluation pipeline
(:func:`regrex.evaluation.evaluator.run_evaluation`, :class:`~regrex.evaluation.manifest.EvaluationManifest`,
the prediction cache, and the reporting helpers) and adds no scientific algorithm of its
own. Model loading, dataset instantiation, prediction, caching, and metrics computation
all stay in :mod:`regrex.evaluation`. ``BenchmarkExperiment`` only composes config,
resolves the output directory, computes a deterministic experiment id, offers a
metadata-only preview, and writes provenance next to ``run_evaluation``'s results.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from omegaconf import DictConfig, OmegaConf

from regrex.evaluation.evaluator import EvaluationResults, run_evaluation
from regrex.evaluation.manifest import EvaluationManifest
from regrex.experiments.compose import compose_experiment_config
from regrex.experiments.identity import compute_experiment_id
from regrex.experiments.preview import ExperimentPreview, check_serializability
from regrex.experiments.provenance import build_provenance, write_provenance
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: Name of the top-level Hydra config this experiment composes (``conf/config_evaluate.yaml``).
CONFIG_NAME = "config_evaluate"


def _manifest_identity_payload(manifest: EvaluationManifest) -> dict[str, object]:
    """Canonical, JSON-safe representation of a manifest's entries for identity hashing.

    Using the parsed entries (rather than the raw ``config.eval`` subtree) means the
    experiment id reflects what will actually run even when ``manifest`` was injected
    directly instead of parsed from ``config.eval`` (see :meth:`BenchmarkExperiment.from_manifest`).
    """
    return {"entries": [dict(vars(entry)) for entry in manifest.entries]}


@dataclass(frozen=True)
class BenchmarkPreview(ExperimentPreview):
    """:class:`~regrex.experiments.preview.ExperimentPreview` with benchmark metadata.

    ``models`` and ``datasets`` are collected from the manifest's already-parsed entries
    only -- no checkpoint is loaded and no dataset config is instantiated to produce them.
    """

    models: tuple[str, ...] = ()
    datasets: tuple[str, ...] = ()

    def to_json_dict(self) -> dict[str, object]:
        """Return this preview as a plain JSON-safe dict, including benchmark metadata."""
        payload = super().to_json_dict()
        payload["models"] = list(self.models)
        payload["datasets"] = list(self.datasets)
        return payload


@dataclass
class BenchmarkExperiment:
    """Config-driven facade over :func:`regrex.evaluation.evaluator.run_evaluation`.

    Construct via :meth:`from_config` (compose ``conf/config_evaluate.yaml`` and parse its
    manifest, matching ``regrex/evaluate.py``) or :meth:`from_manifest` (inject an
    already-built, possibly live, manifest). Direct construction is also supported for
    callers that already hold a resolved ``DictConfig``.

    Args:
        config: Resolved ``config_evaluate``-shaped configuration, as produced by
            :func:`~regrex.experiments.compose.compose_experiment_config` or an active
            ``@hydra.main`` run.
        manifest: Parsed :class:`~regrex.evaluation.manifest.EvaluationManifest`. When
            ``None`` (the default), it is built from ``config.eval`` via
            :meth:`EvaluationManifest.from_config`, identical to what
            ``regrex/evaluate.py`` does. Passing an already-built manifest injects a
            live, in-memory manifest instead of one parsed from serialized config;
            :meth:`preview` then reports it under ``non_serializable``.
    """

    config: DictConfig
    manifest: EvaluationManifest | None = None
    _injected_manifest: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self._injected_manifest = self.manifest is not None
        if self.manifest is None:
            self.manifest = EvaluationManifest.from_config(self.config.eval)

    @classmethod
    def from_config(
        cls,
        overrides: Mapping[str, object] | None = None,
        *,
        extra_overrides: Sequence[str] = (),
    ) -> BenchmarkExperiment:
        """Compose ``conf/config_evaluate.yaml`` and build the facade from it.

        Args:
            overrides: Dotted-key/value pairs translated to Hydra override strings; a
                ``None`` value is omitted so the composed default wins.
            extra_overrides: Raw Hydra override strings applied after ``overrides``, so
                explicit overrides always take precedence over the translated keyword
                overrides.

        Returns:
            A :class:`BenchmarkExperiment` whose manifest is parsed from the composed
            config, matching what ``regrex/evaluate.py`` builds for the same overrides.
        """
        config = compose_experiment_config(CONFIG_NAME, overrides, extra_overrides=extra_overrides)
        return cls(config=config)

    @classmethod
    def from_manifest(
        cls,
        manifest: EvaluationManifest,
        overrides: Mapping[str, object] | None = None,
        *,
        extra_overrides: Sequence[str] = (),
    ) -> BenchmarkExperiment:
        """Build the facade from an already-constructed, in-memory manifest.

        The config is still composed from ``conf/config_evaluate.yaml`` (so ``seed``,
        ``device``, ``cache_dir``, ``output_dir``, etc. keep their usual
        defaults/overrides), but ``manifest`` is used as-is instead of being rebuilt
        from ``config.eval``. Use this to inject a manifest assembled in Python (e.g.
        from live objects a notebook already holds) rather than one parsed from a
        serialized ``eval=`` YAML file.

        Args:
            manifest: Pre-built manifest to run as-is.
            overrides: Dotted-key/value pairs for the composed ``config_evaluate``.
            extra_overrides: Raw Hydra override strings, applied after ``overrides``.

        Returns:
            A :class:`BenchmarkExperiment` wrapping the injected ``manifest``.
        """
        config = compose_experiment_config(CONFIG_NAME, overrides, extra_overrides=extra_overrides)
        return cls(config=config, manifest=manifest)

    @property
    def experiment_id(self) -> str:
        """Deterministic id over the scientific content of ``config`` and ``manifest``.

        The identity is computed from the manifest's parsed entries rather than the raw
        ``config.eval`` subtree, so it is stable whether the manifest was parsed from
        config or injected via :meth:`from_manifest`.
        """
        assert self.manifest is not None  # set in __post_init__
        resolved = cast("dict[str, object]", OmegaConf.to_container(self.config, resolve=True))
        payload = dict(resolved)
        payload["eval"] = _manifest_identity_payload(self.manifest)
        return compute_experiment_id(payload)

    @property
    def output_dir(self) -> Path:
        """This run's explicit output directory, as read by ``run_evaluation``/reporters.

        Mirrors ``regrex/evaluate.py``'s own resolution (``cfg.output_dir``, defaulting to
        ``"eval_output"``) rather than deriving a new layout, so facade and CLI runs land
        in the same place.
        """
        return Path(self.config.get("output_dir", "eval_output"))

    def save_config(self, path: str | Path) -> Path:
        """Write the resolved config to ``path`` as YAML.

        Returns:
            The path written to; parent directories are created as needed.
        """
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(self.config, destination)
        return destination

    def preview(self) -> BenchmarkPreview:
        """Build a metadata-only preview of this run.

        Only inspects the already-parsed manifest entries and the resolved config; no
        checkpoint is loaded (``regrex.models.load_model`` is never called) and no
        dataset config is instantiated. Model/dataset resolution happens only inside
        :meth:`run`.
        """
        assert self.manifest is not None  # set in __post_init__
        stage1 = self.manifest.stage1_entries
        validated = self.manifest.validated_enhancer_entries
        models = tuple(sorted({entry.model for entry in self.manifest.entries}))
        datasets = tuple(sorted({entry.dataset for entry in stage1}))
        estimated_work = {
            "n_entries": len(self.manifest.entries),
            "n_stage1_entries": len(stage1),
            "n_validated_enhancer_entries": len(validated),
            "n_models": len(models),
            "n_datasets": len(datasets),
        }
        non_serializable = check_serializability({"manifest": self.manifest} if self._injected_manifest else {})
        return BenchmarkPreview(
            experiment_id=self.experiment_id,
            output_dir=self.output_dir,
            non_serializable=non_serializable,
            estimated_work=estimated_work,
            models=models,
            datasets=datasets,
        )

    def run(self) -> EvaluationResults:
        """Run evaluation by delegating entirely to :func:`run_evaluation`.

        All science -- model loading, dataset instantiation, prediction, the existing
        prediction cache, and metrics -- happens inside
        :func:`regrex.evaluation.evaluator.run_evaluation`; this method only records
        timing and writes ``provenance.json`` into :attr:`output_dir`, alongside the
        artifacts ``regrex/evaluate.py`` already writes there.

        Returns:
            The same :class:`~regrex.evaluation.evaluator.EvaluationResults` a direct
            ``run_evaluation(manifest, config)`` call would return.
        """
        assert self.manifest is not None  # set in __post_init__
        experiment_id = self.experiment_id
        output_dir = self.output_dir
        started_at = datetime.now(UTC)

        results = run_evaluation(self.manifest, self.config)

        completed_at = datetime.now(UTC)
        seed = self.config.get("seed")
        device = self.config.get("device")
        provenance = build_provenance(
            cast("dict[str, object]", OmegaConf.to_container(self.config, resolve=True)),
            experiment_id,
            started_at=started_at,
            completed_at=completed_at,
            seed=int(seed) if seed is not None else None,
            device=str(device) if device is not None else None,
        )
        write_provenance(output_dir, provenance)
        return results
