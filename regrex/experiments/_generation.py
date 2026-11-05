"""Public Generation: binds a Model and a sequence container to one sequence-design run.

Composition happens here; execution is ``SequenceGenerator.generate()``, the same
call the CLI makes. There is no second design path and no scientific logic in
this facade: a reviewer traces ``Generation.run()`` into the generator, into
the selected optimizer, and out into ``candidates.csv``.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from secrets import randbits
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

import hydra
import numpy as np
import torch
import yaml
from omegaconf import DictConfig, OmegaConf

from regrex.api._config_context import _capture_config_context
from regrex.api._contracts import _OMITTED, _Omitted
from regrex.api.generation import GenerationResult
from regrex.generating._composition import (
    build_method_params,
    build_target_configs,
    composed_preview,
    generation_config,
    resolve_loss,
    resolve_objective,
    resolve_preset,
    validate_objective_scope,
)
from regrex.generating._method_config import compose_method
from regrex.generating._settings import (
    OFF_TARGET_ALL,
    OFF_TARGET_NONE,
    SETTINGS_KEY,
    _sequence_identity,
    composed_settings,
    oracle_settings,
    oracle_track_names,
    stated_targets,
)
from regrex.generating.objectives import WeightedCompositeObjective
from regrex.utils.global_state import preserved_global_state, preserved_module_state
from regrex.utils.logger import setup_logger

if TYPE_CHECKING:
    from regrex.api.model import Model
    from regrex.data.inputs.base import BaseSequenceData
    from regrex.models.base import BaseModel

logger = setup_logger(__name__)

#: Optimizer keys this API owns, so a caller cannot set the same thing twice
#: under two names and then wonder which one the run used.
_OWNED_METHOD_KEYS = {
    "n_samples": "n_candidates",
    "input_mask": "design_window",
    "trajectory_interval": "trajectory",
    "return_history": None,
}

#: Where ``run()`` writes a design when the caller names no directory.
_DEFAULT_OUTPUT_DIR = "hydraruns/generation"

#: The ``fill/`` preset the CLI's generation config ships. A design shorter than
#: the oracle's input window has to have its flanks filled somehow, and the two
#: entry points should fill them the same way; this one is seeded, so repeating a
#: run repeats its flanks.
_DEFAULT_FILL = "random"


def _fail(message: str, error: type[Exception] = ValueError) -> Any:
    logger.error(message)
    raise error(message)


class Generation:
    """Bind a Model and a starting sequence into one sequence-design run.

    Construction composes and validates the run from explicit arguments and
    builds nothing: no optimization starts, no directory is created, no random
    generator is seeded. Unknown track names, an unknown preset, a design window
    outside the sequence or an edit fraction outside ``(0, 1]`` fail here rather
    than after an hour of optimization.

    Nothing scientific is inherited. A ``generator/`` preset would otherwise
    decide, silently, which tracks compete with the design and how sparsity is
    handled; this API makes the caller state both. Method defaults are resolved
    from ``generator/method/``; they contain only optimizer settings. Named
    ``generation_objective/``, ``loss/`` and ``fill/`` presets use the same
    configuration lookup as the CLI.

    The composed run is a snapshot: later changes to the caller's mappings do
    not change this Generation. The Model is not built, loaded, copied or moved;
    its live module is the oracle the run queries.
    """

    __slots__ = (
        "_config",
        "_context",
        "_declarations",
        "_fill",
        "_index",
        "_method_params",
        "_models",
        "_model_states",
        "_objective",
        "_stated_objective",
        "_live",
        "_replay_components",
        "_output_dir",
        "_implicit_output",
        "_record_fill_context",
        "_sequences",
        "_species",
    )

    def __init__(
        self,
        *,
        model: Model | BaseModel | Sequence[Model | BaseModel],
        sequences: BaseSequenceData,
        on_target: Sequence[str],
        off_target: Sequence[str] | Literal["all", "none"] | _Omitted = _OMITTED,
        objective: str | object | None = None,
        output_dir: str | Path | None = None,
        design_window: tuple[int, int] | None = None,
        max_edit_fraction: float | None = None,
        max_edits: int | None = None,
        n_candidates: int | None = None,
        seed: int | None = None,
        trajectory: int | None = None,
        fill: str | object | None = _DEFAULT_FILL,
        record_fill_context: bool = False,
        species: str | None = None,
        sequence_index: int | None = None,
        method: str = "ledidi",
        max_iter: int | _Omitted = _OMITTED,
        device: str | None | _Omitted = _OMITTED,
        overrides: Sequence[str] = (),
        method_params: Mapping[str, Any] | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
    ) -> None:
        """Compose the run; see the class docstring.

        ``model`` is the oracle, or several oracles whose predictions are
        concatenated. ``sequences`` is the container the design starts from
        (``SequenceData``, ``GenomicData`` or ``VariantData``); one holding
        several sequences needs ``sequence_index``, since a run designs from one.

        ``on_target`` names the tracks the design is *for*. ``off_target`` says
        what competes with it and is **required whenever an objective is set**,
        with no default: ``"all"`` for every other track the oracle predicts,
        ``"none"`` to keep them out of the objective, or an explicit list of
        competing tracks. An explicit list excludes every unlisted output from
        the objective. On-target and off-target names must be disjoint and unique.

        ``objective`` is a ``generation_objective/`` preset name or a live
        objective, and is required: it is what turns the named tracks into the
        targets the engine optimizes. ``design_window`` is the inclusive region that may be
        edited; everything outside it is frozen. ``max_edit_fraction`` caps how
        much of the design may change. For Ledidi, ``n_candidates`` draws that
        many candidates from the fitted distribution; omitted, it returns the
        retained optimization batch. For GrAdaBeam, it limits retained beam
        members. An omitted ``seed`` is allocated at composition and
        recorded in preview/export. An omitted ``output_dir`` allocates a fresh
        run directory; explicit directories may be replaced by subsequent runs. ``trajectory`` captures Ledidi per-position state every
        *n* iterations, which is off by default because it writes one array per
        capture.

        ``fill`` names a ``fill/`` preset (or supplies a ``FillConfig``) for the
        flanks when the design is shorter than the oracle's input window; it
        defaults to the same seeded preset the CLI uses. ``None`` leaves the
        engine's padding in place for full-window designs. Short designs require
        an explicit fill so entropy-based padding cannot undermine recorded identity.
        A supplied fill with no seed inherits the run's recorded seed. ``record_fill_context`` writes
        those flanks into the record, which is what lets
        :meth:`~regrex.api.generation.GenerationResult.predict` replay the
        oracle's exact input rather than draw new flanks under the same strategy.
        It is off by default because the window is the largest thing a run can
        write; it needs a fill that stays fixed for the run, which the default
        preset is.

        ``method`` selects ``"ledidi"`` (default) or ``"gradabeam"``.
        ``max_iter`` bounds the selected optimizer's native iterations; a Ledidi
        step and a GrAdaBeam round are different units of work. ``device`` selects
        execution hardware; null selects automatically at execution. Omitted
        controls use the method's Hydra preset defaults. ``overrides`` applies
        Hydra settings at ``generator.max_iter``, ``generator.device`` or
        ``generator.method_params.*``. Supplying a field both by argument/mapping
        and override is an error. Scientific inputs must use named arguments.

        ``method_params`` also accepts programmatic options or live Python losses:
        for example ``lr`` for Ledidi, or ``beam_size`` and ``max_rollout_len``
        for GrAdaBeam. Ledidi losses may be ``loss/`` preset names; its input
        diagnostics default to the CLI's ``l1`` preset. GrAdaBeam
        requires an objective, a recorded seed and fixed deterministic CNN
        evaluation. It retains up to ``n_candidates`` beam members, so that
        number cannot exceed ``beam_size``. Both methods return the same
        recorded result with ranked losses, edits and scalar loss history.

        ``max_edits`` is an integer substitution cap against the original
        sequence; supply it or ``max_edit_fraction``, never both. Repeatedly
        changing one position counts once; reverting it removes that edit.
        Keys this API already owns are rejected in ``method_params``.

        Raises:
            TypeError: An argument of the wrong kind.
            ValueError: An unknown track or preset name, a window outside the
                design, an invalid edit fraction, or a ``method_params`` key this API owns.
            RuntimeError: A Model that is only a declaration, with no live module.
        """
        from regrex.data.inputs.base import BaseSequenceData

        if isinstance(sequences, str) or not isinstance(sequences, BaseSequenceData):
            _fail(
                "sequences must be a sequence container (SequenceData, GenomicData or VariantData), got "
                f"{type(sequences).__name__}. Build one with "
                "SequenceData.from_model(['ACGT...'], model=model.module).",
                TypeError,
            )

        context = _capture_config_context(config_dirs)
        # Kept, not re-captured at export: a job exported later has to name the
        # directories this run's presets came from, not whatever is current then.
        self._context = context
        supplied = _as_sequence(model)
        self._models = [_as_module(entry) for entry in supplied]
        from regrex.api.model import Model as PublicModel

        self._model_states = [entry._state if isinstance(entry, PublicModel) else None for entry in supplied]
        # Keep what each supplied Model declares. Unwrapping straight to the live
        # module threw away the checkpoint reference, which is both the provenance
        # a reader can act on and the only thing an export could point at.
        self._declarations = [_declaration_of(entry) for entry in supplied]
        self._sequences = sequences
        self._species = species
        self._index = _resolve_index(sequences, sequence_index)
        self._implicit_output = output_dir is None
        self._output_dir = Path(output_dir) if output_dir is not None else Path(_DEFAULT_OUTPUT_DIR) / uuid4().hex
        seed = randbits(32) if seed is None else seed
        self._objective = _checked_objective(resolve_objective(objective, context=context))
        # What the caller stated, kept as stated: a preset name, or the live objective
        # itself. Re-reading it from the recorded settings instead handed a *description*
        # of the objective back to the describer, which named it builtins.dict and gave
        # two runs with different losses one identity.
        self._stated_objective = objective if isinstance(objective, str) else self._objective
        # What a file cannot carry. Each of these is a preset name on the way in or a
        # live object the caller built; only the name survives a round trip, so an
        # export that dropped the object would describe a different experiment.
        self._replay_components: dict[str, Any] = {}
        self._live = {
            name for name, value in (("objective", objective),) if value is not None and not isinstance(value, str)
        }
        from regrex.utils.fill_strategies import FillConfig

        resolved_fill = resolve_preset("fill", fill, context=context) if isinstance(fill, str) else fill
        if isinstance(resolved_fill, FillConfig):
            # Snapshot mutable settings and store a reopenable genome path.
            kwargs = dict(resolved_fill.strategy_kwargs)
            genome = kwargs.pop("genome", None)
            kwargs = deepcopy(kwargs)
            if genome is not None:
                kwargs["genome"] = str(Path(genome.filename).resolve()) if hasattr(genome, "filename") else genome
            resolved_fill = replace(
                resolved_fill, strategy_kwargs=kwargs, seed=seed if resolved_fill.seed is None else resolved_fill.seed
            )
        if resolved_fill is None and any(sequences.input_length < module.input_length for module in self._models):
            _fail("fill=None is not reproducible for a short design. Supply a seeded FillConfig or a fill preset.")
        self._fill = resolved_fill
        # Not part of the composed config, so it stays out of the run identity: a
        # design is the same design whether or not its flanks were written down.
        self._record_fill_context = bool(record_fill_context)

        oracle_tracks = [oracle_track_names(module, species) for module in self._models]
        scope = _required_off_target(off_target, objective=self._objective)
        target_configs = build_target_configs(
            on_target=on_target,
            off_target=scope,
            oracle_tracks=oracle_tracks,
            species=species,
            fill=self._fill,
        )

        validate_objective_scope(self._objective, target_configs, oracle_tracks)

        configured = compose_method(
            method,
            max_iter=max_iter,
            device=device,
            parameters=_checked_method_params(method_params),
            overrides=overrides,
            owned_parameters=_OWNED_METHOD_KEYS,
            context=context,
        )
        extra = dict(configured["method_params"])
        named_losses = {name: extra.pop(name, None) for name in ("input_loss", "output_loss")}
        if method == "ledidi" and named_losses["input_loss"] is None:
            named_losses["input_loss"] = "l1"
        self._live |= {
            f"method_params[{name!r}]"
            for name, value in named_losses.items()
            if value is not None and not isinstance(value, (str, Mapping))
        }
        self._replay_components.update(
            {name: deepcopy(value) for name, value in named_losses.items() if isinstance(value, Mapping)}
        )
        self._method_params = build_method_params(
            method=method,
            design_window=design_window,
            design_length=sequences.input_length,
            n_candidates=_checked_candidates(n_candidates),
            trajectory=trajectory,
            input_loss=(
                hydra.utils.instantiate(named_losses["input_loss"])
                if isinstance(named_losses["input_loss"], Mapping)
                else resolve_loss(named_losses["input_loss"], context=context)
            ),
            output_loss=(
                hydra.utils.instantiate(named_losses["output_loss"])
                if isinstance(named_losses["output_loss"], Mapping)
                else resolve_loss(named_losses["output_loss"], context=context)
            ),
            extra=extra,
        )

        self._config = generation_config(
            method=method,
            max_iter=configured["max_iter"],
            device=configured["device"],
            max_edits=max_edits,
            target_configs=target_configs,
            method_params=self._method_params,
            objective=objective if isinstance(objective, str) else None,
            stated={
                **{name: value for name, value in named_losses.items() if isinstance(value, str)},
                "fill": fill if isinstance(fill, str) else None,
                "design_window": list(design_window) if design_window is not None else None,
            },
            on_target=on_target,
            off_target=scope,
            seed=seed,
            output_dir=str(self._output_dir),
            max_edit_fraction=_checked_edit_fraction(max_edit_fraction),
            model_context=composed_settings(
                method=method,
                models=self._models,
                target_configs=target_configs,
                objective=self._stated_objective,
                resolved_objective=self._objective,
                declarations=self._declarations,
                sequences=sequences,
                index=self._index,
            ),
        )

        self._config["record_fill_context"] = self._record_fill_context
        self._config["hydra"] = {"searchpath": self._context.searchpath()}

    # ----------------------------------------------------------------- #
    # Describing the run
    # ----------------------------------------------------------------- #

    def preview(self) -> DictConfig:
        """Return the composed run as a read-only config; nothing is built or written.

        This is the same document ``run()`` records as ``generation.yaml``, so
        what a preview shows is what the run will say it was. Live objects (a
        resolved objective, a loss module) appear as the descriptor the record
        stores for them, never as a memory address.
        """
        return composed_preview(self._config)

    def to_yaml(self, path: str | Path) -> Path:
        """Write this run as CLI generation YAML; fail naming every input YAML cannot replay.

        The file is the CLI's primary config, and designs the same sequence again in
        a fresh process::

            python regrex/generate.py --config-dir <dir> --config-name <name>

        It names the objective, the losses and a named fill in ``defaults`` so they
        compose from the same ``conf/`` groups the Python call used, records the
        caller's config directories in ``hydra.searchpath``, and writes the oracle,
        the starting sequence and optimizer settings inline. :meth:`from_yaml`
        reads it back, so the same file replays either way.

        A borrowed live module, a live objective or loss, and a tensor-valued Ledidi
        setting have nothing a file can name; each is refused rather than written,
        because a file that composed a *different* experiment and said nothing is
        worse than one that refuses.

        Raises:
            ValueError: Something this run was composed from cannot be replayed from
                a file; the message names all of them.
        """
        blockers = self._export_blockers()
        if blockers:
            _fail(
                "This Generation cannot be exported as a replayable CLI job:\n"
                + "\n".join(f"  - {blocker}" for blocker in blockers)
            )

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(OmegaConf.create(self._cli_document()), destination, resolve=False)
        logger.info(f"Wrote a replayable generation job to {destination}")
        return destination

    def _export_blockers(self) -> list[str]:
        """Every reason this run cannot be composed again from a file alone."""
        blockers = [
            f"{name} was given as a live object, which has no name a file can keep; pass it as a "
            f"preset name to export this run, or keep this Generation and call run() on it."
            for name in sorted(self._live)
        ]
        for index, declaration in enumerate(self._declarations):
            if declaration is None:
                blockers.append(
                    f"oracle {index} ({type(self._models[index]).__name__}) borrows a live module, which no "
                    "config rebuilds: its weights are not in the file, and an architecture rebuilt without "
                    "them is a different oracle. Save it as a checkpoint and pass "
                    "regrex.Model.from_checkpoint(...)."
                )
        for index, state in enumerate(self._model_states):
            if state is not None and self._declarations[index] is not None:
                if state.origin != "checkpoint":
                    blockers.append(
                        f"oracle {index} uses a model declaration/adaptations that checkpoint-only export cannot reproduce. Save the adapted model and use Model.from_checkpoint(...)."
                    )
                replay = state.replay()
                if replay.recipe is None:
                    blockers.append(f"oracle {index} cannot replay its current weights: {replay.reason}")
        for name, value in sorted(self._method_params.items()):
            if isinstance(value, torch.Tensor) or isinstance(value, np.ndarray):
                blockers.append(
                    f"method_params[{name!r}] is a {type(value).__name__}, which a config records as a digest of "
                    "its contents rather than its values; a replay would read that digest back as a string."
                )
        return blockers

    def _cli_document(self) -> dict[str, Any]:
        """This run in the layout ``regrex/generate.py`` composes."""
        stated = dict(self._config.get("stated") or {})
        defaults: list[Any] = []
        if isinstance(self._stated_objective, str):
            defaults.append({"generation_objective@generator.generation_objective": self._stated_objective})
        for name in ("input_loss", "output_loss"):
            if isinstance(stated.get(name), str):
                defaults.append({f"loss@generator.method_params.{name}": stated[name]})
        if isinstance(stated.get("fill"), str):
            defaults.append({"fill": stated["fill"]})
        defaults.append("_self_")

        method_params = {
            name: value
            for name, value in self._method_params.items()
            if name not in ("input_loss", "output_loss") or not isinstance(stated.get(name), str)
        }
        generator: dict[str, Any] = {
            "_target_": "regrex.generating.generator.SequenceGenerator",
            "method": self._config["method"],
            "max_iter": self._config["max_iter"],
            "device": self._config["device"],
            "max_edits": self._config["max_edits"],
            "target_configs": [_as_config(dict(config)) for config in self._config["target_configs"]],
            "method_params": _as_config(method_params),
            "hard_edit_budget_fraction": self._config["hard_edit_budget_fraction"],
            "record_fill_context": self._record_fill_context,
            "output_path": "${hydra:runtime.output_dir}/generated_sequences",
        }
        for name, recipe in self._replay_components.items():
            if name == "objective":
                generator["generation_objective"] = deepcopy(recipe)
            else:
                generator["method_params"][name] = deepcopy(recipe)
        models = [
            _oracle_config(declaration, module)
            for declaration, module in zip(self._declarations, self._models, strict=True)
        ]
        if len(models) > 1:
            generator["models"] = models

        document: dict[str, Any] = {
            "defaults": defaults,
            "hydra": {
                "searchpath": self._context.searchpath(),
                "run": {"dir": str(self._output_dir / "replay")},
                "job": {"chdir": False},
            },
            "seed": self._config["seed"],
            "name": self._output_dir.name,
            # The CLI's default logger would start a W&B run for a replay nobody asked to log.
            "logger": None,
            "data": {
                "_target_": "regrex.data.inputs.sequences.SequenceDataProvider",
                "source_selection": dict(self._config[SETTINGS_KEY]["input"]),
                "seq_data": {
                    "_target_": "regrex.data.inputs.sequence_data.SequenceData.from_integer_encoded",
                    "integer_encoded": {
                        "_target_": "torch.tensor",
                        "data": self._sequences.integer_encoded[self._index : self._index + 1].tolist(),
                    },
                    "content_mask": {
                        "_target_": "torch.tensor",
                        "data": self._sequences.content_mask[self._index : self._index + 1].tolist(),
                    },
                    "input_length": self._sequences.input_length,
                    "bin_size": self._sequences.bin_size,
                },
            },
            "generator": generator,
        }
        if len(models) == 1:
            document["model"] = models[0]
        if not isinstance(stated.get("fill"), str) and self._fill is not None:
            document["fill"] = _as_config(self._fill)
        return document

    @classmethod
    def from_yaml(
        cls,
        path: str | Path,
        *,
        model: Model | BaseModel | Sequence[Model | BaseModel],
        sequences: BaseSequenceData,
        output_dir: str | Path | None = None,
        config_dirs: Sequence[str | Path] | _Omitted = _OMITTED,
    ) -> Generation:
        """Compose the run a settings file describes, against a supplied oracle and start.

        The oracle and the starting sequence are not in the file, so both are
        required: a file cannot carry a live module, and silently rebuilding one
        from a name would not be the same oracle. ``output_dir`` defaults to
        a fresh directory, so replay preserves the source run.

        Reads the file written by :meth:`to_yaml` or the ``generation.yaml`` a
        run records.

        Raises:
            ValueError: The file holds no generation settings.
        """
        document = yaml.safe_load(Path(path).read_text())
        if isinstance(document, Mapping) and "config" in document and "run_id" in document:
            document = document["config"]  # a recorded run, which nests its settings
        if not isinstance(document, Mapping):
            _fail(f"{path} does not hold generation settings.")

        if config_dirs is _OMITTED:
            paths = document.get("hydra", {}).get("searchpath", [])
            config_dirs = [str(item)[7:] for item in paths if str(item).startswith("file://")] or _OMITTED

        # A CLI job — exported by to_yaml, or recorded by a CLI run — keeps the
        # generator's own settings under `generator`, where the Python API keeps
        # them at the top. Both say the same things in the same words below it.
        nested = document.get("generator")
        source: Mapping[str, Any] = nested if isinstance(nested, Mapping) else document
        targets = source.get("target_configs") or [{}]
        if isinstance(targets, Mapping):
            targets = [targets]
        # An unrun CLI job has no settings block: the run composes one. What the
        # block would have said is in the job itself, said the CLI's way.
        settings = document.get(SETTINGS_KEY) or _settings_of_a_job(document, targets)
        executed = "method_params" in settings
        chosen = _job_defaults(document)
        declared_packages = {key.partition("@")[2] for key in chosen}
        recorded_input = settings.get("input", {})
        sequence_index = _resolve_index(
            sequences,
            0 if len(sequences) == 1 else (recorded_input.get("source_selection") or recorded_input).get("index"),
        )
        separate_initialization = recorded_input.get("separate_initialization") if executed else None
        if separate_initialization is None:
            # Older direct records retain initializer metadata; CLI jobs/records
            # retain the provider declaration, possibly through a defaults group.
            separate_initialization = (
                source.get("initialization_sequence_provider") is not None
                or source.get("initialization_sequence_metadata") is not None
                or "generator.initialization_sequence_provider" in declared_packages
            )
            if executed and not separate_initialization:
                _validate_legacy_initialization(recorded_input, sequences, sequence_index)
        if separate_initialization:
            _fail(
                "This configuration uses initialization_sequence_provider, which Generation cannot represent. "
                "Replay the staged design through the CLI."
            )
        loss_balance = settings.get("loss_balance") if executed else source.get("loss_balance")
        if loss_balance is not None or (not executed and "generator.loss_balance" in declared_packages):
            _fail("This configuration uses loss_balance, which Generation cannot represent. Replay it through the CLI.")
        numeric_targets = (
            settings.get("track_targets", []) if executed else [config.get("track_targets") for config in targets]
        )
        if any(numeric_targets):
            _fail(
                "This job uses explicit track/value targets. Replay it with the CLI; Generation requires an on/off-target objective."
            )
        from regrex.generating._composition import validate_replay_queries

        first_query = (settings.get("oracles") or [{"settings": oracle_settings(targets[0])}])[0].get("settings", {})
        on_target = validate_replay_queries(
            settings,
            targets,
            oracle_tracks=[
                oracle_track_names(_as_module(entry), first_query.get("species")) for entry in _as_sequence(model)
            ],
        )
        recorded = dict((settings if executed else source).get("method_params") or {})
        if recorded.get("initial_weights") is not None:
            _fail(
                "Recorded initial_weights cannot be replayed without their tensor type and values. Pass the tensor to Generation directly."
            )
        stated = dict(document.get("stated") or {})
        # Composed values that cannot be read back: the losses became live modules
        # the record stores as descriptors, and the window became its complement.
        # `stated` carries what the caller said, so those come from there.
        method_params = {key: value for key, value in recorded.items() if key not in _OWNED_METHOD_KEYS}
        for name in ("input_loss", "output_loss"):
            written = method_params.pop(name, None)
            named = chosen.get(f"loss@generator.method_params.{name}")
            if executed:
                if written is not None:
                    method_params[name] = written
            elif name in stated:
                method_params[name] = stated[name]
            elif named is not None:
                method_params[name] = named
            elif written is not None:
                method_params[name] = written
        objective_recipe = None
        objective = settings.get("objective")
        if executed and isinstance(objective, Mapping):
            objective_recipe = _executed_module_recipe(objective, path)
            objective = _replayable_setting("generation_objective", objective_recipe, path)
            # The engine prepares this derived loss against the replay's baseline.
            prepared_loss = method_params.pop("output_loss", None)
            if isinstance(prepared_loss, Mapping) and prepared_loss.get("state"):
                _fail(f"{path} records objective weights as digests; supply the original objective explicitly.")
        elif not isinstance(objective, str) and isinstance(source.get("generation_objective"), Mapping):
            objective_recipe = deepcopy(source["generation_objective"])
            objective = _replayable_setting("generation_objective", objective_recipe, path)
        else:
            objective = _replayable_objective(objective, path)
        if executed:
            for name in ("input_loss", "output_loss"):
                if isinstance(method_params.get(name), Mapping):
                    method_params[name] = _executed_module_recipe(method_params[name], path)
        loss_recipes = {
            name: deepcopy(value)
            for name, value in method_params.items()
            if name in ("input_loss", "output_loss") and isinstance(value, Mapping) and "_target_" in value
        }
        method_params = {
            name: _replayable_setting(f"method_params[{name!r}]", value, path) for name, value in method_params.items()
        }
        window = None if executed else stated.get("design_window")
        if window is None:
            # A CLI job states the window as the positions it froze, which is what
            # the engine takes. Reading only `stated` dropped it, and the replay
            # designed the whole sequence where the run had designed a window.
            window = _window_from_frozen(recorded.get("input_mask"), sequences.input_length)

        replay = cls(
            model=model,
            sequences=sequences,
            sequence_index=sequence_index,
            on_target=on_target,
            # Absent from the record means the run stated none, not that "all" is safe.
            off_target=settings.get("off_target", _OMITTED),
            objective=objective,
            output_dir=output_dir,
            config_dirs=config_dirs,
            record_fill_context=source.get("record_fill_context", document.get("record_fill_context", False)),
            design_window=None if window is None else tuple(window),
            max_edit_fraction=(settings if executed else source).get(
                "hard_edit_budget_fraction", document.get("hard_edit_budget_fraction")
            ),
            method=settings.get("method", source.get("method", "ledidi")),
            max_iter=(settings if executed else source).get("max_iter", _OMITTED),
            device=(settings if executed else source).get("device", _OMITTED),
            max_edits=(settings if executed else source).get("max_edits"),
            n_candidates=recorded.get("n_samples"),
            seed=settings.get("randomness", {}).get("seed") if executed else document.get("seed"),
            trajectory=recorded.get("trajectory_interval"),
            fill=_recorded_fill(settings) or _stated_fill(stated, chosen),
            species=first_query.get("species"),
            method_params=method_params,
        )
        # Only declarations validated and instantiated above may be re-exported.
        # Arbitrary caller-supplied live objects remain non-exportable.
        for name, recipe in loss_recipes.items():
            replay._replay_components[name] = recipe
            replay._config["method_params"][name] = deepcopy(recipe)
            replay._live.discard(f"method_params[{name!r}]")
        if objective_recipe is not None:
            replay._replay_components["objective"] = deepcopy(objective_recipe)
            replay._config["generation_objective"] = deepcopy(objective_recipe)
            replay._live.discard("objective")
        return replay

    # ----------------------------------------------------------------- #
    # Running it
    # ----------------------------------------------------------------- #

    def run(self) -> GenerationResult:
        """Design the sequences and return the run as it was recorded.

        Runs the CLI's own core (``SequenceGenerator.generate()``) and then reads
        the record back from ``output_dir``, so the returned result is the one a
        later ``GenerationResult.open`` gives: the API cannot report a candidate
        the run did not durably write.

        A ``seed`` is applied to the global generators before optimization, since
        drawing candidates consumes the global torch RNG.

        Raises:
            ValueError: The oracle, the objective or the constraints do not fit
                the starting sequence; the engine raises with its own detail.
        """
        if self._implicit_output and self._output_dir.exists():
            self._output_dir = Path(_DEFAULT_OUTPUT_DIR) / uuid4().hex
            self._config["output_path"] = str(self._output_dir)
        self._refresh_model_context()

        # Seeding is process-wide: without this, designing inside a notebook
        # reseeds the Python, NumPy and Torch streams the next cell draws from, and
        # the run that changed them is nowhere in sight when that result shifts.
        # Entered before the engine is imported, as Training does, because importing
        # Lightning reseeds Python's generator by itself.
        with preserved_global_state(), preserved_module_state(self._models):
            seed = self._config.get("seed")
            if seed is not None:
                from lightning.pytorch import seed_everything

                seed_everything(seed, workers=True)
            return self._design()

    def _design(self) -> GenerationResult:
        """Build the engine and run it, with the caller's state already protected."""
        from regrex.data.inputs.sequences import SequenceDataProvider
        from regrex.generating.generator import SequenceGenerator

        # The oracle belongs to the caller. Design freezes it — the generator's own
        # constructor is already one of the places that does — and a Model left in
        # eval with no gradients cannot be trained afterwards, with nothing in the
        # later failure pointing back at the design that caused it.
        generator = SequenceGenerator(
            models=self._models,
            sequence_provider=SequenceDataProvider(self._sequences, index=self._index),
            target_configs=[dict(config) for config in self._config["target_configs"]],
            method=self._config["method"],
            max_iter=self._config["max_iter"],
            device=self._config["device"],
            method_params=dict(self._method_params),
            max_edits=self._config["max_edits"],
            output_path=str(self._output_dir),
            generation_objective=self._objective,
            hard_edit_budget_fraction=self._config["hard_edit_budget_fraction"],
            record_fill_context=self._record_fill_context,
            seed=self._config["seed"],
        )
        generator.run_config = self._config
        generator.generate()
        return GenerationResult.open(self._output_dir)

    def _refresh_model_context(self) -> None:
        """Re-read the borrowed oracles immediately before they run.

        The caller keeps their model between constructing a ``Generation`` and
        running it, and anything they do to it in between — load a checkpoint,
        fine-tune a layer — is what the run will actually use. Fingerprinting only
        at construction recorded the model that *was* there, so the record named
        one oracle while the design was made by another.
        """
        refreshed = composed_settings(
            method=self._config["method"],
            models=self._models,
            target_configs=self._config.get("target_configs", []),
            objective=self._stated_objective,
            resolved_objective=self._objective,
            declarations=self._declarations,
            sequences=self._sequences,
            index=self._index,
        )
        if refreshed == self._config.get(SETTINGS_KEY):
            return
        # The run id is digested from this config when the record is written, so
        # correcting the settings here is enough to give the run its own identity.
        logger.info("The oracle changed since this Generation was composed; recording the model that ran.")
        self._config[SETTINGS_KEY] = refreshed


def _as_sequence(model: Any) -> list[Any]:
    """Treat one model and several models the same way, without splitting a module."""
    if isinstance(model, (list, tuple)):
        return list(model)
    return [model]


def _as_config(value: Any) -> Any:
    """Describe *value* so Hydra rebuilds it, rather than describing what it is.

    A dataclass the caller built — a ``FillConfig``, say — has no preset name, but
    it does have a constructor and fields, so a config can name both. Anything the
    record would turn into a descriptor string instead is refused before this, by
    :meth:`Generation._export_blockers`.
    """
    from dataclasses import fields, is_dataclass

    if isinstance(value, Mapping):
        return {str(key): _as_config(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "_target_": f"{type(value).__module__}.{type(value).__qualname__}",
            **{field.name: _as_config(getattr(value, field.name)) for field in fields(value)},
        }
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return [_as_config(item) for item in value]
    return value


def _oracle_config(declaration: Mapping[str, Any] | None, module: BaseModel) -> dict[str, Any]:
    """The ``model`` config that loads one oracle's own weights back.

    The architecture is read from the checkpoint, so one target serves every model
    class; rebuilding the architecture from a config instead would give the right
    shape and the wrong weights, which is a different oracle.
    """
    from regrex.generating._record import structure_fingerprint
    from regrex.models._model_state import state_fingerprint

    record = dict(declaration or {})
    return {
        "_target_": "regrex.models.model_factory.load_oracle_from_checkpoint",
        "reference": str(record.get("reference")),
        "checkpoint_source": record.get("checkpoint_source") or "auto",
        "expected_weights": state_fingerprint(module),
        "expected_structure": structure_fingerprint(module),
    }


def _declaration_of(entry: Any) -> dict[str, Any] | None:
    """What a supplied ``regrex.Model`` says about where its weights came from.

    ``None`` for a bare module, which declares nothing: it is a live object the
    caller assembled, and inventing provenance for it would be worse than saying
    there is none.
    """
    from regrex.api.model import Model as PublicModel

    if not isinstance(entry, PublicModel):
        return None
    try:
        config = entry.config
    except ValueError:
        return None  # a borrowed from_module Model has no config to record
    checkpoint = config.get("checkpoint")
    return dict(checkpoint) if isinstance(checkpoint, Mapping) else None


def _as_module(entry: Any) -> BaseModel:
    """Return the live module behind a ``regrex.Model``, or the module itself."""
    from regrex.api.model import Model as PublicModel

    if isinstance(entry, PublicModel):
        return entry.module
    if not hasattr(entry, "predict_on_design"):
        _fail(
            f"model must be a regrex.Model or a BaseModel oracle, got {type(entry).__name__}: "
            "generation queries it with predict_on_design.",
            TypeError,
        )
    return entry


def _resolve_index(sequences: BaseSequenceData, sequence_index: int | None) -> int:
    """Pick the single sequence to design from, refusing to guess among several."""
    from regrex.data.inputs.sequences import resolve_sequence_index

    return resolve_sequence_index(len(sequences), sequence_index, label="sequence_index")


def _validate_legacy_initialization(recorded: Mapping[str, Any], sequences: BaseSequenceData, index: int) -> None:
    """Disambiguate old container/tensor digests using the supplied reference row."""
    reference, initialization = recorded.get("reference"), recorded.get("initialization")
    if initialization is None or initialization == reference:
        return
    # Ordinary runs also have unequal digests: their reference used integer
    # encoding while initialization used a channels-first one-hot tensor.
    reference_identity = _sequence_identity(sequences, index)["sequence"]
    tensor_identity = _sequence_identity(sequences[index].one_hot.permute(0, 2, 1), 0)["sequence"]
    if reference not in (reference_identity, tensor_identity):
        _fail(
            "This older record cannot establish whether initialization_sequence_provider was used with a replacement "
            "reference. Supply the original selected sequence or replay through the CLI."
        )
    if initialization != tensor_identity:
        _fail(
            "This older record used a different initialization_sequence_provider, which Generation cannot represent. "
            "Replay the staged design through the CLI."
        )


def _required_off_target(
    off_target: Sequence[str] | str | _Omitted,
    *,
    objective: object,
) -> Sequence[str] | str:
    """Return the stated off-target scope, refusing to choose one for the caller.

    An objective scores a design against what competes with it, so the scope
    decides the science. Defaulting it would silently penalise every other track
    the oracle predicts.

    Raises:
        ValueError: No scope was given.
    """
    if not isinstance(off_target, _Omitted):
        return off_target
    if objective is None:
        return OFF_TARGET_NONE
    _fail(
        "off_target is required when an objective is set: it decides what the design is scored "
        f"against. Pass {OFF_TARGET_ALL!r} for every other oracle track, {OFF_TARGET_NONE!r} to keep "
        "them out of the objective, or the full list of competing tracks."
    )
    raise AssertionError("unreachable")  # pragma: no cover - _fail always raises


def _window_from_frozen(frozen: Any, design_length: int) -> tuple[int, int] | None:
    """Recover the design window a run froze everything outside of.

    ``design_window`` and ``input_mask`` are the same statement from either end, and
    only one of them survives into a CLI job. All-editable masks become ``None``;
    masks with no editable positions or several editable stretches are refused
    because the public constructor cannot represent them as one window.
    """
    if frozen is None:
        return None
    from regrex.generating.generator import SequenceGenerator

    positions = set(SequenceGenerator._resolve_input_mask(frozen))
    if any(index < 0 or index >= design_length for index in positions):
        _fail("Recorded input_mask contains positions outside the supplied sequence.")
    free = sorted(set(range(design_length)) - positions)
    if len(free) == design_length:
        return None
    if not free or free != list(range(free[0], free[-1] + 1)):
        _fail("Recorded input_mask cannot be represented by one design_window. Replay this job through the CLI.")
    return free[0], free[-1]


def _stated_fill(stated: Mapping[str, Any], chosen: Mapping[str, str]) -> Any:
    """The fill preset the caller named, from a settings file or a CLI job's defaults."""
    return stated.get("fill") or chosen.get("fill")


def _job_defaults(document: Mapping[str, Any]) -> dict[str, str]:
    """The preset each group is set to in a CLI job's ``defaults`` list.

    A job names its objective, its losses and its fill there rather than writing
    them out, because that is how they compose from ``conf/``. Reading only the
    nodes therefore found no loss at all and replayed the run without one.
    """
    chosen: dict[str, str] = {}
    for entry in document.get("defaults") or []:
        if isinstance(entry, Mapping):
            chosen.update({str(key): value for key, value in entry.items() if isinstance(value, str)})
    return chosen


def _settings_of_a_job(document: Mapping[str, Any], targets: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Read a CLI job the way a run record's settings block would describe it.

    The block is written when a run executes, so a job that has not run yet has
    none. It does say all the same things — what it designs for, what competes,
    which objective ranks it, how the oracle is queried — in the CLI's own words.
    """
    names, off_target = stated_targets(targets)
    chosen = _job_defaults(document)
    objective = next(
        (value for key, value in chosen.items() if key.startswith("generation_objective")),
        None,
    )
    return {
        "input": {"source_selection": document.get("data", {}).get("source_selection", {})},
        "on_target": names,
        "off_target": off_target,
        "objective": objective,
        "oracles": [{"settings": oracle_settings(config)} for config in targets],
    }


def _recorded_fill(settings: Mapping[str, Any]) -> Any:
    """Rebuild the fill a recorded run resolved, from the settings block.

    A fill the caller built has no preset name to write down, but it is recorded
    field by field because those fields decide the numbers — so a settings file can
    carry it after all, and composing from one keeps the flanks the run had.
    """
    oracles = settings.get("oracles") or []
    recorded = oracles[0].get("settings", {}).get("fill") if oracles else None
    if not isinstance(recorded, Mapping):
        return None
    from regrex.utils.fill_strategies import FillConfig

    return FillConfig(**{str(key): value for key, value in recorded.items() if key != "_target_"})


def _replayable_setting(label: str, value: Any, path: str | Path) -> Any:
    """Return a recorded Ledidi setting as the value it was, or refuse to invent one.

    A record describes what it cannot store: a live loss module becomes a type
    descriptor and a tensor becomes a digest of its contents. Reading either back as
    the string it is spelled with handed Ledidi a name where it expected a module or
    a tensor, so the replay ran under settings the original run never used.
    """
    if isinstance(value, Mapping) and "_target_" in value:
        import hydra

        if "state" in value:
            _fail(
                f"{path} records {label} as a module carrying weights, which the record stores as digests "
                "rather than values; rebuilding it from the file would give the same class with different "
                "numbers. Pass it to Generation(...) yourself."
            )
        return hydra.utils.instantiate(OmegaConf.create(dict(value)))
    if isinstance(value, str) and value.startswith("<") and value.endswith(">"):
        _fail(
            f"{path} records {label} as {value}, which describes what the setting was rather than "
            "holding it: the run was given a live object or a tensor there, and a file cannot carry "
            "one. Pass it to Generation(...) yourself, or re-run the design with a preset name."
        )
    return value


def _executed_module_recipe(descriptor: Mapping[str, Any], path: str | Path) -> dict[str, Any]:
    """Rebuild constructor settings only when they reproduce the executed module.

    Module descriptors also contain derived attributes (such as component names)
    and ModuleList children. They are evidence, not Hydra constructor recipes.
    Verifying the reconstructed structure prevents silently dropping semantics.
    """
    import hydra

    from regrex.generating._record import module_structure

    def recipe(value: Any) -> Any:
        if not isinstance(value, Mapping) or "_target_" not in value:
            return value
        if "state" in value:
            _fail(f"{path} records module weights as digests; supply the original module explicitly.")
        cls = hydra.utils.get_class(value["_target_"])
        if cls is torch.nn.ModuleList:
            return [recipe(value[str(index)]) for index in range(len(value) - 1)]
        parameters = inspect.signature(cls).parameters
        return {
            "_target_": value["_target_"],
            **{key: recipe(item) for key, item in value.items() if key in parameters and key != "self"},
        }

    config = recipe(descriptor)
    rebuilt = _replayable_setting("executed module", config, path)
    if not isinstance(rebuilt, torch.nn.Module) or module_structure(rebuilt) != dict(descriptor):
        _fail(
            f"{path} cannot reconstruct the executed module from its recorded constructor settings; supply it explicitly."
        )
    return config


def _replayable_objective(recorded: Any, path: str | Path) -> str | None:
    """Return the objective preset a settings file names, refusing a described one.

    A run composed with a live objective records what that objective computes, not
    a name that could rebuild it. Composing from such a file used to drop it
    silently, producing a run scored by nothing at all.

    Raises:
        ValueError: The file describes a live objective instead of naming a preset.
    """
    if recorded is None or isinstance(recorded, str):
        return recorded
    _fail(
        f"{path} records an objective that was given as a live object, so this file cannot compose "
        "the run it came from. Re-run the design with a generation_objective/ preset name, or build "
        "the objective yourself and pass it to Generation(...)."
    )
    raise AssertionError("unreachable")  # pragma: no cover - _fail always raises


def _checked_objective(objective: object) -> WeightedCompositeObjective:
    """Confirm a supplied objective is one the generator can actually score with.

    A preset resolves to the right type; a live object comes from the caller, and
    failing here says so plainly rather than deep inside the optimization.

    An objective is required. The engine needs one to turn named tracks into
    targets, so omitting it was accepted at construction and then failed in the
    middle of the run with ``target_names requires generation_objective`` — a
    message about an argument this API never asks for.
    """
    if objective is None:
        _fail(
            "objective is required: it is what scores a design against what competes with it. Pass a "
            "generation_objective/ preset name, such as 'composite_specificity', or a "
            "WeightedCompositeObjective."
        )
    if isinstance(objective, WeightedCompositeObjective):
        return objective
    _fail(
        f"objective must be a generation_objective/ preset name or a WeightedCompositeObjective, "
        f"got {type(objective).__name__}.",
        TypeError,
    )
    raise AssertionError("unreachable")  # pragma: no cover - _fail always raises


def _checked_candidates(n_candidates: int | None) -> int | None:
    if n_candidates is None:
        return None
    if isinstance(n_candidates, bool) or not isinstance(n_candidates, int) or n_candidates <= 0:
        _fail(f"n_candidates must be a positive integer or None, got {n_candidates!r}.")
    return n_candidates


def _checked_edit_fraction(max_edit_fraction: float | None) -> float | None:
    if max_edit_fraction is None:
        return None
    from regrex.generating.edit_policy import validate_edit_fraction

    return validate_edit_fraction(max_edit_fraction, "max_edit_fraction")


def _checked_method_params(method_params: Mapping[str, Any] | None) -> dict[str, Any]:
    """Copy method parameters through, rejecting keys this API already owns under another name."""
    if method_params is None:
        return {}
    supplied: Any = (
        OmegaConf.to_container(method_params, resolve=True) if isinstance(method_params, DictConfig) else method_params
    )
    if not isinstance(supplied, Mapping):
        _fail(f"method_params must be a mapping of optimizer parameters, got {type(supplied).__name__}.", TypeError)

    extra = {name: _snapshot(value) for name, value in supplied.items()}
    for owned, argument in _OWNED_METHOD_KEYS.items():
        if owned in extra:
            instead = f"Use {argument} instead." if argument else "It is always on, so the run keeps its history."
            _fail(f"method_params[{owned!r}] is set by this API. {instead}")
    return extra


def _snapshot(value: Any) -> Any:
    """Copy array data the caller keeps a reference to.

    ``preview()`` says what the run will do, and these settings decide it. A tensor
    passed as ``initial_weights`` stayed the caller's object, so editing it after
    construction silently changed what an already-composed Generation would run —
    and what its preview had already reported. Live collaborators the API is
    documented to borrow, the oracle above all, are deliberately not copied.
    """
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    return value
