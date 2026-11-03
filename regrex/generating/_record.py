"""Durable record of a generation run: what was designed, and under what settings.

A run writes three machine-readable files beside the existing FASTA report:

``generation.yaml``
    The run's settings, plus its identity and any W&B pointer. YAML because the
    configuration already lives in YAML everywhere else in RegRex.
``candidates.csv``
    One row per designed candidate, at full precision. CSV because per-row task
    output is already CSV across evaluation and the inference tasks, and because
    it opens in any editor without this module.
``loss_history.csv``
    Per-iteration scalar losses. Always written, so the optimization is still
    readable after reopening a run; the opt-in ``optimization_trajectory.npz``
    holds the much larger per-position arrays.

``sequences.fasta`` stays the human-facing report and is not replaced.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from functools import partial
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NoReturn
from uuid import uuid4

import numpy as np
import pandas as pd
import torch
import yaml
from omegaconf import DictConfig, ListConfig, OmegaConf

from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_seq, one_hot_to_indices

logger = setup_logger(__name__)

CONFIG_FILENAME = "generation.yaml"
_COMMIT_FILENAME = "record_commit.json"
_WRITING_FILENAME = ".record-writing"
CANDIDATES_FILENAME = "candidates.csv"
LOSS_HISTORY_FILENAME = "loss_history.csv"
#: Artifacts a run writes only when it has them. A reader finds them by existence,
#: so writing a run must clear the ones it did not produce; see
#: :func:`write_run_record`.
OPTIONAL_ARTIFACT_FILENAMES = (LOSS_HISTORY_FILENAME,)

#: Column prefix for a candidate's prediction on one track. Matches the prefix
#: :func:`~regrex.utils.generation_output_utils.parse_design_fasta` already uses,
#: so a table from either reader has the same column names.
TRACK_PREFIX = "opt_"
#: Column prefix for one objective component's per-candidate loss.
COMPONENT_PREFIX = "comp_"
#: Prefix for the terms a loss composition contributed to the ranking.
BALANCE_PREFIX = "balance_"

_RUN_ID_LENGTH = 12

#: Candidate-table columns that are identities, never numbers.
_IDENTITY_DTYPES: Mapping[Hashable, str] = {"run_id": "string", "candidate_id": "string"}
#: Tensors at or below this size are recorded inline; larger ones by a digest of their contents.
_INLINE_TENSOR_LIMIT = 32
# Hydra's mandatory-value marker requires credentials to be supplied again on replay.
_AUTH_FIELDS = frozenset(
    {
        "token",
        "hf_token",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "auth_token",
        "password",
        "secret",
        "client_secret",
        "credentials",
        "authorization",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
    }
)


def _credential_field(name: str) -> bool:
    return name.lower().lstrip("_") in _AUTH_FIELDS


def _canonical_field(name: str, value: Any) -> Any:
    """Apply the same credential boundary to every named configuration value."""
    return "???" if _credential_field(name) and value is not None else _canonical_value(value)


def _fail_record(message: str) -> NoReturn:
    logger.error(message)
    raise ValueError(message)


#: Configuration keys that record where output went, not what was run. Excluded
#: from the run identity so repeating a design into a new directory — which every
#: Hydra run does, since these resolve from the job's output dir — keeps its id.
_LOCATION_KEYS = frozenset({"output_path", "output_dir", "save_dir", "run_dir", "log_dir", "working_dir"})


def canonical_config(config: Mapping[str, Any] | DictConfig) -> dict[str, Any]:
    """Convert a run configuration into plain, writable, deterministic values.

    A configuration can carry live objects — a prepared loss module, a tensor, a
    ``Path`` — that neither YAML nor a digest can take. Each is replaced by what it
    holds rather than by ``repr``, because a default ``repr`` embeds the object's
    memory address and would give the same run a different identity in every
    process. A type descriptor alone is not enough either: it is the same for two
    runs that differ in the weights they started from or where they placed their
    fill, and those are different designs, not one run described twice.
    Authentication fields become Hydra mandatory values (``???``): their values
    never enter the record or its identity and must be supplied again for replay.
    """
    plain = _canonical_value(config)
    return plain if isinstance(plain, dict) else {"config": plain}


def _canonical_value(value: Any) -> Any:
    if isinstance(value, DictConfig | ListConfig):
        value = OmegaConf.to_container(value, resolve=True)
    # numpy scalars subclass the Python primitives, so they must be unwrapped
    # before the primitive check or they reach the YAML writer unconverted.
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, str | bool | int | float):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_field(str(key), item) for key, item in sorted(value.items(), key=lambda kv: str(kv[0]))
        }
    if isinstance(value, torch.Tensor):
        if value.numel() <= _INLINE_TENSOR_LIMIT:
            return _canonical_value(value.detach().cpu().tolist())
        return f"<tensor shape={tuple(value.shape)} dtype={value.dtype} sha256={_tensor_digest(value)}>"
    if isinstance(value, np.ndarray):
        if value.size <= _INLINE_TENSOR_LIMIT:
            return _canonical_value(value.tolist())
        return f"<array shape={value.shape} dtype={value.dtype} sha256={_array_digest(value)}>"
    if is_dataclass(value) and not isinstance(value, type):
        return _canonical_value(
            {
                "_target_": _type_name(value),
                **{field.name: getattr(value, field.name) for field in fields(value)},
            }
        )
    if isinstance(value, torch.nn.Module):
        return _canonical_module(value)
    if isinstance(value, Sequence) and not isinstance(value, str | bytes):
        return [_canonical_value(item) for item in value]
    if callable(value):
        return _canonical_callable(value)
    return f"<{_type_name(value)}>"


def _canonical_callable(value: Any) -> dict[str, Any]:
    """Bind defaults and partial arguments to names before applying redaction."""
    function = value.func if isinstance(value, partial) else value
    name = getattr(function, "__qualname__", "")
    module = getattr(function, "__module__", None)
    if not (
        (inspect.isfunction(function) or inspect.isbuiltin(function))
        and module
        and name
        and "<" not in name
        and not getattr(function, "__closure__", None)
    ):
        _fail_record(
            "Cannot record this callable's identity. Use a named module-level function, "
            "functools.partial of one, or a configured torch.nn.Module."
        )
    try:
        signature = inspect.signature(function)
        bound = signature.bind_partial(
            *(value.args if isinstance(value, partial) else ()),
            **(value.keywords if isinstance(value, partial) else {}),
        )
    except (TypeError, ValueError):
        _fail_record(
            "Cannot safely identify callable argument names. Use a named Python function "
            "with an explicit parameter signature."
        )
    bound.apply_defaults()
    for parameter, item in bound.arguments.items():
        if signature.parameters[parameter].kind == inspect.Parameter.VAR_POSITIONAL and item:
            _fail_record(
                "Cannot safely identify positional variadic arguments. "
                "Use explicit named parameters for persisted callable configuration."
            )
    return {"callable": f"{module}.{name}", "arguments": _canonical_value(bound.arguments)}


def _type_name(value: Any) -> str:
    descriptor = type(value)
    return f"{descriptor.__module__}.{descriptor.__qualname__}"


def _tensor_digest(value: torch.Tensor) -> str:
    """Digest a tensor's dtype, shape and raw bytes.

    Hashes the bytes the way :func:`~regrex.models._model_state._state_digest` does,
    rather than through a numpy view of the values, so ``bfloat16`` — which numpy
    has no equivalent for — is covered like every other dtype.
    """
    data = value.detach().to("cpu").contiguous()
    hasher = hashlib.sha256(f"{data.dtype}{tuple(data.shape)}".encode())
    hasher.update(data.reshape(-1).view(torch.uint8).numpy())
    return hasher.hexdigest()[:16]


def _array_digest(value: np.ndarray) -> str:
    data = np.ascontiguousarray(value)
    hasher = hashlib.sha256(f"{data.dtype}{data.shape}".encode())
    hasher.update(data.tobytes())
    return hasher.hexdigest()[:16]


def _canonical_module(module: torch.nn.Module, *, include_state: bool = True) -> dict[str, Any]:
    """Describe a live module by what it computes and what it holds.

    A class name alone cannot separate two differently configured objectives, or
    two losses with different reductions, so it would give different designs one
    identity. The settings a module keeps as plain attributes, its children and a
    digest of its state are what distinguish them. ``training`` is left out: it is
    the mode the module happens to be in, not what the run was configured to do.

    With *include_state* false the description covers only what the module computes:
    its structure and settings, not the values it holds. That is what separates two
    models carrying identical weights through different layers.
    """
    described: dict[str, Any] = {"_target_": _type_name(module)}
    described.update(
        {
            name: _canonical_field(name, item)
            for name, item in sorted(vars(module).items())
            if not name.startswith("_") and name != "training"
        }
    )
    # Constructor-backed properties expose semantic configuration stored privately
    # (for example prediction_space), without inspecting runtime caches or arbitrary properties.
    for name in inspect.signature(type(module).__init__).parameters:
        if not name.startswith("_") and isinstance(inspect.getattr_static(type(module), name, None), property):
            described[name] = _canonical_field(name, getattr(module, name))
    described.update(
        {name: _canonical_module(child, include_state=include_state) for name, child in module.named_children()}
    )
    state = module.state_dict() if include_state else {}
    if state:
        described["state"] = {name: _tensor_digest(tensor) for name, tensor in sorted(state.items())}
    return described


def module_structure(module: torch.nn.Module) -> dict[str, Any]:
    """What a module computes, apart from the values it holds."""
    return _canonical_module(module, include_state=False)


def structure_fingerprint(module: torch.nn.Module) -> str:
    """One short digest of what a module computes.

    Two models can carry byte-identical weights and still answer differently — a
    Sigmoid where the other has a Softplus has no parameters to tell them apart.
    Recorded beside the weight digest, this is what keeps those runs distinct
    instead of joining them in a collection as one experiment.
    """
    described = json.dumps(module_structure(module), sort_keys=True, default=str)
    return hashlib.sha256(described.encode("utf-8")).hexdigest()[:16]


def _without_location(value: Any) -> Any:
    """Drop keys that say where a run wrote, not what it did."""
    if isinstance(value, dict):
        return {key: _without_location(item) for key, item in value.items() if key not in _LOCATION_KEYS}
    if isinstance(value, list):
        return [_without_location(item) for item in value]
    return value


def run_id_for(config: Mapping[str, Any] | DictConfig) -> str:
    """Return a stable short identity for a run's scientific configuration.

    The digest covers the configuration as composed, including the seed, so two
    processes composing the same run agree on the identity. Output locations are
    excluded: the same design written to a second directory is the same run, and
    letting the path in would give it a new identity every time it was repeated.
    The written record still keeps those paths as provenance.

    Two runs of one configuration therefore share an identity, and so do their
    candidates — correctly, since the same settings and the same draw produce the
    same candidate. ``RunRecord.run_dir`` distinguishes the copies.

    It is not a claim that the run is reproducible: identical settings can still
    diverge across library, driver or hardware versions.
    """
    identity = _without_location(canonical_config(config))
    canonical = json.dumps(identity, sort_keys=True, default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:_RUN_ID_LENGTH]


def candidate_id(run_id: str, position: int, draw_index: int | None) -> str:
    """Identify one candidate within a run.

    Built from *draw_index* when it is known, because that is the one order that
    does not change: ranking reorders candidates whenever the scoring or the
    comparison set changes. Falls back to the candidate's position in the stored
    order when the draw order is unavailable (see :func:`draw_order_for`).

    ``draw_index`` is the candidate's position in what ``fit_transform``
    produced. That is a draw from the fitted distribution only when the run set
    ``n_samples``; without it the generator returns a whole retained
    optimization batch, in which nothing was individually selected, and the
    index is the candidate's row in that batch. Either way it is the position
    scoring does not move.
    """
    index = position if draw_index is None else draw_index
    marker = "p" if draw_index is None else "d"
    return f"{run_id}-{marker}{index:03d}"


def draw_order_for(results: Mapping[str, Any], n_candidates: int) -> list[int] | None:
    """Recover each stored candidate's position in the original draw order.

    Generation applies the hard edit budget first, which drops candidates while
    preserving order, and only then sorts by objective loss.

    ``retained_indices`` names each stored candidate's draw **in whatever order
    the candidates are currently in**: the generator reorders it with the same
    permutation it applies to the candidates, so for a ranked run it is already
    the answer. ``candidate_ranking`` is only needed when there is no budget and
    therefore no retained indices to carry the draws.

    Applying the permutation to already-permuted retained indices would double
    it, and a candidate id would then name the wrong draw.

    Returns:
        One draw index per stored candidate, or ``None`` when the mapping cannot
        be established. Never a guess.
    """
    budget = results.get("hard_edit_budget")
    retained = None
    if isinstance(budget, Mapping):
        retained_tensor = budget.get("retained_indices")
        if isinstance(retained_tensor, torch.Tensor):
            retained = [int(value) for value in retained_tensor.cpu().tolist()]

    ranking = results.get("candidate_ranking")
    if isinstance(ranking, torch.Tensor):
        ranking = [int(value) for value in ranking.cpu().tolist()]
    if ranking is not None and not isinstance(ranking, list):
        ranking = None

    if retained is not None:
        # Already in the candidates' current order, ranked or not.
        return retained if len(retained) == n_candidates else None

    if ranking is not None:
        if len(ranking) != n_candidates:
            return None
        # No budget filtered anything, so a pre-sort position is its own draw and
        # the permutation names the draw at each rank directly.
        return ranking

    if results.get("candidate_order") == "rank":
        # Sorted, but the permutation was not recorded: refuse to invent one.
        return None

    return list(range(n_candidates))


def _sequences_from_one_hot(one_hot: torch.Tensor) -> list[str]:
    """Decode a ``(N, 4, L)`` or ``(4, L)`` one-hot tensor into DNA strings.

    Decoded through indices rather than by argmax, because a design is not always
    made of bases: an all-zero column is ``N`` and a uniform column is padding, and
    argmax reads both as ``A``. A run that protected every position and designed
    nothing was therefore recorded as a sequence of adenines — a different sequence
    than the one the optimizer returned, written down as if it were the result.
    """
    tensor = one_hot if one_hot.dim() == 3 else one_hot.unsqueeze(0)
    return [indices_to_seq(one_hot_to_indices(row.detach().cpu().permute(1, 0))) for row in tensor]


def _per_candidate(value: Any, n_candidates: int) -> list[float] | None:
    """Return *value* as one float per candidate, or ``None`` if it does not fit."""
    if not isinstance(value, torch.Tensor):
        return None
    flat = value.detach().cpu().reshape(-1)
    if flat.numel() != n_candidates:
        return None
    return [float(item) for item in flat]


def build_candidate_table(
    results: Mapping[str, Any],
    *,
    run_id: str,
    track_names: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Build the per-candidate table from a ``generate()`` result.

    Candidates appear in the order the generator stored them, which
    ``results["candidate_order"]`` describes: ``"rank"`` means they are sorted
    best first, ``"sample"`` means they are in draw order and nothing selected
    among them.

    Infeasible candidates are not represented: the hard edit budget drops them
    before the result is built, so the table holds only retained candidates and
    the budget's own facts belong in the run configuration.

    Args:
        results: The mapping returned by ``LedidiGenerator.generate()``.
        run_id: Identity from :func:`run_id_for`.
        track_names: Oracle track names in order, used to name the prediction
            columns. Positional names are used when omitted.
    """
    designed = results["designed_sequences"]
    sequences = _sequences_from_one_hot(designed)
    n_candidates = len(sequences)

    draw_order = draw_order_for(results, n_candidates)
    if draw_order is None:
        logger.info(
            "Draw order is unavailable for this run, so candidate ids use stored position. "
            "A ranked run records the sort permutation; one produced before that was "
            "recorded cannot recover it."
        )

    table: dict[str, Any] = {
        "run_id": [run_id] * n_candidates,
        "candidate_id": [
            candidate_id(run_id, position, None if draw_order is None else draw_order[position])
            for position in range(n_candidates)
        ],
        "draw_index": draw_order if draw_order is not None else [pd.NA] * n_candidates,
        "position": list(range(n_candidates)),
    }

    candidate_order = results.get("candidate_order")
    table["candidate_order"] = [candidate_order] * n_candidates
    table["rank"] = list(range(1, n_candidates + 1)) if candidate_order == "rank" else [pd.NA] * n_candidates

    objective_losses = _per_candidate(results.get("objective_losses"), n_candidates)
    table["objective_loss"] = objective_losses if objective_losses is not None else [pd.NA] * n_candidates

    # The number the run actually ordered by. With a loss composition pricing edits
    # in, that is the composed total, not the objective loss, so recording only the
    # latter would leave `rank` unexplained by anything in the table.
    ranking_loss = _per_candidate(results.get("candidate_ranking_loss"), n_candidates)
    table["ranking_loss"] = ranking_loss if ranking_loss is not None else objective_losses or [pd.NA] * n_candidates

    edit_counts = _per_candidate(results.get("edit_counts"), n_candidates)
    if edit_counts is not None:
        table["edit_count"] = [int(count) for count in edit_counts]

    component_losses = results.get("objective_component_losses")
    if isinstance(component_losses, Mapping):
        for name in sorted(component_losses):
            values = _per_candidate(component_losses[name], n_candidates)
            if values is not None:
                table[f"{COMPONENT_PREFIX}{name}"] = values

    # The terms the composition produced, so the ranking can be re-derived and
    # audited rather than taken on trust.
    contributions = results.get("candidate_loss_contributions")
    if isinstance(contributions, Mapping):
        for name in sorted(contributions):
            values = _per_candidate(contributions[name], n_candidates)
            if values is not None:
                table[f"{BALANCE_PREFIX}{name}"] = values

    predictions = results.get("designed_predictions")
    if isinstance(predictions, torch.Tensor):
        matrix = predictions.detach().cpu().reshape(n_candidates, -1)
        names = [str(name) for name in track_names] if track_names is not None else []
        if len(names) != matrix.shape[1]:
            logger.info(
                f"{len(names)} track names for {matrix.shape[1]} predicted columns, so the "
                "columns are labelled by position. A name is only usable when it names the "
                "axis the run predicted on."
            )
            names = [f"track{index}" for index in range(matrix.shape[1])]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            # One column per name, so a repeat silently kept whichever came last.
            # A prediction that disappears without saying so is the worse outcome.
            msg = (
                f"Prediction columns would collide on {repeated}: each name holds one column, "
                "so the later oracle's numbers would replace the earlier one's. Qualify the "
                "duplicated track names per oracle before recording."
            )
            logger.error(msg)
            raise ValueError(msg)
        for column, name in enumerate(names):
            table[f"{TRACK_PREFIX}{name}"] = [float(value) for value in matrix[:, column]]

    table["sequence"] = sequences
    return pd.DataFrame(table)


def build_loss_history(results: Mapping[str, Any]) -> pd.DataFrame | None:
    """Flatten per-iteration scalar losses into one table, or ``None`` if absent.

    One row per recorded iteration. ``optimization_run`` distinguishes the runs a
    single call can produce (repeats, or one per target), which are otherwise
    concatenated.
    """
    from regrex.generating.generator import LedidiGenerator

    runs = LedidiGenerator._history_runs(results.get("optimization_history"))
    frames: list[pd.DataFrame] = []
    for run_index, run in enumerate(runs):
        scalars = {
            key: value
            for key, value in run.items()
            if isinstance(value, list) and value and all(isinstance(item, (int, float)) for item in value)
        }
        if not scalars:
            continue
        length = min(len(values) for values in scalars.values())
        frame = pd.DataFrame({key: values[:length] for key, values in scalars.items()})

        components = run.get("component_losses")
        if isinstance(components, Mapping):
            for name in sorted(components):
                values = components[name]
                if isinstance(values, list) and len(values) >= length:
                    frame[f"{COMPONENT_PREFIX}{name}"] = values[:length]

        frame.insert(0, "iteration", range(1, length + 1))
        frame.insert(0, "optimization_run", run_index)
        frames.append(frame)

    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


@dataclass(frozen=True, slots=True)
class RunRecord:
    """One generation run as read back from disk.

    ``config`` is what the run was composed from, so run settings never have to be
    recovered from a directory name. ``loss_history`` is ``None`` only for a run
    written before it was recorded, or one that kept no history. ``wandb`` holds
    identifiers only, never a live W&B object, so reading a record needs no
    network access or login.
    """

    run_dir: Path
    run_id: str
    config: Mapping[str, Any]
    candidates: pd.DataFrame
    loss_history: pd.DataFrame | None
    wandb: Mapping[str, Any] | None = None

    @property
    def wandb_url(self) -> str | None:
        """The W&B run this generation logged to, when it logged to one."""
        return self.wandb.get("url") if isinstance(self.wandb, Mapping) else None


def write_run_record(
    output_path: str | Path,
    *,
    config: Mapping[str, Any] | DictConfig,
    run_id: str,
    candidates: pd.DataFrame,
    loss_history: pd.DataFrame | None = None,
    wandb_info: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Write the run's record and return the paths actually written.

    Writing a record *replaces* the run in that directory: the optional artifacts
    this run did not produce (:data:`OPTIONAL_ARTIFACT_FILENAMES`) are removed, so
    reopening the directory describes this run and not a mixture of it and the last.
    Payloads are staged before replacement and committed with checksums in
    ``record_commit.json``. Readers reject active or interrupted replacements;
    a failed replacement leaves ``.record-writing`` as an explicit recovery marker.
    This protocol protects against process interruption, not storage-device failure.
    """
    directory = Path(output_path)
    directory.mkdir(parents=True, exist_ok=True)

    document: dict[str, Any] = {"run_id": run_id, "config": canonical_config(config)}
    if wandb_info:
        document["wandb"] = _canonical_value(dict(wandb_info))

    payloads = {
        CONFIG_FILENAME: yaml.safe_dump(document, sort_keys=True, default_flow_style=False),
        CANDIDATES_FILENAME: candidates.to_csv(index=False),
    }
    if loss_history is not None and not loss_history.empty:
        payloads[LOSS_HISTORY_FILENAME] = loss_history.to_csv(index=False)
    publication = uuid4().hex
    commit = {
        "publication": publication,
        "sha256": {name: hashlib.sha256(data.encode("utf-8")).hexdigest() for name, data in payloads.items()},
    }
    marker = directory / _WRITING_FILENAME
    with TemporaryDirectory(prefix=".record-", dir=directory) as staging:
        staged = Path(staging)
        for name, data in payloads.items():
            (staged / (name + ".pending")).write_text(data, encoding="utf-8")
        (staged / _COMMIT_FILENAME).write_text(json.dumps(commit), encoding="utf-8")
        try:
            with marker.open("x") as handle:
                handle.write(publication)
        except FileExistsError:
            _fail_record(
                f"Record publication is already active or interrupted in {directory}. "
                "Use another output directory, or remove .record-writing only after stopping "
                "the previous writer and before rewriting the complete record."
            )
        # Leave the marker on failure: readers must reject an interrupted replacement.
        for name in payloads:
            (staged / (name + ".pending")).replace(directory / name)
        for name in set(OPTIONAL_ARTIFACT_FILENAMES).difference(payloads):
            (directory / name).unlink(missing_ok=True)
        (staged / _COMMIT_FILENAME).replace(directory / _COMMIT_FILENAME)
        marker.unlink()

    written = {
        "config": directory / CONFIG_FILENAME,
        "candidates": directory / CANDIDATES_FILENAME,
        "commit": directory / _COMMIT_FILENAME,
    }
    if LOSS_HISTORY_FILENAME in payloads:
        written["loss_history"] = directory / LOSS_HISTORY_FILENAME

    logger.info(f"Wrote generation record for run {run_id} to {directory}")
    return written


def _record_payloads(directory: Path) -> dict[str, bytes]:
    """Read one committed snapshot; legacy records still get run-ID validation."""
    marker = directory / _WRITING_FILENAME
    commit_path = directory / _COMMIT_FILENAME
    message = (
        f"Record in {directory} is incomplete or changed during reading. "
        "Wait for the writer to finish, or rewrite an interrupted run in a new directory."
    )
    if marker.exists():
        _fail_record(message)
    try:
        before = commit_path.read_bytes() if commit_path.exists() else None
        payloads = {name: (directory / name).read_bytes() for name in (CONFIG_FILENAME, CANDIDATES_FILENAME)}
        history = directory / LOSS_HISTORY_FILENAME
        if history.exists():
            payloads[LOSS_HISTORY_FILENAME] = history.read_bytes()
        after = commit_path.read_bytes() if commit_path.exists() else None
    except FileNotFoundError:
        _fail_record(message)
    if marker.exists() or before != after:
        _fail_record(message)
    if before is not None:
        try:
            hashes = json.loads(before)["sha256"]
        except (ValueError, KeyError, TypeError):
            _fail_record(message)
        actual = {name: hashlib.sha256(data).hexdigest() for name, data in payloads.items()}
        if hashes != actual:
            _fail_record(message)
    return payloads


def read_run_record(run_dir: str | Path) -> RunRecord:
    """Read one run's record.

    Accepts either the directory holding the record or a run directory that
    contains one, so a path copied from a sweep layout works without adjustment.

    Raises:
        FileNotFoundError: If no generation record is present.
        ValueError: The parent contains multiple records, publication is incomplete,
            checksums disagree, or candidate run IDs do not match the configuration.
    """
    directory = _resolve_record_dir(run_dir)
    if directory is None:
        msg = (
            f"No generation record under {run_dir}: expected {CONFIG_FILENAME} and "
            f"{CANDIDATES_FILENAME}. Runs written before the record existed have only "
            "sequences.fasta, which parse_design_fasta can still read."
        )
        logger.error(msg)
        raise FileNotFoundError(msg)

    payloads = _record_payloads(directory)
    document = yaml.safe_load(payloads[CONFIG_FILENAME])
    if not isinstance(document, dict):
        msg = f"{directory / CONFIG_FILENAME} does not hold a generation record mapping."
        logger.error(msg)
        raise ValueError(msg)

    candidates = pd.read_csv(
        BytesIO(payloads[CANDIDATES_FILENAME]), dtype=_IDENTITY_DTYPES, converters={"sequence": str}
    )
    if "run_id" not in candidates or not candidates["run_id"].eq(str(document.get("run_id", ""))).fillna(False).all():
        _fail_record(f"Record in {directory} has inconsistent candidate run IDs. Rewrite the complete record.")
    return RunRecord(
        run_dir=directory,
        run_id=str(document.get("run_id", "")),
        config=document.get("config", {}),
        # Identities are read as text, not inferred. A run id is 12 hex characters,
        # so about one in sixty is all digits, and pandas would read that one as an
        # integer: the same id would then compare unequal to itself across runs, and
        # a join on it would silently drop that run.
        # A sequence such as "NA" is literal DNA, not a missing-value marker.
        # A converter bypasses NA inference only for this column; absent numeric
        # scores retain pandas' normal missing-value handling.
        candidates=candidates,
        loss_history=(
            pd.read_csv(BytesIO(payloads[LOSS_HISTORY_FILENAME])) if LOSS_HISTORY_FILENAME in payloads else None
        ),
        wandb=document.get("wandb"),
    )


def _resolve_record_dir(run_dir: str | Path) -> Path | None:
    """Return the directory holding the record, searching one level down."""
    directory = Path(run_dir)
    if (directory / _WRITING_FILENAME).exists() or (
        (directory / CONFIG_FILENAME).exists() and (directory / CANDIDATES_FILENAME).exists()
    ):
        return directory
    matches = [
        candidate.parent
        for candidate in sorted(directory.glob(f"*/{CONFIG_FILENAME}"))
        if (candidate.parent / CANDIDATES_FILENAME).exists()
    ]
    if len(matches) > 1:
        _fail_record(
            f"Found multiple generation records under {directory}: "
            f"{[path.name for path in matches]}. Pass a specific run directory or use discover_runs()."
        )
    return matches[0] if matches else None


def discover_runs(root: str | Path) -> list[Path]:
    """Find every generation record under *root*, in a stable order.

    Replaces globbing for ``sequences.fasta`` and recovering run settings from
    directory names: each returned directory holds its own configuration.
    """
    base = Path(root)
    if not base.exists():
        msg = f"Cannot discover generation runs: {base} does not exist."
        logger.error(msg)
        raise FileNotFoundError(msg)

    found = [
        config_path.parent
        for config_path in sorted(base.rglob(CONFIG_FILENAME))
        if (config_path.parent / CANDIDATES_FILENAME).exists()
    ]
    complete = []
    for directory in found:
        try:
            _record_payloads(directory)
        except ValueError:
            continue  # Incomplete publications are not discoverable runs.
        complete.append(directory)
    logger.info(f"Found {len(complete)} generation run(s) under {base}")
    return complete
