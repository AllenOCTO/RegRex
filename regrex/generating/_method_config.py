"""Resolve shared generation controls and method options through Hydra presets."""

from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
from omegaconf import OmegaConf

from regrex._config.hydra import _apply_value_overrides, _compose_config, _ConfigContext, _split_overrides
from regrex.api._contracts import _OMITTED, _Omitted
from regrex.generating._methods import METHODS, method_adapter
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _fail(message: str) -> None:
    logger.error(message)
    raise ValueError(message)


def _overlaps(left: str, right: str) -> bool:
    return left == right or left.startswith(right + ".") or right.startswith(left + ".")


def compose_method(
    method: str,
    *,
    max_iter: int | _Omitted = _OMITTED,
    device: str | torch.device | None | _Omitted = _OMITTED,
    parameters: Mapping[str, Any] | None = None,
    overrides: Sequence[str] = (),
    owned_parameters: Mapping[str, str | None] | None = None,
    context: _ConfigContext | None = None,
) -> dict[str, Any]:
    """Compose only optimizer settings, without inheriting scientific selections.

    Named values and explicit parameter mappings may not overlap Hydra overrides.
    Method defaults retain their Hydra provenance; execution resolves an automatic
    device later. The same composition is used by the Python facade and CLI engine.
    """
    if not isinstance(method, str) or method not in METHODS:
        _fail(f"Unknown generation method {method!r}; choose {' or '.join(METHODS)}")
    if (
        isinstance(overrides, str)
        or not isinstance(overrides, Sequence)
        or not all(isinstance(value, str) for value in overrides)
    ):
        _fail("overrides must be a sequence of Hydra override strings")
    label = method_adapter(method).display_name
    selection = f"+generator/method@generator={method}"
    base = _compose_config(None, [selection], context)
    allowed = set(base.generator.method_params)
    supplied = dict(parameters or {})
    unknown = supplied.keys() - allowed
    if unknown:
        _fail(f"Unknown {label} parameters: {sorted(unknown)}. Supported parameters: {sorted(allowed)}")
    controls = {
        key: value for key, value in {"max_iter": max_iter, "device": device}.items() if not isinstance(value, _Omitted)
    }
    paths = {f"generator.{key}": key for key in controls}
    paths.update({f"generator.method_params.{key}": f"method_params[{key!r}]" for key in supplied})
    groups, values = _split_overrides(None, [selection, *overrides], context) if overrides else ([selection], [])
    for group in groups[1:]:
        key = group.lstrip("+").split("=", 1)[0]
        if key not in {"loss@generator.method_params.input_loss", "loss@generator.method_params.output_loss"}:
            _fail(f"Generation override {group!r} changes a component owned by the API; use its named argument")
        path = key.split("@", 1)[1]
        if any(_overlaps(path, supplied_path) for supplied_path in paths):
            _fail(f"Generation override {group!r} conflicts with the supplied {path}; give one of them")
    for override in values:
        key = override.key_or_group
        if override.is_delete() or (
            key not in {"generator.max_iter", "generator.device"} and not key.startswith("generator.method_params.")
        ):
            _fail(
                f"Generation override {override.input_line!r} must set a shared control or a method parameter; "
                "use named arguments for models, sequences and scientific selections"
            )
        for parameter, argument in (owned_parameters or {}).items():
            if _overlaps(key, f"generator.method_params.{parameter}"):
                action = f"use {argument}= instead" if argument else "history recording is always enabled"
                _fail(f"Generation override {override.input_line!r} changes an API-owned parameter; {action}")
        conflict = next((name for path, name in paths.items() if _overlaps(key, path)), None)
        if conflict is not None:
            _fail(f"Generation override {override.input_line!r} conflicts with {conflict}; give one of them")
    cfg = base if groups == [selection] else _compose_config(None, groups, context)
    cfg._set_flag("allow_objects", True)  # pylint: disable=protected-access
    for key, value in controls.items():
        OmegaConf.update(cfg, f"generator.{key}", str(value) if isinstance(value, torch.device) else value)
    for key, value in supplied.items():
        OmegaConf.update(cfg, f"generator.method_params.{key}", value, merge=False)
    _apply_value_overrides(cfg, values)
    unknown = set(cfg.generator.method_params) - allowed
    if unknown:
        _fail(f"Unknown {label} parameters: {sorted(unknown)}. Supported parameters: {sorted(allowed)}")
    result = cast(dict[str, Any], OmegaConf.to_container(cfg.generator, resolve=True))
    iterations = result["max_iter"]
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 0:
        _fail(f"max_iter must be a nonnegative integer, got {iterations!r}")
    configured_device = result["device"]
    if configured_device is not None:
        try:
            if not isinstance(configured_device, str):
                raise TypeError("expected a device string or null")
            torch.device(configured_device)
        except (RuntimeError, TypeError, ValueError) as exc:
            _fail(f"device must be a valid PyTorch device string or null, got {configured_device!r}: {exc}")
    return result
