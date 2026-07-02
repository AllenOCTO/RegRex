#!/usr/bin/env python3
"""Port a Lightning ``.ckpt`` from legacy ``enhancerdesigner.`` Hydra targets to ``regrex.``.

Checkpoints saved before the package rename store ``_target_`` paths (and any
other string values) pointing at the old ``enhancerdesigner`` package, e.g.
``enhancerdesigner.models.dilated_cnn.create_dilated_cnn``. Hydra cannot resolve
those against the current ``regrex`` package, so loading fails with
``Error locating target 'enhancerdesigner.models...'``.

This script rewrites every ``enhancerdesigner.`` string prefix to ``regrex.``
throughout the checkpoint (hyper_parameters, nested OmegaConf configs, lists) and
writes a ported copy. Model weights (``state_dict``) are untouched.

Usage
-----
    # Write a ported copy alongside the original (``<name>.regrex.ckpt``):
    python scripts/model_porting/port_legacy_targets.py model.ckpt

    # Choose the output path explicitly:
    python scripts/model_porting/port_legacy_targets.py model.ckpt -o ported.ckpt

    # Overwrite the original in place (a ``.bak`` copy is kept):
    python scripts/model_porting/port_legacy_targets.py model.ckpt --in-place

    # Report what would change without writing anything:
    python scripts/model_porting/port_legacy_targets.py model.ckpt --dry-run
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import torch

LEGACY_PREFIX = "enhancerdesigner."
NEW_PREFIX = "regrex."


def port_value(obj, counter: list[int]):
    """Recursively rewrite ``enhancerdesigner.`` string prefixes to ``regrex.``.

    Handles plain ``dict``/``list``, OmegaConf ``DictConfig``/``ListConfig``, and
    ``str`` leaves. ``counter[0]`` is incremented for each rewritten string.
    Returns the (possibly new) object so callers can reassign it in the parent.
    """
    try:
        from omegaconf import DictConfig, ListConfig, OmegaConf
    except ImportError:  # pragma: no cover - omegaconf ships with hydra
        DictConfig = ListConfig = None  # type: ignore[assignment]

    if DictConfig is not None and isinstance(obj, (DictConfig, ListConfig)):
        # Temporarily relax struct/readonly so existing keys can be overwritten,
        # then restore the original flags so the ported config is byte-for-byte
        # equivalent (aside from the rewritten strings) to the original.
        #
        # Read each node's *own* flag (``_get_node_flag``) rather than the
        # effective flag (``OmegaConf.is_struct``): a child inherits its parent's
        # flag, and since we relax the parent first, the effective value would be
        # polluted. The own flag may be None (inherited); restoring None keeps
        # that inheritance intact.
        orig_struct = obj._get_node_flag("struct")
        orig_readonly = obj._get_node_flag("readonly")
        OmegaConf.set_struct(obj, False)
        OmegaConf.set_readonly(obj, False)
        try:
            if isinstance(obj, DictConfig):
                for key in list(obj.keys()):
                    obj[key] = port_value(obj[key], counter)
            else:
                for i in range(len(obj)):
                    obj[i] = port_value(obj[i], counter)
        finally:
            OmegaConf.set_struct(obj, orig_struct)
            OmegaConf.set_readonly(obj, orig_readonly)
        return obj

    if isinstance(obj, dict):
        return {k: port_value(v, counter) for k, v in obj.items()}
    if isinstance(obj, list):
        return [port_value(v, counter) for v in obj]
    if isinstance(obj, tuple):
        return tuple(port_value(v, counter) for v in obj)
    if isinstance(obj, str) and obj.startswith(LEGACY_PREFIX):
        counter[0] += 1
        return NEW_PREFIX + obj[len(LEGACY_PREFIX) :]
    return obj


def port_checkpoint(input_path: Path, output_path: Path, *, in_place: bool, dry_run: bool) -> int:
    """Load *input_path*, rewrite legacy targets, and save to *output_path*.

    Returns the number of rewritten strings. When *dry_run* is set, nothing is
    written. When *in_place* is set, a ``.bak`` backup of the original is kept.
    """
    if not input_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {input_path}")

    print(f"Loading checkpoint: {input_path}")
    # weights_only=False: checkpoints embed OmegaConf configs in hyper_parameters.
    checkpoint = torch.load(str(input_path), map_location="cpu", weights_only=False)

    counter = [0]
    # Skip recursion into ``state_dict``: weights are never rewritten and walking
    # them would needlessly traverse thousands of tensors on real checkpoints.
    if isinstance(checkpoint, dict):
        ported = dict(checkpoint)
        for key, value in checkpoint.items():
            if key == "state_dict":
                continue
            ported[key] = port_value(value, counter)
    else:
        ported = port_value(checkpoint, counter)
    n = counter[0]

    if n == 0:
        print(f"No '{LEGACY_PREFIX}' targets found; checkpoint is already regrex-native. Nothing to do.")
        return 0

    print(f"Rewrote {n} '{LEGACY_PREFIX}' -> '{NEW_PREFIX}' string(s).")

    if dry_run:
        print("--dry-run set; no file written.")
        return n

    if in_place:
        backup = input_path.with_suffix(input_path.suffix + ".bak")
        if not backup.exists():
            shutil.copy2(input_path, backup)
            print(f"Backed up original to: {backup}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ported, str(output_path))
    print(f"Wrote ported checkpoint: {output_path}")
    return n


def _default_output(input_path: Path) -> Path:
    """``model.ckpt`` -> ``model.regrex.ckpt``."""
    return input_path.with_suffix("").with_suffix(".regrex" + input_path.suffix)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path, help="Path to the legacy Lightning .ckpt file.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Output path for the ported checkpoint (default: <name>.regrex.ckpt).",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the input checkpoint (keeps a .bak backup). Ignores --output.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report how many targets would be rewritten without writing a file.",
    )
    args = parser.parse_args(argv)

    input_path = args.checkpoint.expanduser()
    if args.in_place:
        output_path = input_path
    elif args.output is not None:
        output_path = args.output.expanduser()
    else:
        output_path = _default_output(input_path)

    if not args.in_place and output_path.resolve() == input_path.resolve():
        print(
            "Error: output path matches the input checkpoint; use --in-place to "
            "overwrite it (a .bak backup is kept).",
            file=sys.stderr,
        )
        return 1

    try:
        port_checkpoint(input_path, output_path, in_place=args.in_place, dry_run=args.dry_run)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
