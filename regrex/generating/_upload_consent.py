"""Consent for a generation run to publish its sequences.

A design writes its sequences to disk whether or not anyone is watching. Sending
them anywhere else is a separate, per-run decision: ``upload_sequences`` defaults
to ``False`` and is never inferred from W&B being active or from a project's
visibility. This module says what that decision covers; the W&B transport in
:mod:`regrex.generating._reporting` and the CLI in :mod:`regrex.generate` apply it.

Kept free of W&B and plotting imports so the Python API can validate the setting
when a run is composed.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)

#: The W&B artifact that carries a run's sequence files when the run consents.
SEQUENCE_ARTIFACT_NAME = "designed_sequences"

#: Configuration keys whose values are sequence content written inline: the
#: ``sequences`` of a ``YamlSequenceProvider`` and the ``integer_encoded`` tensor
#: ``Generation.to_yaml`` writes into a replay job.
_INLINE_SEQUENCE_KEYS = frozenset({"sequences", "integer_encoded"})

#: Bundled constructors whose first Hydra positional argument is inline sequence content.
_POSITIONAL_SEQUENCE_TARGETS = frozenset(
    {
        "regrex.data.inputs.sequences.YamlSequenceProvider",
        "regrex.data.inputs.sequence_data.SequenceData",
        "regrex.data.inputs.sequence_data.SequenceData.from_model",
        "regrex.data.inputs.sequence_data.SequenceData.from_integer_encoded",
        "regrex.data.inputs.sequence_data.SequenceData.from_integer_encoded_with_model",
    }
)

#: What a withheld inline value is replaced with in the run config sent to W&B.
WITHHELD_SEQUENCE_VALUE = "<withheld: upload_sequences is false>"

#: ``wandb.Settings`` for a run without consent. W&B otherwise records the command
#: line in its system metadata and captures console output, and either can carry a
#: sequence: an inline override, or an error that quotes invalid input.
_NO_CONSENT_CAPTURE: dict[str, Any] = {"x_disable_meta": True, "console": "off"}


def checked_upload_sequences(value: object) -> bool:
    """Return *value* as the run's sequence-upload consent, which must be a real bool.

    A string such as ``"false"`` is truthy, so accepting anything but ``True`` or
    ``False`` could upload sequences nobody agreed to send.
    """
    if not isinstance(value, bool):
        msg = f"upload_sequences must be true or false, got {value!r} ({type(value).__name__})"
        logger.error(msg)
        raise TypeError(msg)
    return value


def wandb_run_config(config: Mapping[str, Any], *, upload_sequences: bool) -> dict[str, Any]:
    """Return the run config to send to W&B, with inline sequences withheld unless consented.

    Only the copy W&B receives changes; the run still composes, records and writes
    its config locally in full. File paths and genomic coordinates are kept: they
    say where sequences come from, not what they are.
    """
    plain = dict(config)
    if checked_upload_sequences(upload_sequences):
        return plain
    return _withheld(plain)


def _withheld(value: Any) -> Any:
    """Replace every non-null inline sequence value, at any depth, with the withheld marker."""
    if isinstance(value, Mapping):
        withheld: dict[Any, Any] = {}
        for key, item in value.items():
            if key in _INLINE_SEQUENCE_KEYS and item is not None:
                withheld[key] = WITHHELD_SEQUENCE_VALUE
            elif (
                key == "_args_"
                and value.get("_target_") in _POSITIONAL_SEQUENCE_TARGETS
                and isinstance(item, list | tuple)
            ):
                withheld[key] = [
                    WITHHELD_SEQUENCE_VALUE if index == 0 and arg is not None else _withheld(arg)
                    for index, arg in enumerate(item)
                ]
            else:
                withheld[key] = _withheld(item)
        return withheld
    if isinstance(value, list | tuple):
        return [_withheld(item) for item in value]
    return value


def wandb_capture_settings(upload_sequences: bool) -> dict[str, Any]:
    """Return the ``wandb.Settings`` fields that keep W&B's own capture within the consent.

    Without consent W&B skips its system-metadata collection, which holds the command
    line and the hardware description, and captures no console output. It still records
    the host name, git commit and Python version, and metrics, tables, plots and
    system-metric charts are unaffected.
    """
    return {} if checked_upload_sequences(upload_sequences) else dict(_NO_CONSENT_CAPTURE)


def sequence_upload_notice(upload_sequences: bool) -> str:
    """Say, before a W&B-reported run starts, whether its sequences will leave the machine."""
    if checked_upload_sequences(upload_sequences):
        return (
            "upload_sequences is true: this run uploads its sequences to the active W&B run, visible to "
            f"everyone with access to that project. Artifact '{SEQUENCE_ARTIFACT_NAME}' holds sequences.fasta "
            "(the original and every candidate) and candidates.csv (every candidate). A CLI run config "
            "keeps its inline sequences, and W&B records its command line and console output."
        )
    return (
        "upload_sequences is false: W&B receives losses, edit counts, composition statistics, prediction "
        "heatmaps and tables only. Sequence files stay on disk, a CLI run config sent to W&B has its "
        "inline sequences withheld, and a CLI run's W&B records neither the command line nor console "
        "output. To upload them, set logger.upload_sequences=true on the command line "
        "or pass Generation(upload_sequences=True)."
    )
