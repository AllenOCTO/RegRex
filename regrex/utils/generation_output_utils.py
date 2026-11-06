"""Utilities for parsing the custom FASTA output produced by :class:`~regrex.generating.generator.SequenceGenerator`.

The generator writes a FASTA-like file (``sequences.fasta``) with the
following structure::

    >target names: DNASE:muscle, DNASE:prostate, H3K27ac:liver
    >candidate order: rank
    >original sequence
    ACGTACGT...
    >designed seq 1 | targeted tracks: DNASE:muscle: 4.0, DNASE:prostate: 2.0 & sparsity otherwise
    >optimized_predictions: DNASE:muscle: 3.81, DNASE:prostate: 1.92
    >all_predictions: 0.12, 3.81, 1.92
    >edits: 15 (3.2% of 470 bp)
    ACGTACGT...

The ``>target names`` line lists every track the oracle model exposes. The
``>candidate order`` line says what the ``designed seq`` numbering means:
``rank`` when a generation objective scored and sorted the candidates, and
``sample`` when nothing scored them and they keep the order they were produced in.
Each designed sequence block begins with a ``>designed seq`` header
(produced by :func:`~regrex.utils.track_utils.format_fasta_header`)
followed by optional metadata lines (``>optimized_predictions``,
``>all_predictions``, ``>edits``) and the nucleotide sequence.

:func:`parse_design_fasta` reads this file into a :class:`~pandas.DataFrame`
with one row per designed sequence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import pandas as pd

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


@dataclass
class DesignRecord:
    """Intermediate container for one designed-sequence block during parsing.

    Attributes:
        header: The raw ``>designed seq …`` header line.
        optimized_predictions: Map of track name → predicted value for the
            targeted tracks only (parsed from ``>optimized_predictions:``).
        all_predictions: Flat list of predicted values across *all* oracle
            tracks (parsed from ``>all_predictions:``).
        edits: Human-readable edit summary, e.g. ``"15 (3.2% of 470 bp)"``.
        sequence: The nucleotide sequence string (A/C/G/T).
    """

    header: str
    optimized_predictions: dict[str, float] = field(default_factory=dict)
    all_predictions: list[float] = field(default_factory=list)
    edits: str | None = None
    sequence: str | None = None


def parse_design_header(header: str) -> dict:
    """Parse a ``>designed seq`` FASTA header into structured fields.

    The header is produced by
    :func:`~regrex.utils.track_utils.format_fasta_header` and has
    either of the forms::

        >designed seq <id> | targeted tracks: <name>: <val>[, …][ & sparsity otherwise]
        >designed seq <id> | selected tracks: <name>[, …][ & suppress competing tracks]

    Targeted-track names may contain colons (e.g. ``DNASE:muscle``); the
    parser uses the *last* colon in each entry to split name from value.

    Args:
        header: Full header line including the leading ``>``.

    Returns:
        Dict with keys:

        - ``design_id`` (*int*) – 1-based sequence index.
        - ``target_tracks`` (*dict[str, float]*) – mapping of track name to
          target signal value, empty for names-only selection.
        - ``selected_tracks`` (*list[str]*) – selected track names for a
          threshold-free header, empty for valued targets.
        - ``sparsity_mode`` (*str*) – ``"zero"`` when the header contains
          a competitor-suppression suffix, else ``"ignore"``.

    Raises:
        ValueError: If the header does not match the expected pattern.

    Examples:
        >>> parse_design_header(
        ...     ">designed seq 1 | targeted tracks: DNASE:muscle: 4.0, "
        ...     "DNASE:prostate: 2.0 & sparsity otherwise"
        ... )
        {'design_id': 1,
         'target_tracks': {'DNASE:muscle': 4.0, 'DNASE:prostate': 2.0},
         'selected_tracks': [],
         'sparsity_mode': 'zero'}
    """
    # Match either valued targeted tracks or names-only selected tracks.
    m = re.match(
        r">designed seq\s+(?P<id>\d+)\s*\|\s*(?P<kind>targeted|selected) tracks:\s*(?P<tracks>.+)",
        header,
    )
    if not m:
        msg = f"Header format unexpected: {header}"
        logger.error(msg)
        raise ValueError(msg)

    design_id = int(m.group("id"))
    tracks_section = m.group("tracks").strip()

    # Split off optional sparsity suffix
    sparsity_mode = "ignore"
    for suffix in ("& sparsity otherwise", "& suppress competing tracks"):
        if suffix in tracks_section:
            tracks_section = tracks_section.split(suffix)[0].strip().rstrip(",")
            sparsity_mode = "zero"
            break

    target_tracks: dict[str, float] = {}
    selected_tracks: list[str] = []
    if m.group("kind") == "selected":
        selected_tracks = [entry.strip() for entry in tracks_section.split(",") if entry.strip()]
    else:
        # Track names may contain colons (e.g. "DNASE:muscle"), so the *last*
        # colon-separated token in each entry is the numeric value.
        for entry in tracks_section.split(","):
            entry = entry.strip()
            if not entry:
                continue
            last_colon = entry.rfind(":")
            if last_colon == -1:
                msg = f"Malformed track entry (missing ':'): {entry!r}"
                logger.error(msg)
                raise ValueError(msg)
            name = entry[:last_colon].strip()
            value = float(entry[last_colon + 1 :].strip())
            target_tracks[name] = value

    return {
        "design_id": design_id,
        "target_tracks": target_tracks,
        "selected_tracks": selected_tracks,
        "sparsity_mode": sparsity_mode,
    }


def _parse_optimized_predictions(line: str) -> dict[str, float]:
    """Parse a single ``>optimized_predictions:`` line.

    Format: ``>optimized_predictions: name1: 1.23, name2: 0.45``
    Track names may contain colons (e.g. ``DNASE:muscle``).
    """
    body = line.replace(">optimized_predictions:", "", 1).strip()
    preds: dict[str, float] = {}
    for entry in body.split(","):
        entry = entry.strip()
        if not entry:
            continue
        last_colon = entry.rfind(":")
        if last_colon == -1:
            msg = f"Malformed optimized prediction entry (missing ':'): {entry!r}"
            logger.error(msg)
            raise ValueError(msg)
        name = entry[:last_colon].strip()
        value = float(entry[last_colon + 1 :].strip())
        preds[name] = value
    return preds


def parse_design_fasta(
    filepath: str,
    *,
    flatten_optimized_predictions: bool = True,
    expand_all_predictions: bool = False,
    target_names_as_string: bool = False,
    opt_prefix: str = "opt_",
    pred_prefix: str = "pred_",
) -> pd.DataFrame:
    """Parse a ``sequences.fasta`` file into a :class:`~pandas.DataFrame`.

    Each designed sequence block becomes one row.  The columns include
    parsed header fields (see :func:`parse_design_header`), the original
    and designed nucleotide sequences, edit counts, and prediction values.

    Args:
        filepath: Path to the FASTA file written by
            :meth:`~regrex.generating.generator.SequenceGenerator._save_sequences`.
        flatten_optimized_predictions: If ``True`` (default), expand the
            per-track optimized predictions into individual columns named
            ``<opt_prefix><track_name>``.
        expand_all_predictions: If ``True``, expand the ``all_predictions``
            list into columns ``<pred_prefix>0``, ``<pred_prefix>1``, etc.
        target_names_as_string: If ``True``, store ``target_names`` as a
            comma-joined string instead of a list.
        opt_prefix: Column prefix for flattened optimized predictions.
        pred_prefix: Column prefix for expanded all-predictions.

    Returns:
        DataFrame with one row per designed sequence.  Key columns:

        - ``design_id`` – 1-based position in the file's candidate order.
        - ``candidate_order`` – ``"rank"`` or ``"sample"``; ``None`` for files
          written before the field existed.
        - ``target_tracks`` – dict of track name → target value.
        - ``sparsity_mode`` – ``"zero"`` or ``"ignore"``.
        - ``original_sequence`` / ``designed_sequence`` – nucleotide strings.
        - ``edits`` – human-readable edit summary.
        - ``opt_<track>`` columns (when *flatten_optimized_predictions*).
        - ``pred_<i>`` columns (when *expand_all_predictions*).

    Raises:
        ValueError: On malformed input (e.g. missing sequence lines,
            metadata lines appearing outside a design block).

    Examples:
        >>> df = parse_design_fasta("output/sequences.fasta")
        >>> df[["design_id", "edits", "opt_DNASE:muscle"]]
           design_id              edits  opt_DNASE:muscle
        0          1  15 (3.2% of 470 bp)              3.81
    """
    target_names: list[str] = []
    candidate_order: str | None = None
    original_sequence: str | None = None
    designs: list[DesignRecord] = []

    current: DesignRecord | None = None

    def finalize_current() -> None:
        nonlocal current
        if current is not None:
            designs.append(current)
            current = None

    with open(filepath) as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            if line.startswith((">target names:", ">track names:")):
                names = line.split(":", 1)[1].strip()
                target_names = [x.strip() for x in names.split(",") if x.strip()]

            elif line.startswith(">candidate order:"):
                candidate_order = line.split(":", 1)[1].strip()

            elif line.startswith(">original sequence"):
                # Read the next non-blank line as the original nucleotide sequence.
                for next_raw in f:
                    next_line = next_raw.strip()
                    if next_line:
                        original_sequence = next_line
                        break
                else:
                    msg = "Expected a sequence line after '>original sequence' but file ended."
                    logger.error(msg)
                    raise ValueError(msg)

            elif line.startswith(">designed seq"):
                finalize_current()
                current = DesignRecord(header=line)

            elif line.startswith(">optimized_predictions:"):
                if current is None:
                    msg = "Found '>optimized_predictions:' before any '>designed seq' block."
                    logger.error(msg)
                    raise ValueError(msg)
                current.optimized_predictions = _parse_optimized_predictions(line)

            elif line.startswith(">all_predictions:"):
                if current is None:
                    msg = "Found '>all_predictions:' before any '>designed seq' block."
                    logger.error(msg)
                    raise ValueError(msg)
                values = line.replace(">all_predictions:", "", 1).strip()
                current.all_predictions = [float(x.strip()) for x in values.split(",") if x.strip()]

            elif line.startswith(">edits:"):
                if current is None:
                    msg = "Found '>edits:' before any '>designed seq' block."
                    logger.error(msg)
                    raise ValueError(msg)
                current.edits = line.replace(">edits:", "", 1).strip()

            elif not line.startswith(">"):
                # Bare sequence line — belongs to the current design block.
                # Sequences may be wrapped across multiple lines; concatenate them.
                if current is not None:
                    if current.sequence is None:
                        current.sequence = line
                    else:
                        current.sequence += line

    finalize_current()

    # ---- Build dataframe (one row per design) ----
    rows: list[dict] = []
    for d in designs:
        header_fields = parse_design_header(d.header)

        rows.append(
            {
                "target_names": ", ".join(target_names) if target_names_as_string else target_names,
                "candidate_order": candidate_order,
                "original_sequence": original_sequence,
                **header_fields,
                "design_header": d.header,
                "edits": d.edits,
                "designed_sequence": d.sequence,
                "all_predictions": d.all_predictions if not expand_all_predictions else None,
                "optimized_predictions": None if flatten_optimized_predictions else d.optimized_predictions,
            }
        )

    df = pd.DataFrame(rows)

    # Flatten optimized_predictions into columns opt_<key>
    if flatten_optimized_predictions and designs:
        opt_df = pd.json_normalize([d.optimized_predictions for d in designs]).add_prefix(opt_prefix)
        df = pd.concat([df.drop(columns=["optimized_predictions"]), opt_df], axis=1)

    # Expand all_predictions into pred_0, pred_1, ...
    if expand_all_predictions and designs:
        max_len = max((len(d.all_predictions) for d in designs), default=0)
        pred_cols = {
            f"{pred_prefix}{i}": [(d.all_predictions[i] if i < len(d.all_predictions) else None) for d in designs]
            for i in range(max_len)
        }
        pred_df = pd.DataFrame(pred_cols)
        df = pd.concat([df.drop(columns=["all_predictions"]), pred_df], axis=1)

    return df
