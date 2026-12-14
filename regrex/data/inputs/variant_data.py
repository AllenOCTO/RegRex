"""
VariantData: paired WT/ALT sequence container for variant effect prediction.

Supports VCF/BCF/GVCF (via pysam) and GWAS Catalog TSV input formats.
Each accepted allele is a SNP; VCF sites with multiple ALT alleles are expanded.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from regrex.data.inputs.base import BaseSequenceData
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import PADDING_INDEX, seq_to_indices, validate_dna_sequence

logger = setup_logger(__name__)

#: Reasons a loader leaves a record out, the keys of `VariantData.skipped`.
SKIPPED_NOT_SNP = "not_a_snp"  # an indel, a symbolic allele or an allele that is not one of A/C/G/T
SKIPPED_UNKNOWN_CHROMOSOME = "unknown_chromosome"  # the chromosome is not in the reference FASTA
SKIPPED_REFERENCE_MISMATCH = "reference_mismatch"  # the stated REF allele is not the FASTA base
SKIPPED_WINDOW_ERROR = "window_error"  # the window around the variant could not be read
SKIPPED_UNPARSED = "unparsed"  # a table row without a usable chromosome, position or variant ID
SKIPPED_DUPLICATE = "duplicate"  # a repeat of an earlier accepted allele


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _normalise_chrom(chrom: str, fasta_keys: set[str]) -> str | None:
    """Return the FASTA key matching chrom, tolerating chr-prefix differences.

    Tries *chrom* as-is, with a `chr` prefix added, and with a `chr`
    prefix removed.  Returns `None` when no match is found.
    """
    candidates = [chrom, f"chr{chrom}"]
    if chrom.lower().startswith("chr"):
        candidates.append(chrom[3:])
    for candidate in candidates:
        if candidate in fasta_keys:
            return candidate
    return None


def _parse_gwas_allele(risk_allele_str: str) -> str | None:
    """Extract the risk allele from a GWAS Catalog STRONGEST SNP-RISK ALLELE value.

    GWAS Catalog encodes risk alleles as `rs<ID>-<ALLELE>` (e.g. `rs805297-A`).

    Returns the uppercase allele, or `None` when the allele is missing,
    ambiguous (`?`), or contains non-ACGT characters.
    """
    if not isinstance(risk_allele_str, str):
        return None
    parts = risk_allele_str.strip().rsplit("-", 1)
    if len(parts) != 2:
        return None
    allele = parts[1].upper().strip()
    if not allele or allele in ("?", "NR", "NA", "N/A", "."):
        return None
    if not all(c in "ACGT" for c in allele):
        return None
    return allele


def _parse_variant_id(variant_id: str) -> tuple[str, int, str, str] | None:
    """Parse a colon-delimited variant ID in the format `chrom:pos:ref:alt`.

    Accepts the common `chr1:1027869:C:T` notation.  Returns
    `(chrom, pos_1based, ref, alt)` or `None` when parsing fails,
    the position is not a positive integer, or either allele is not a
    single ACGT nucleotide.  Only SNPs are accepted.
    """
    parsed = _parse_variant_id_fields(variant_id)
    if parsed is None:
        return None
    chrom, pos, ref, alt = parsed
    if not _is_snp_alleles(ref, alt):
        return None
    return chrom, pos, ref, alt


def _parse_variant_id_fields(variant_id: str) -> tuple[str, int, str, str] | None:
    """Parse coordinates and allele fields, leaving SNP validation to the caller."""
    if not isinstance(variant_id, str):
        return None
    parts = variant_id.strip().split(":")
    if len(parts) != 4:
        return None
    chrom, pos_str, ref, alt = parts
    ref = ref.upper().strip()
    alt = alt.upper().strip()
    try:
        pos = int(pos_str)
    except ValueError:
        return None
    if pos <= 0:
        return None
    return chrom, pos, ref, alt


def _is_snp_alleles(ref: str, alt: str) -> bool:
    return len(ref) == 1 and len(alt) == 1 and ref in "ACGT" and alt in "ACGT"


def _skip_variant(
    fasta,
    key: tuple[str, int, str],
    declared_ref: str | None,
    seen: set[tuple[str, int, str]],
    skipped: Counter[str],
) -> bool:
    """Check a declared REF and prior acceptance before fetching a sequence window."""
    chrom, pos, _ = key
    if declared_ref is not None:
        fasta_ref = str(fasta[chrom][pos - 1]).upper()
        if not fasta_ref:
            raise IndexError(f"Position {pos} is outside {chrom}.")
        if declared_ref != fasta_ref:
            logger.warning("Skipping %s:%d — REF=%s does not match FASTA base=%s", chrom, pos, declared_ref, fasta_ref)
            skipped[SKIPPED_REFERENCE_MISMATCH] += 1
            return True
    if key in seen:
        skipped[SKIPPED_DUPLICATE] += 1
        return True
    return False


def variant_window(pos_1based: int, chrom_length: int, input_length: int) -> tuple[int, int]:
    """Half-open genomic bounds ``[start, end)`` of the window a loader builds around a variant.

    The window is centred on the variant and shifted to stay inside the chromosome, so the
    variant sits at ``pos_1based - 1 - start``, which is ``input_length // 2`` away from a
    chromosome end. On a chromosome shorter than ``input_length`` the window is the whole
    chromosome.
    """
    pos_0 = pos_1based - 1
    window_start = max(0, pos_0 - input_length // 2)
    window_end = window_start + input_length
    if window_end > chrom_length:
        window_end = chrom_length
        window_start = max(0, window_end - input_length)
    return int(window_start), int(window_end)


def _build_wt_alt_tensors(
    fasta,
    chrom: str,
    pos_1based: int,
    alt_base: str,
    input_length: int,
) -> tuple[torch.Tensor, torch.Tensor, str, int]:
    """Fetch and encode WT and ALT windows centred on pos_1based.

    Parameters
    ----------
    fasta
        Open `pyfaidx.Fasta` handle.
    chrom
        Chromosome name (must be a key in fasta).
    pos_1based
        1-based position of the variant.
    alt_base
        Single-character ALT nucleotide (uppercase).
    input_length
        Target window size in bp.

    Returns
    -------
    wt_tensor : torch.Tensor
        Integer-encoded WT window, shape `(input_length,)`, dtype int64.
    alt_tensor : torch.Tensor
        Integer-encoded ALT window, shape `(input_length,)`, dtype int64.
    ref_base : str
        Reference base read from the FASTA at this position.
    variant_offset : int
        Index of the variant within the window. It is `input_length // 2` unless the
        window was shifted to stay inside the chromosome.
    """
    pos_0 = pos_1based - 1
    window_start, window_end = variant_window(pos_1based, len(fasta[chrom]), input_length)

    wt_str = str(fasta[chrom][window_start:window_end]).upper()
    var_in_window = pos_0 - window_start
    ref_base = wt_str[var_in_window]
    alt_str = wt_str[:var_in_window] + alt_base + wt_str[var_in_window + 1 :]

    def _encode(seq_str: str) -> torch.Tensor:
        arr = seq_to_indices(seq_str).astype(np.int64)
        t = torch.from_numpy(arr)
        n = len(t)
        if n < input_length:
            t = torch.cat([t, torch.full((input_length - n,), PADDING_INDEX, dtype=t.dtype)])
        elif n > input_length:
            t = t[:input_length]
        return t

    return _encode(wt_str), _encode(alt_str), ref_base, var_in_window


# ---------------------------------------------------------------------------
# VariantData
# ---------------------------------------------------------------------------


class VariantData(BaseSequenceData):
    """Paired WT/ALT sequences for variant effect prediction.

    Holds integer-encoded WT and ALT sequence windows centred on each
    variant, along with a metadata DataFrame that carries variant
    coordinates and any passthrough columns from the source file.

    As a [`BaseSequenceData`][regrex.data.inputs.base.BaseSequenceData], the
    **WT (reference)** windows are exposed through the shared interface
    (`integer_encoded`, `one_hot`, `padding_mask`,
    `prepare_onehot()`, …), so a `VariantData` can be passed
    anywhere a `BaseSequenceData` is expected and runs against the
    reference allele.  The variant-specific `alt_sequences` and the
    paired `iter_batches()` iterator give access to the ALT windows.

    Do not instantiate directly; use the factory methods:

    * `from_vcf()` — VCF, VCF.gz, BCF, or GVCF via pysam
    * `from_tsv()` — GWAS Catalog TSV or any tab/comma-delimited file

    Parameters
    ----------
    wt_sequences
        Integer-encoded WT windows, shape `(N, L)`, dtype int64.
    alt_sequences
        Integer-encoded ALT windows, shape `(N, L)`, dtype int64.
    metadata_df
        DataFrame with `N` rows.  Must include at minimum `chrom`,
        `pos`, `ref`, `alt` columns.
    input_length
        Target sequence length (`L`).  Defaults to the second
        dimension of *wt_sequences* when `None`.
    bin_size
        Bin size used for padding alignment.  Defaults to 1.
    device
        Device that one-hot batches are moved to in
        `prepare_onehot()` / `iter_onehot_batches()`.

    Example
    -------
    >>> vd = VariantData.from_vcf("variants.vcf.gz", "hg38.fa", input_length=196608)
    >>> for wt_batch, alt_batch, meta in vd.iter_batches(batch_size=8):
    ...     pass  # run model on paired batches
    """

    def __init__(
        self,
        wt_sequences: torch.Tensor,
        alt_sequences: torch.Tensor,
        metadata_df: pd.DataFrame,
        input_length: int | None = None,
        bin_size: int = 1,
        device: torch.device = torch.device("cpu"),
        skipped: Mapping[str, int] | None = None,
        variant_offsets: Sequence[int] | np.ndarray | None = None,
    ) -> None:
        if wt_sequences.shape != alt_sequences.shape:
            logger.error(
                "wt_sequences shape %s != alt_sequences shape %s",
                wt_sequences.shape,
                alt_sequences.shape,
            )
            raise ValueError(f"wt_sequences shape {wt_sequences.shape} != alt_sequences shape {alt_sequences.shape}")

        if input_length is None:
            input_length = int(wt_sequences.shape[1])
        self._validate_geometry(input_length, bin_size)

        if len(wt_sequences) != len(metadata_df):
            logger.error(
                "wt_sequences has %d rows but metadata_df has %d rows",
                len(wt_sequences),
                len(metadata_df),
            )
            raise ValueError(f"wt_sequences has {len(wt_sequences)} rows but metadata_df has {len(metadata_df)} rows")

        # WT is the reference view exposed through BaseSequenceData.integer_encoded.
        self._integer_encoded = wt_sequences
        self._alt = alt_sequences
        self._metadata_df = metadata_df.reset_index(drop=True)
        self._input_length = int(input_length)
        self._bin_size = int(bin_size)
        self._model_device = device
        self._skipped = {reason: int(count) for reason, count in (skipped or {}).items() if count}
        self._variant_offsets: np.ndarray | None = None
        if variant_offsets is not None:
            offsets = np.asarray(variant_offsets, dtype=np.int64).reshape(-1)
            if len(offsets) != len(wt_sequences) or ((offsets < 0) | (offsets >= self._input_length)).any():
                msg = (
                    f"variant_offsets must hold one index in [0, {self._input_length}) per variant; "
                    f"got {len(offsets)} value(s) for {len(wt_sequences)} variant(s)."
                )
                logger.error(msg)
                raise ValueError(msg)
            self._variant_offsets = offsets

    def __len__(self) -> int:
        return int(self._integer_encoded.shape[0])

    @property
    def integer_encoded(self) -> torch.Tensor:
        """WT (reference) integer-encoded sequences, shape `(N, L)`, dtype int64."""
        return self._integer_encoded

    @property
    def wt_sequences(self) -> torch.Tensor:
        """WT integer-encoded sequences, shape `(N, L)` (alias for `integer_encoded`)."""
        return self._integer_encoded

    @property
    def alt_sequences(self) -> torch.Tensor:
        """ALT integer-encoded sequences, shape `(N, L)`."""
        return self._alt

    @property
    def metadata_df(self) -> pd.DataFrame:
        """Variant metadata DataFrame with `N` rows."""
        return self._metadata_df

    @property
    def skipped(self) -> dict[str, int]:
        """How many input records the loader left out, by reason; empty when none were.

        The reasons are the ``SKIPPED_*`` constants of this module. The counts describe the
        file the data was loaded from, so a selection of the variants keeps them.
        """
        return dict(self._skipped)

    def variant_offsets(self) -> np.ndarray:
        """Index of each variant within its window, shape `(N,)`, dtype int64.

        The loaders record it. For data built from paired windows it is the middle of the
        positions where REF and ALT differ.

        Raises
        ------
        ValueError
            If no offsets were recorded and a REF window equals its ALT window, so the
            variant cannot be located.
        """
        if self._variant_offsets is not None:
            return self._variant_offsets.copy()
        differs = (self._integer_encoded != self._alt).to(torch.uint8)  # (N, L)
        identical = torch.nonzero(differs.amax(dim=1) == 0, as_tuple=True)[0]
        if len(identical):
            msg = (
                f"{len(identical)} variant(s) have identical REF and ALT windows (first row: {int(identical[0])}), "
                "so the variant position is unknown. Pass variant_offsets when building the VariantData."
            )
            logger.error(msg)
            raise ValueError(msg)
        first = differs.argmax(dim=1)
        last = differs.shape[1] - 1 - differs.flip(1).argmax(dim=1)
        return ((first + last) // 2).cpu().numpy()

    @property
    def original_lengths(self) -> list[int]:
        """Non-padding length (in bp) of each WT window."""
        return (self._integer_encoded != PADDING_INDEX).sum(dim=1).tolist()

    def metadata(self) -> list[dict]:
        """Per-variant metadata dictionaries.

        Each dict contains `original_length`, `target_length`,
        `left_pad`, `right_pad` (windows are right-padded with
        `PADDING_INDEX`
        near chromosome ends), plus every column from
        `metadata_df` (`chrom`, `pos`, `ref`, `alt`, …).
        Columns whose names overlap with the reserved keys are skipped
        (with a warning).
        """
        tl = self._input_length
        reserved = {"original_length", "target_length", "left_pad", "right_pad", "name"}
        orig_lengths = self.original_lengths
        names = self.names
        result: list[dict] = []
        for i in range(len(self)):
            orig = orig_lengths[i]
            entry: dict = {
                "original_length": orig,
                "target_length": tl,
                "left_pad": 0,
                "right_pad": max(tl - orig, 0),
            }
            if names is not None:
                entry["name"] = names[i]
            self._merge_extra_metadata(entry, i, reserved)
            result.append(entry)
        return result

    def __getitem__(self, key: int | slice | list[int] | torch.Tensor) -> VariantData:
        """Return a new `VariantData` containing the selected variants."""
        indices = self._normalize_index(key)
        return VariantData(
            wt_sequences=self._integer_encoded[indices].clone(),
            alt_sequences=self._alt[indices].clone(),
            metadata_df=self._metadata_df.iloc[indices].copy(),
            input_length=self._input_length,
            bin_size=self._bin_size,
            device=self._model_device,
            skipped=self._skipped,
            variant_offsets=None if self._variant_offsets is None else self._variant_offsets[indices],
        )

    def iter_batches(self, batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, pd.DataFrame]]:
        """Yield `(wt_batch, alt_batch, meta_batch)` for each mini-batch.

        Parameters
        ----------
        batch_size
            Number of variants per batch.

        Yields
        ------
        wt_batch : torch.Tensor
            Shape `(B, L)`.
        alt_batch : torch.Tensor
            Shape `(B, L)`.
        meta_batch : pd.DataFrame
            Slice of `metadata_df` with `B` rows.
        """
        n = len(self)
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            yield (
                self._integer_encoded[start:end],
                self._alt[start:end],
                self._metadata_df.iloc[start:end],
            )

    # ------------------------------------------------------------------
    # Factory: paired DNA strings (no reference genome)
    # ------------------------------------------------------------------

    @classmethod
    def from_sequences(
        cls,
        wt_sequences: Sequence[str],
        alt_sequences: Sequence[str],
        metadata_df: pd.DataFrame | None = None,
        input_length: int | None = None,
        bin_size: int = 1,
    ) -> VariantData:
        """Build paired windows from reference and alternate DNA strings.

        Use this when the windows already exist, for example from an MPRA
        design, so no reference genome is needed. Each pair must have equal
        length; windows shorter than ``input_length`` are right-padded with
        :data:`~regrex.utils.sequence_encoding.PADDING_INDEX`. ``input_length``
        defaults to the longest window. ``metadata_df`` supplies one row per
        pair and defaults to an empty frame. Pass one pair as two one-item
        lists: a bare string is rejected, because it would be read as one
        single-base window per character.
        """
        if isinstance(wt_sequences, str) or isinstance(alt_sequences, str):
            msg = (
                "wt_sequences and alt_sequences must be sequences of DNA strings, not one string. "
                "Wrap a single pair in lists: from_sequences([wt], [alt])."
            )
            logger.error(msg)
            raise TypeError(msg)
        if len(wt_sequences) != len(alt_sequences):
            msg = f"Got {len(wt_sequences)} wt_sequences but {len(alt_sequences)} alt_sequences."
            logger.error(msg)
            raise ValueError(msg)
        for index, (wt, alt) in enumerate(zip(wt_sequences, alt_sequences, strict=True)):
            if len(wt) != len(alt):
                msg = f"Pair {index}: wt length {len(wt)} != alt length {len(alt)}."
                logger.error(msg)
                raise ValueError(msg)
            if not (validate_dna_sequence(wt) and validate_dna_sequence(alt)):
                msg = f"Pair {index}: sequences must contain only A, C, G, T or N."
                logger.error(msg)
                raise ValueError(msg)
        lengths = [len(wt) for wt in wt_sequences]
        if input_length is None:
            if not lengths:
                msg = "input_length is required when no sequences are given."
                logger.error(msg)
                raise ValueError(msg)
            input_length = max(lengths)
        if lengths and max(lengths) > input_length:
            msg = f"Longest window {max(lengths)} exceeds input_length {input_length}."
            logger.error(msg)
            raise ValueError(msg)

        def encode(strings: Sequence[str]) -> torch.Tensor:
            encoded = torch.full((len(strings), input_length), PADDING_INDEX, dtype=torch.int64)
            for row, seq in enumerate(strings):
                encoded[row, : len(seq)] = torch.from_numpy(seq_to_indices(seq.upper()).astype(np.int64))
            return encoded

        if metadata_df is None:
            metadata_df = pd.DataFrame(index=range(len(wt_sequences)))
        return cls(
            wt_sequences=encode(wt_sequences),
            alt_sequences=encode(alt_sequences),
            metadata_df=metadata_df,
            input_length=input_length,
            bin_size=bin_size,
        )

    # ------------------------------------------------------------------
    # Factory: VCF / GVCF
    # ------------------------------------------------------------------

    @classmethod
    def from_vcf(
        cls,
        vcf_path: str | Path,
        fasta_path: str | Path,
        input_length: int,
        max_variants: int | None = None,
    ) -> VariantData:
        """Load biallelic SNPs from a VCF, VCF.gz, BCF, or GVCF file.

        Multi-allelic sites are expanded to one record per ALT allele. A declared REF
        must match the FASTA. Only the first accepted occurrence of each allele is kept.
        Indels, symbolic alleles (`<NON_REF>`, `<*>`, etc.), and
        records on chromosomes absent from the FASTA are skipped with a
        warning summary at the end.

        Parameters
        ----------
        vcf_path
            Path to VCF, VCF.gz, BCF, or GVCF file.
        fasta_path
            Path to reference genome FASTA (must have a `.fai` index).
        input_length
            Model input length; sequence windows are centred on each variant.
        max_variants
            Maximum number of unique SNPs to load (`None` = all).

        Returns
        -------
        VariantData
        """
        import pysam
        from pyfaidx import Fasta

        vcf_path = Path(vcf_path)
        fasta_path = Path(fasta_path)

        fasta = Fasta(str(fasta_path))
        fasta_keys = set(fasta.keys())

        wt_list: list[torch.Tensor] = []
        alt_list: list[torch.Tensor] = []
        meta_rows: list[dict] = []
        offsets: list[int] = []

        skipped: Counter[str] = Counter()
        seen: set[tuple[str, int, str]] = set()
        n_loaded = 0

        with pysam.VariantFile(str(vcf_path)) as vcf:
            for record in tqdm(vcf.fetch(), desc=f"Loading {vcf_path.name}", unit="var"):
                if max_variants is not None and n_loaded >= max_variants:
                    break

                alts = record.alts
                if not alts:
                    skipped[SKIPPED_NOT_SNP] += 1
                    continue

                for alt in alts:
                    if max_variants is not None and n_loaded >= max_variants:
                        break

                    ref = record.ref

                    # Skip indels and symbolic alleles
                    if not _is_snp_alleles(ref.upper(), alt.upper()):
                        skipped[SKIPPED_NOT_SNP] += 1
                        continue

                    chrom = _normalise_chrom(record.chrom, fasta_keys)
                    if chrom is None:
                        skipped[SKIPPED_UNKNOWN_CHROMOSOME] += 1
                        continue

                    # pysam VariantRecord.pos is 1-based (same as VCF POS field)
                    pos_1based = record.pos

                    key = (chrom, pos_1based, alt.upper())
                    try:
                        if _skip_variant(fasta, key, ref.upper(), seen, skipped):
                            continue
                        wt_t, alt_t, ref_base, variant_offset = _build_wt_alt_tensors(
                            fasta, chrom, pos_1based, alt.upper(), input_length
                        )
                    except (KeyError, IndexError, ValueError) as exc:
                        logger.warning("Skipping %s:%d — %s", chrom, pos_1based, exc)
                        skipped[SKIPPED_WINDOW_ERROR] += 1
                        continue

                    seen.add(key)
                    wt_list.append(wt_t)
                    alt_list.append(alt_t)
                    offsets.append(variant_offset)
                    meta_rows.append(
                        {
                            "chrom": chrom,
                            "pos": pos_1based,
                            "ref": ref_base,
                            "alt": alt.upper(),
                            "variant_id": record.id or f"{chrom}:{pos_1based}:{ref}>{alt}",
                        }
                    )
                    n_loaded += 1

        logger.info("Loaded %d SNPs from VCF; skipped by reason: %s", n_loaded, dict(skipped) or "none")

        if n_loaded == 0:
            logger.warning("No valid SNPs found in %s — returning empty VariantData", vcf_path)
            empty = torch.empty((0, input_length), dtype=torch.int64)
            return cls(
                wt_sequences=empty,
                alt_sequences=empty,
                metadata_df=pd.DataFrame(),
                input_length=input_length,
                skipped=skipped,
            )

        return cls(
            wt_sequences=torch.stack(wt_list),
            alt_sequences=torch.stack(alt_list),
            metadata_df=pd.DataFrame(meta_rows),
            input_length=input_length,
            skipped=skipped,
            variant_offsets=offsets,
        )

    # ------------------------------------------------------------------
    # Factory: GWAS Catalog TSV (or any tab/comma-separated file)
    # ------------------------------------------------------------------

    @classmethod
    def from_tsv(
        cls,
        tsv_path: str | Path,
        fasta_path: str | Path,
        input_length: int,
        sep: str = "\t",
        chr_col: str = "CHR_ID",
        pos_col: str = "CHR_POS",
        allele_col: str = "STRONGEST SNP-RISK ALLELE",
        variant_col: str | None = None,
        max_variants: int | None = None,
    ) -> VariantData:
        """Load biallelic SNPs from a GWAS Catalog TSV or any delimited file.

        All original file columns are carried through into `metadata_df`
        so that downstream outputs can include GWAS annotation columns.
        The loader skips a declared REF that disagrees with the FASTA, and keeps
        the first accepted allele per chromosome, position and ALT. GWAS rows
        without a declared REF use the FASTA reference. Normalized `ref` and `alt`
        columns are added;
        they overwrite any existing columns with those names.

        Parameters
        ----------
        tsv_path
            Path to TSV or CSV file.
        fasta_path
            Path to reference genome FASTA.
        input_length
            Model input length; windows are centred on each variant.
        sep
            Column separator (`\\t` for TSV, `","` for CSV).
        chr_col
            Column name for chromosome (default: GWAS Catalog `CHR_ID`).
        pos_col
            Column name for position (default: GWAS Catalog `CHR_POS`).
        allele_col
            Column name for risk allele (default: GWAS Catalog
            `STRONGEST SNP-RISK ALLELE`).  Ignored when *variant_col*
            is set.
        variant_col
            Optional column name containing variants in
            `chrom:pos:ref:alt` format (e.g. `chr1:1027869:C:T`).
            When provided, *chr_col*, *pos_col*, and *allele_col* are
            ignored.
        max_variants
            Maximum number of unique SNPs to load (`None` = all).

        Returns
        -------
        VariantData
        """
        from pyfaidx import Fasta

        tsv_path = Path(tsv_path)
        df = pd.read_csv(tsv_path, sep=sep)
        logger.info("Loaded %d rows from %s", len(df), tsv_path)

        if variant_col is not None:
            if variant_col not in df.columns:
                logger.error(
                    "Required column %r not found in %s. Available: %s",
                    variant_col,
                    tsv_path,
                    list(df.columns),
                )
                raise ValueError(
                    f"Required column {variant_col!r} not found in {tsv_path}. Available columns: {list(df.columns)}"
                )
        else:
            for col in [chr_col, pos_col, allele_col]:
                if col not in df.columns:
                    logger.error(
                        "Required column %r not found in %s. Available: %s",
                        col,
                        tsv_path,
                        list(df.columns),
                    )
                    raise ValueError(
                        f"Required column {col!r} not found in {tsv_path}. Available columns: {list(df.columns)}"
                    )

        fasta = Fasta(str(fasta_path))
        fasta_keys = set(fasta.keys())

        wt_list: list[torch.Tensor] = []
        alt_list: list[torch.Tensor] = []
        meta_rows: list[dict] = []
        skipped: Counter[str] = Counter()
        seen: set[tuple[str, int, str]] = set()
        offsets: list[int] = []

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading TSV variants", leave=False):
            if max_variants is not None and len(wt_list) >= max_variants:
                break
            if variant_col is not None:
                parsed = _parse_variant_id_fields(str(row[variant_col]))
                if parsed is None:
                    skipped[SKIPPED_UNPARSED] += 1
                    continue
                chrom_raw, pos, ref_from_col, alt_allele = parsed
                if not _is_snp_alleles(ref_from_col, alt_allele):
                    skipped[SKIPPED_NOT_SNP] += 1
                    continue
                chrom = _normalise_chrom(chrom_raw, fasta_keys)
                if chrom is None:
                    skipped[SKIPPED_UNKNOWN_CHROMOSOME] += 1
                    continue
            else:
                ref_from_col = None
                chrom_raw = str(row[chr_col]).strip()
                if chrom_raw in ("nan", "NaN", ""):
                    skipped[SKIPPED_UNPARSED] += 1
                    continue
                chrom = _normalise_chrom(chrom_raw, fasta_keys)
                if chrom is None:
                    skipped[SKIPPED_UNKNOWN_CHROMOSOME] += 1
                    continue

                try:
                    pos = int(row[pos_col])
                    if pos <= 0:
                        skipped[SKIPPED_UNPARSED] += 1
                        continue
                except (ValueError, TypeError):
                    skipped[SKIPPED_UNPARSED] += 1
                    continue

                alt_allele = _parse_gwas_allele(str(row[allele_col]))
                if alt_allele is None or len(alt_allele) != 1:
                    skipped[SKIPPED_NOT_SNP] += 1
                    continue

            key = (chrom, pos, alt_allele)
            try:
                if _skip_variant(fasta, key, ref_from_col, seen, skipped):
                    continue
                wt_t, alt_t, ref_base, variant_offset = _build_wt_alt_tensors(
                    fasta, chrom, pos, alt_allele, input_length
                )
            except (KeyError, IndexError, ValueError) as exc:
                logger.warning("Skipping %s:%d — %s", chrom, pos, exc)
                skipped[SKIPPED_WINDOW_ERROR] += 1
                continue

            seen.add(key)
            wt_list.append(wt_t)
            alt_list.append(alt_t)
            offsets.append(variant_offset)

            # Carry through all original columns; add normalized chrom/pos and FASTA-derived ref/alt.
            # "chrom" and "pos" use the normalized values so downstream code can access them
            # uniformly regardless of input format (VCF or TSV).
            meta_row = {col: row[col] for col in df.columns}
            meta_row["chrom"] = chrom
            meta_row["pos"] = pos
            meta_row["ref"] = ref_base
            meta_row["alt"] = alt_allele
            meta_rows.append(meta_row)

        loaded_skipped = {reason: count for reason, count in skipped.items() if count}
        logger.info("Loaded %d variants from TSV; skipped by reason: %s", len(wt_list), loaded_skipped or "none")

        if len(wt_list) == 0:
            logger.warning("No valid variants found in %s — returning empty VariantData", tsv_path)
            empty = torch.empty((0, input_length), dtype=torch.int64)
            return cls(
                wt_sequences=empty,
                alt_sequences=empty,
                metadata_df=pd.DataFrame(),
                input_length=input_length,
                skipped=skipped,
            )

        return cls(
            wt_sequences=torch.stack(wt_list),
            alt_sequences=torch.stack(alt_list),
            metadata_df=pd.DataFrame(meta_rows),
            input_length=input_length,
            skipped=skipped,
            variant_offsets=offsets,
        )
