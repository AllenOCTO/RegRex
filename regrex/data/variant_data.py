"""
VariantData: paired WT/ALT sequence container for variant effect prediction.

Supports VCF/BCF/GVCF (via pysam) and GWAS Catalog TSV input formats.
Each record is a biallelic SNP; indels and multi-allelic sites are skipped.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import SupportsInt, cast

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from regrex.data.base import BaseSequenceData
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import PADDING_INDEX, seq_to_indices

logger = setup_logger(__name__)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def normalise_chrom(chrom: str, fasta_keys: set[str]) -> str | None:
    """Return the FASTA key matching chrom, tolerating chr-prefix differences.

    Tries *chrom* as-is, with a ``chr`` prefix added, and with a ``chr``
    prefix removed.  Returns ``None`` when no match is found.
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

    GWAS Catalog encodes risk alleles as ``rs<ID>-<ALLELE>`` (e.g. ``rs805297-A``).

    Returns the uppercase allele, or ``None`` when the allele is missing,
    ambiguous (``?``), or contains non-ACGT characters.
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
    """Parse a colon-delimited variant ID in the format ``chrom:pos:ref:alt``.

    Accepts the common ``chr1:1027869:C:T`` notation.  Returns
    ``(chrom, pos_1based, ref, alt)`` or ``None`` when parsing fails,
    the position is not a positive integer, or either allele is not a
    single ACGT nucleotide.  Only SNPs are accepted.
    """
    if not isinstance(variant_id, str):
        return None
    parts = variant_id.strip().split(":")
    if len(parts) != 4:
        return None
    chrom, pos_str, ref, alt = parts
    ref = ref.upper().strip()
    alt = alt.upper().strip()
    if len(ref) != 1 or len(alt) != 1:
        return None
    if ref not in "ACGT" or alt not in "ACGT":
        return None
    try:
        pos = int(pos_str)
    except ValueError:
        return None
    if pos <= 0:
        return None
    return chrom, pos, ref, alt


def _build_wt_alt_tensors(
    fasta,
    chrom: str,
    pos_1based: int,
    alt_base: str,
    input_length: int,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    """Fetch and encode WT and ALT windows centred on pos_1based.

    Parameters
    ----------
    fasta
        Open ``pyfaidx.Fasta`` handle.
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
        Integer-encoded WT window, shape ``(input_length,)``, dtype int64.
    alt_tensor : torch.Tensor
        Integer-encoded ALT window, shape ``(input_length,)``, dtype int64.
    ref_base : str
        Reference base read from the FASTA at this position.
    """
    pos_0 = pos_1based - 1
    chrom_len = len(fasta[chrom])
    half = input_length // 2
    window_start = max(0, pos_0 - half)
    window_end = window_start + input_length
    if window_end > chrom_len:
        window_end = chrom_len
        window_start = max(0, window_end - input_length)
    window_start = int(window_start)
    window_end = int(window_end)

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

    return _encode(wt_str), _encode(alt_str), ref_base


# ---------------------------------------------------------------------------
# VariantData
# ---------------------------------------------------------------------------


class VariantData(BaseSequenceData):
    """Paired WT/ALT sequences for variant effect prediction.

    Holds integer-encoded WT and ALT sequence windows centred on each
    variant, along with a metadata DataFrame that carries variant
    coordinates and any passthrough columns from the source file.

    As a :class:`~regrex.data.base.BaseSequenceData`, the
    **WT (reference)** windows are exposed through the shared interface
    (:attr:`integer_encoded`, :attr:`one_hot`, :attr:`padding_mask`,
    :meth:`prepare_onehot`, …), so a ``VariantData`` can be passed
    anywhere a ``BaseSequenceData`` is expected and runs against the
    reference allele.  The variant-specific :attr:`alt_sequences` and the
    paired :meth:`iter_batches` iterator give access to the ALT windows.

    Do not instantiate directly; use the factory methods:

    * :meth:`from_vcf` — VCF, VCF.gz, BCF, or GVCF via pysam
    * :meth:`from_tsv` — GWAS Catalog TSV or any tab/comma-delimited file

    Parameters
    ----------
    wt_sequences
        Integer-encoded WT windows, shape ``(N, L)``, dtype int64.
    alt_sequences
        Integer-encoded ALT windows, shape ``(N, L)``, dtype int64.
    metadata_df
        DataFrame with ``N`` rows.  Must include at minimum ``chrom``,
        ``pos``, ``ref``, ``alt`` columns.
    input_length
        Target sequence length (``L``).  Defaults to the second
        dimension of *wt_sequences* when ``None``.
    bin_size
        Bin size used for padding alignment.  Defaults to 1.
    device
        Device that one-hot batches are moved to in
        :meth:`prepare_onehot` / :meth:`iter_onehot_batches`.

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

    def __len__(self) -> int:
        return int(self._integer_encoded.shape[0])

    @property
    def integer_encoded(self) -> torch.Tensor:
        """WT (reference) integer-encoded sequences, shape ``(N, L)``, dtype int64."""
        return self._integer_encoded

    @property
    def wt_sequences(self) -> torch.Tensor:
        """WT integer-encoded sequences, shape ``(N, L)`` (alias for :attr:`integer_encoded`)."""
        return self._integer_encoded

    @property
    def alt_sequences(self) -> torch.Tensor:
        """ALT integer-encoded sequences, shape ``(N, L)``."""
        return self._alt

    @property
    def metadata_df(self) -> pd.DataFrame:
        """Variant metadata DataFrame with ``N`` rows."""
        return self._metadata_df

    @property
    def original_lengths(self) -> list[int]:
        """Non-padding length (in bp) of each WT window."""
        return (self._integer_encoded != PADDING_INDEX).sum(dim=1).tolist()

    def metadata(self) -> list[dict]:
        """Per-variant metadata dictionaries.

        Each dict contains ``original_length``, ``target_length``,
        ``left_pad``, ``right_pad`` (windows are right-padded with
        :data:`~regrex.utils.sequence_encoding.PADDING_INDEX`
        near chromosome ends), plus every column from
        :attr:`metadata_df` (``chrom``, ``pos``, ``ref``, ``alt``, …).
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
        """Return a new ``VariantData`` containing the selected variants."""
        indices = self._normalize_index(key)
        return VariantData(
            wt_sequences=self._integer_encoded[indices].clone(),
            alt_sequences=self._alt[indices].clone(),
            metadata_df=self._metadata_df.iloc[indices].copy(),
            input_length=self._input_length,
            bin_size=self._bin_size,
            device=self._model_device,
        )

    def iter_batches(self, batch_size: int) -> Iterator[tuple[torch.Tensor, torch.Tensor, pd.DataFrame]]:
        """Yield ``(wt_batch, alt_batch, meta_batch)`` for each mini-batch.

        Parameters
        ----------
        batch_size
            Number of variants per batch.

        Yields
        ------
        wt_batch : torch.Tensor
            Shape ``(B, L)``.
        alt_batch : torch.Tensor
            Shape ``(B, L)``.
        meta_batch : pd.DataFrame
            Slice of :attr:`metadata_df` with ``B`` rows.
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

        Multi-allelic sites are expanded to one record per ALT allele.
        Indels, symbolic alleles (``<NON_REF>``, ``<*>``, etc.), and
        records on chromosomes absent from the FASTA are skipped with a
        warning summary at the end.

        Parameters
        ----------
        vcf_path
            Path to VCF, VCF.gz, BCF, or GVCF file.
        fasta_path
            Path to reference genome FASTA (must have a ``.fai`` index).
        input_length
            Model input length; sequence windows are centred on each variant.
        max_variants
            Maximum number of SNPs to load (``None`` = all).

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

        n_skipped_indel = 0
        n_skipped_chrom = 0
        n_skipped_error = 0
        n_loaded = 0

        with pysam.VariantFile(str(vcf_path)) as vcf:
            for record in tqdm(vcf.fetch(), desc=f"Loading {vcf_path.name}", unit="var"):
                if max_variants is not None and n_loaded >= max_variants:
                    break

                alts = record.alts
                if not alts:
                    continue

                for alt in alts:
                    if max_variants is not None and n_loaded >= max_variants:
                        break

                    ref = record.ref

                    # Skip indels and symbolic alleles
                    if len(ref) != 1 or len(alt) != 1 or alt.upper() not in "ACGT":
                        n_skipped_indel += 1
                        continue

                    chrom = normalise_chrom(record.chrom, fasta_keys)
                    if chrom is None:
                        n_skipped_chrom += 1
                        continue

                    # pysam VariantRecord.pos is 1-based (same as VCF POS field)
                    pos_1based = record.pos

                    try:
                        wt_t, alt_t, ref_base = _build_wt_alt_tensors(
                            fasta, chrom, pos_1based, alt.upper(), input_length
                        )
                        if ref.upper() != ref_base.upper():
                            logger.warning(
                                "Skipping %s:%d — VCF REF=%s does not match FASTA base=%s",
                                chrom,
                                pos_1based,
                                ref,
                                ref_base,
                            )
                            n_skipped_error += 1
                            continue
                    except (KeyError, IndexError, ValueError) as exc:
                        logger.warning("Skipping %s:%d — %s", chrom, pos_1based, exc)
                        n_skipped_error += 1
                        continue

                    wt_list.append(wt_t)
                    alt_list.append(alt_t)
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

        logger.info(
            "Loaded %d SNPs from VCF (%d indels/symbolic skipped, %d unknown chrom, %d errors)",
            n_loaded,
            n_skipped_indel,
            n_skipped_chrom,
            n_skipped_error,
        )

        if n_loaded == 0:
            logger.warning("No valid SNPs found in %s — returning empty VariantData", vcf_path)
            empty = torch.empty((0, input_length), dtype=torch.int64)
            return cls(wt_sequences=empty, alt_sequences=empty, metadata_df=pd.DataFrame(), input_length=input_length)

        return cls(
            wt_sequences=torch.stack(wt_list),
            alt_sequences=torch.stack(alt_list),
            metadata_df=pd.DataFrame(meta_rows),
            input_length=input_length,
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

        All original file columns are carried through into :attr:`metadata_df`
        so that downstream outputs can include GWAS annotation columns.
        ``ref`` and ``alt`` columns (derived from the FASTA) are added;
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
            Column separator (``\\t`` for TSV, ``","`` for CSV).
        chr_col
            Column name for chromosome (default: GWAS Catalog ``CHR_ID``).
        pos_col
            Column name for position (default: GWAS Catalog ``CHR_POS``).
        allele_col
            Column name for risk allele (default: GWAS Catalog
            ``STRONGEST SNP-RISK ALLELE``).  Ignored when *variant_col*
            is set.
        variant_col
            Optional column name containing variants in
            ``chrom:pos:ref:alt`` format (e.g. ``chr1:1027869:C:T``).
            When provided, *chr_col*, *pos_col*, and *allele_col* are
            ignored.
        max_variants
            Cap on number of rows processed (``None`` = all).

        Returns
        -------
        VariantData
        """
        from pyfaidx import Fasta

        tsv_path = Path(tsv_path)
        df = pd.read_csv(tsv_path, sep=sep)
        if max_variants is not None:
            df = df.head(int(max_variants))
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
            dedup_cols = [variant_col]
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
            dedup_cols = [chr_col, pos_col, allele_col]

        # Deduplicate — keep first occurrence
        n_before = len(df)
        df = df.drop_duplicates(subset=dedup_cols, keep="first").reset_index(drop=True)
        n_dup = n_before - len(df)
        if n_dup > 0:
            logger.info("Removed %d duplicate variants; %d unique remain", n_dup, len(df))

        fasta = Fasta(str(fasta_path))
        fasta_keys = set(fasta.keys())

        wt_list: list[torch.Tensor] = []
        alt_list: list[torch.Tensor] = []
        meta_rows: list[dict] = []
        n_skipped = 0

        for _, row in tqdm(df.iterrows(), total=len(df), desc="Loading TSV variants", leave=False):
            if variant_col is not None:
                parsed = _parse_variant_id(str(row[variant_col]))
                if parsed is None:
                    n_skipped += 1
                    continue
                chrom_raw, pos, ref_from_col, alt_allele = parsed
                chrom = normalise_chrom(chrom_raw, fasta_keys)
                if chrom is None:
                    n_skipped += 1
                    continue
            else:
                ref_from_col = None
                chrom_raw = str(row[chr_col]).strip()
                if chrom_raw in ("nan", "NaN", ""):
                    n_skipped += 1
                    continue
                chrom = normalise_chrom(chrom_raw, fasta_keys)
                if chrom is None:
                    n_skipped += 1
                    continue

                try:
                    pos = int(row[pos_col])
                    if pos <= 0:
                        n_skipped += 1
                        continue
                except (ValueError, TypeError):
                    n_skipped += 1
                    continue

                alt_allele = _parse_gwas_allele(str(row[allele_col]))
                if alt_allele is None or len(alt_allele) != 1:
                    n_skipped += 1
                    continue

            try:
                wt_t, alt_t, ref_base = _build_wt_alt_tensors(fasta, chrom, pos, alt_allele, input_length)
            except (KeyError, IndexError, ValueError) as exc:
                logger.warning("Skipping %s:%d — %s", chrom, pos, exc)
                n_skipped += 1
                continue

            if ref_from_col is not None and ref_from_col.upper() != ref_base.upper():
                logger.warning(
                    "Skipping %s:%d — source REF=%r disagrees with FASTA base=%r",
                    chrom,
                    pos,
                    ref_from_col,
                    ref_base,
                )
                n_skipped += 1
                continue

            if alt_allele.upper() == ref_base.upper():
                logger.warning(
                    "Skipping %s:%d — alt allele %r equals FASTA reference; identity substitution",
                    chrom,
                    pos,
                    alt_allele,
                )
                n_skipped += 1
                continue

            wt_list.append(wt_t)
            alt_list.append(alt_t)

            # Carry through all original columns; add normalized chrom/pos and FASTA-derived ref/alt.
            # "chrom" and "pos" use the normalized values so downstream code can access them
            # uniformly regardless of input format (VCF or TSV).
            meta_row = {col: row[col] for col in df.columns}
            meta_row["chrom"] = chrom
            meta_row["pos"] = pos
            meta_row["ref"] = ref_base
            meta_row["alt"] = alt_allele
            meta_rows.append(meta_row)

        logger.info("Loaded %d variants from TSV (%d skipped)", len(wt_list), n_skipped)

        if len(wt_list) == 0:
            logger.warning("No valid variants found in %s — returning empty VariantData", tsv_path)
            empty = torch.empty((0, input_length), dtype=torch.int64)
            return cls(wt_sequences=empty, alt_sequences=empty, metadata_df=pd.DataFrame(), input_length=input_length)

        return cls(
            wt_sequences=torch.stack(wt_list),
            alt_sequences=torch.stack(alt_list),
            metadata_df=pd.DataFrame(meta_rows),
            input_length=input_length,
        )


# ---------------------------------------------------------------------------
# Variant grouping utilities (for expanded ALT alleles)
# ---------------------------------------------------------------------------


def grouped_max_scores(scores: np.ndarray, group_ids: np.ndarray) -> pd.Series:
    """Return the maximum score per group.

    Useful when multiple rows share a SNP group ID because unknown ALT alleles
    were expanded to all three non-reference alternatives.  Each group is
    reduced to its maximum score so that groups are comparable across models.

    Parameters
    ----------
    scores
        1-D array of per-row scores, shape ``(N,)``.
    group_ids
        1-D array of group labels, same length as *scores*.

    Returns
    -------
    pandas.Series
        Maximum score indexed by group ID, in first-occurrence order.
    """
    return pd.DataFrame({"group": group_ids, "score": scores}).groupby("group", sort=False)["score"].max()


def top_variant_idx(scores: np.ndarray, group_ids: np.ndarray) -> int:
    """Return the row index of the best ALT for the highest-scoring SNP group.

    When ALT alleles are expanded, each SNP group may have multiple rows.
    This function first finds the group with the largest maximum score, then
    returns the row index of the ALT that produced that maximum.

    Parameters
    ----------
    scores
        1-D array of per-row scores, shape ``(N,)``.
    group_ids
        1-D array of group labels, same length as *scores*.

    Returns
    -------
    int
        Index into the original arrays of the best row.
    """
    df = pd.DataFrame({"variant_index": np.arange(len(scores)), "group": group_ids, "score": scores})
    best_per_group = df.loc[df.groupby("group", sort=False)["score"].idxmax()]
    best_variant_index = cast(SupportsInt, best_per_group.loc[best_per_group["score"].idxmax(), "variant_index"])
    return int(best_variant_index)
