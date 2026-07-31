# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: regrex
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Variant effect prediction: Enformer vs AlphaGenome
#
# This notebook compares SNP Activity Difference (SAD) between Enformer and
# AlphaGenome across five assay types (ChIP-TF, ChIP-histone, ATAC, DNase, CAGE)
# using Parkinson's disease GWAS variants as a test set.
#
# SAD for variant $v$ and track $k$ is:
#
# $$
# \text{SAD}_{v,k} = \sum_{t=1}^{T} \left( \hat{y}^{\text{ALT}}_{t,k} - \hat{y}^{\text{WT}}_{t,k} \right)
# $$
#
# where the sum runs over output bins $t$.
#
# ## How to read this tutorial
#
# Everything before the section titled "Load models" is data setup.
# The conceptual RegRex code for the tutorial begins at "Load models" and
# continues through the end of the notebook.
#
# **Before running:** download the Parkinson's disease GWAS variants:
#
# 1. Open https://www.ebi.ac.uk/gwas/efotraits/MONDO_0005180
# 2. Click **Export** and save the file as
#    `MONDO_0005180_associations_export.tsv` in the same directory as this
#    script (or update `GWAS_TSV_PATH` in the Configuration cell).
#
# The reference genome (hg38 FASTA) is downloaded automatically when
# `AUTO_DOWNLOAD_DATA=True`.
#
# **Hardware requirements:** both models require substantial GPU memory.
# This notebook was developed using an H100. CPU-only inference is too slow.

# %% [markdown]
# ## Setup
#
# _Imports and logging setup — hidden for brevity._

# %% tags=["hide-cell"]
from pathlib import Path
import gzip
import shutil
import urllib.request

import matplotlib
try:
    # Enable inline rendering when running inside a Jupyter notebook.
    get_ipython().run_line_magic("matplotlib", "inline")  # type: ignore[name-defined]
    from IPython.display import display
except (NameError, AttributeError):
    matplotlib.use("Agg")  # script mode: save to disk, don't display

    def display(*args, **kwargs):  # type: ignore[misc]  # noqa: ARG001
        pass

# Use the DejaVu Sans math font set (always bundled with matplotlib) to avoid
# warnings about missing STIX / Computer Modern fonts on systems where they are
# not installed.
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from pyfaidx import Fasta
from scipy.stats import spearmanr

from regrex.data.variant_data import VariantData, normalise_chrom, grouped_max_scores, top_variant_idx
from regrex.interpretation import plot_variant_effect, rescale_variant_effect_axes
from regrex.models.alphagenome import ALPHAGENOME_VARIANT_SCORING_INPUT_LENGTH, AlphaGenomeWrapper
from regrex.models.enformer import EnformerWrapper
from regrex.utils.logger import setup_logger
from regrex.utils.sequence_encoding import indices_to_onehot

logger = setup_logger("vep_comparison")

ALPHAGENOME_HF_REPO = "gtca/alphagenome_pytorch"

# %% [markdown]
# ## Configuration
#
# Set paths and runtime options before running. `GWAS_TSV_PATH` must point to
# your downloaded GWAS export; all other parameters have sensible defaults.

# %%
AUTO_DOWNLOAD_DATA = True

# Path to the GWAS Catalog Parkinson's disease associations export.
# Download from https://www.ebi.ac.uk/gwas/efotraits/MONDO_0005180
# (click Export) and save the file here, or update this path.
GWAS_TSV_PATH = "MONDO_0005180_associations_export.tsv"

# Reference genome FASTA location (auto-downloaded when missing and AUTO_DOWNLOAD_DATA=True)
FASTA_PATH = str(Path.home() / "genome" / "hg38.fa")

VCF_PATH = None  # Optional alternative input format
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 8
MAX_VARIANTS = None
REGION_ZOOM_BP = 5_000
SAD_NORMALIZATION_EPS = 1e-6

ASSAYS = ("chip_tf", "chip_histone", "atac", "dnase", "cage")
ENFORMER_ASSAY_KEYWORDS: dict[str, list[str]] = {
    # chip_tf / chip_histone both start from CHIP tracks; the build step splits them.
    "chip_tf": ["CHIP"],
    "chip_histone": ["CHIP"],
    "atac": ["ATAC"],
    "dnase": ["DNASE"],
    "cage": ["CAGE"],
}

# Resolve the tutorials/ directory regardless of whether we're running as a
# script (cwd = repo root, __file__ is defined) or a notebook (cwd = tutorials/).
try:
    _tutorial_root = Path(__file__).resolve().parent
except NameError:
    _cwd = Path.cwd()
    if _cwd.name == "tutorials":
        _tutorial_root = _cwd
    elif (_cwd / "tutorials").is_dir():
        _tutorial_root = _cwd / "tutorials"
    else:
        _tutorial_root = _cwd

DATA_DIR = _tutorial_root / "data" / "vep_comparison"
OUTPUT_DIR = _tutorial_root / "output" / "vep_comparison"
DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

logger.info("Device: %s", DEVICE)

# %% [markdown]
# ## Data provisioning helpers
#
# _Download and GWAS normalization helpers — hidden for brevity._

# %% tags=["hide-cell"]
def _download_file(url: str, destination: Path) -> Path:
    """Download URL to destination path if destination does not already exist."""
    if destination.exists():
        logger.info("Using cached file: %s", destination)
        return destination

    destination.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, destination)
    urllib.request.urlretrieve(url, str(destination))
    return destination


def _ensure_hg38_fasta(fasta_path: Path) -> Path:
    """Ensure hg38 FASTA and .fai index are available locally."""
    fasta_path = fasta_path.expanduser()
    fasta_path.parent.mkdir(parents=True, exist_ok=True)

    if not fasta_path.exists():
        gz_path = fasta_path.with_suffix(fasta_path.suffix + ".gz")
        _download_file(
            "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz",
            gz_path,
        )
        logger.info("Decompressing %s -> %s", gz_path, fasta_path)
        with gzip.open(gz_path, "rb") as src, open(fasta_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    fai_path = Path(str(fasta_path) + ".fai")
    if not fai_path.exists():
        logger.info("Building FASTA index: %s", fai_path)
        # Opening with pyfaidx triggers index creation if missing.
        _ = Fasta(str(fasta_path))

    return fasta_path



def _prepare_gwas_tsv(tsv_path: Path, output_dir: Path, fasta_path: Path) -> Path:
    """Normalize GWAS TSV schema and expand unknown ALT to all non-ref SNP ALTs."""
    df = pd.read_csv(tsv_path, sep="\t")
    expected_cols = {"CHR_ID", "CHR_POS", "STRONGEST SNP-RISK ALLELE"}

    if expected_cols.issubset(df.columns):
        normalized = df.copy()
    else:
        mondo_cols = {"locations", "riskAllele"}
        if not mondo_cols.issubset(df.columns):
            msg = (
                "GWAS TSV schema not recognized. Expected either "
                f"{sorted(expected_cols)} or {sorted(mondo_cols)}. "
                f"Found columns: {list(df.columns)}"
            )
            logger.error(msg)
            raise ValueError(msg)

        loc_split = df["locations"].astype(str).str.split(":", n=1, expand=True)
        normalized = df.copy()
        normalized["CHR_ID"] = loc_split[0]
        normalized["CHR_POS"] = pd.to_numeric(loc_split[1], errors="coerce")
        normalized["STRONGEST SNP-RISK ALLELE"] = normalized["riskAllele"].astype(str)

    # Keep rows with valid position and allele suffix like rs123-A or rs123-?.
    valid_pos = normalized["CHR_POS"].notna()
    valid_allele = normalized["STRONGEST SNP-RISK ALLELE"].str.match(r"^.+-[ACGT\?]$", na=False)
    filtered = normalized[valid_pos & valid_allele].copy()
    filtered["CHR_POS"] = filtered["CHR_POS"].astype(int)
    filtered["SNP_GROUP_ID"] = filtered["CHR_ID"].astype(str) + ":" + filtered["CHR_POS"].astype(str)

    fasta = Fasta(str(fasta_path))
    fasta_keys = set(fasta.keys())

    expanded_rows: list[pd.Series] = []
    n_unknown_alt = 0
    n_unknown_alt_expanded = 0
    n_unknown_alt_skipped = 0
    for _, row in filtered.iterrows():
        risk = str(row["STRONGEST SNP-RISK ALLELE"]).strip().upper()
        if not risk.endswith("-?"):
            row_copy = row.copy()
            row_copy["RESOLVED_FROM_UNKNOWN_ALT"] = False
            expanded_rows.append(row_copy)
            continue

        n_unknown_alt += 1
        chrom_key = normalise_chrom(str(row["CHR_ID"]).strip(), fasta_keys)
        pos_1based = int(row["CHR_POS"])
        if chrom_key is None or pos_1based <= 0:
            n_unknown_alt_skipped += 1
            continue

        ref_base = str(fasta[chrom_key][pos_1based - 1 : pos_1based]).upper()
        if ref_base not in {"A", "C", "G", "T"}:
            n_unknown_alt_skipped += 1
            continue

        rs_prefix = risk.rsplit("-", 1)[0]
        for alt in ("A", "C", "G", "T"):
            if alt == ref_base:
                continue
            row_copy = row.copy()
            row_copy["STRONGEST SNP-RISK ALLELE"] = f"{rs_prefix}-{alt}"
            row_copy["RESOLVED_FROM_UNKNOWN_ALT"] = True
            row_copy["UNKNOWN_ALT_REF_BASE"] = ref_base
            expanded_rows.append(row_copy)
            n_unknown_alt_expanded += 1

    filtered = pd.DataFrame(expanded_rows)

    if filtered.empty:
        msg = (
            "No variants with parseable position and usable risk alleles were found "
            "after normalizing MONDO trait export TSV."
        )
        logger.error(msg)
        raise ValueError(msg)

    out_path = output_dir / "normalized_trait_export.tsv"
    filtered.to_csv(out_path, sep="\t", index=False)
    logger.info(
        "Unknown ALT expansion: %d '?' rows -> %d concrete ALT rows (%d skipped)",
        n_unknown_alt,
        n_unknown_alt_expanded,
        n_unknown_alt_skipped,
    )
    logger.info("Normalized trait TSV: %d -> %d rows (%s)", len(df), len(filtered), out_path)
    return out_path


# %% [markdown]
# ## Provision inputs
#
# _Input resolution logic — hidden. Edit `GWAS_TSV_PATH` and `FASTA_PATH` in the Configuration cell above._

# %% tags=["hide-cell"]
def _resolve_input_files() -> tuple[Path, Path]:
    """Resolve (GWAS/VCF input, FASTA), downloading the FASTA when needed."""
    fasta_path = Path(FASTA_PATH).expanduser()

    if AUTO_DOWNLOAD_DATA:
        fasta_path = _ensure_hg38_fasta(fasta_path)
    elif not fasta_path.exists():
        msg = f"FASTA not found: {fasta_path}"
        logger.error(msg)
        raise FileNotFoundError(msg)

    if VCF_PATH is not None:
        vcf_path = Path(VCF_PATH).expanduser()
        if not vcf_path.exists():
            msg = f"VCF not found: {vcf_path}"
            logger.error(msg)
            raise FileNotFoundError(msg)
        return vcf_path, fasta_path

    # Fast path: prepared TSV already exists from a previous run.
    normalized_path = DATA_DIR / "normalized_trait_export.tsv"
    if normalized_path.exists():
        logger.info("Using cached normalized GWAS TSV: %s", normalized_path)
        return normalized_path, fasta_path

    # Resolve relative paths against CWD, the tutorials/ dir, and the repo root.
    local_gwas = Path(GWAS_TSV_PATH).expanduser()
    if not local_gwas.is_absolute():
        for base in (Path.cwd(), _tutorial_root, _tutorial_root.parent):
            candidate = base / GWAS_TSV_PATH
            if candidate.exists():
                local_gwas = candidate
                break

    if local_gwas.exists():
        logger.info("Using local GWAS TSV: %s", local_gwas)
        prepared_gwas = _prepare_gwas_tsv(local_gwas, DATA_DIR, fasta_path)
        return prepared_gwas, fasta_path

    msg = (
        f"GWAS TSV not found: {GWAS_TSV_PATH}\n"
        "Download the Parkinson's disease associations from "
        "https://www.ebi.ac.uk/gwas/efotraits/MONDO_0005180 "
        "(click Export) and save the file as "
        f"{GWAS_TSV_PATH} next to this script, or update GWAS_TSV_PATH."
    )
    logger.error(msg)
    raise FileNotFoundError(msg)


INPUT_PATH, FASTA_INPUT = _resolve_input_files()
logger.info("Resolved input path: %s", INPUT_PATH)
logger.info("Resolved FASTA path: %s", FASTA_INPUT)

# %% [markdown]
# ## Load models
#
# Both models are loaded from pretrained checkpoints. Running them side-by-side
# lets us ask whether their variant effect predictions agree — high concordance
# across two architecturally distinct models is a stronger signal of functional
# relevance than either model alone.

# %%
enformer = EnformerWrapper.from_pretrained()
enformer.to(DEVICE)
enformer.eval()
logger.info(
    "Enformer loaded: input_length=%d, output_bins=%d, human_tracks=%d",
    enformer.input_length,
    enformer.output_bins,
    len(enformer.target_names["human"]),
)

# %%
alphagenome = AlphaGenomeWrapper.from_pretrained(
    input_length=ALPHAGENOME_VARIANT_SCORING_INPUT_LENGTH,
    primary_modality="chip_tf",
    primary_resolution=128,
)
alphagenome.to(DEVICE)
alphagenome.eval()
logger.info("AlphaGenome loaded: input_length=%d", alphagenome.input_length)

# %% [markdown]
# ## Load AlphaGenome assay metadata
#
# _Track metadata loading with fallback logic — hidden for brevity._

# %% tags=["hide-cell"]
import importlib.resources as ilr

ag_track_names: dict[str, list[str]] = {assay: [] for assay in ASSAYS}

# Primary source of truth: alphagenome_pytorch built-in TrackMetadataCatalog.
try:
    from alphagenome_pytorch.named_outputs import TrackMetadataCatalog

    catalog = TrackMetadataCatalog.load_builtin("human")
    logger.info("Loaded AlphaGenome built-in metadata catalog for human")

    for assay in ASSAYS:
        tracks = catalog.get_tracks(assay, organism=0)
        ag_track_names[assay] = [t.track_name for t in tracks]
        logger.info("AlphaGenome %s tracks from built-in catalog: %d", assay, len(ag_track_names[assay]))

except Exception as exc:
    logger.warning("Could not load built-in AlphaGenome metadata catalog: %s", exc)

    # Secondary fallback: parquet bundled in site-packages if present.
    ag_data_dir = ilr.files("alphagenome_pytorch").joinpath("data")
    ag_candidates = [
        "track_metadata_human.parquet",
        "track_metadata.parquet",
        "tracks.parquet",
    ]
    ag_meta_path: Path | None = None
    for candidate in ag_candidates:
        candidate_path = Path(str(ag_data_dir.joinpath(candidate)))
        if candidate_path.exists():
            ag_meta_path = candidate_path
            break

    if ag_meta_path is not None:
        ag_meta = pd.read_parquet(ag_meta_path)
        for assay in ASSAYS:
            subset = ag_meta[ag_meta["output_type"].astype(str).str.lower() == assay.lower()]
            if "track_index" in subset.columns:
                subset = subset.sort_values("track_index")
            ag_track_names[assay] = subset["track_name"].tolist()
            logger.info("AlphaGenome %s tracks from parquet fallback: %d", assay, len(ag_track_names[assay]))

    else:
        logger.warning(
            "AlphaGenome track metadata not found in built-in catalog or local parquet. "
            "Will generate fallback track names from output shapes."
        )

# %% [markdown]
# ## Build Enformer assay groups
#
# _Track index construction — hidden for brevity._

# %% tags=["hide-cell"]
human_targets = enformer.target_names["human"]
enf_track_indices: dict[str, list[int]] = {}
enf_track_names: dict[str, list[str]] = {}

histone_tokens = ("H2A", "H2B", "H3K", "H4K")
for assay, keywords in ENFORMER_ASSAY_KEYWORDS.items():
    if assay == "chip_tf":
        # Keep only CHIP tracks that are NOT canonical histone marks.
        indices = [
            i for i, name in enumerate(human_targets)
            if "CHIP" in name.upper() and not any(tok in name.upper() for tok in histone_tokens)
        ]
    elif assay == "chip_histone":
        # Keep only CHIP tracks that ARE canonical histone marks.
        indices = [
            i for i, name in enumerate(human_targets)
            if "CHIP" in name.upper() and any(tok in name.upper() for tok in histone_tokens)
        ]
    else:
        indices = [
            i for i, name in enumerate(human_targets)
            if any(kw.upper() in name.upper() for kw in keywords)
        ]
    enf_track_indices[assay] = indices
    enf_track_names[assay] = [human_targets[i] for i in indices]
    logger.info("Enformer %s tracks: %d", assay, len(indices))

# %% [markdown]
# ## Load variants
#
# Sequences are extracted from the reference genome (hg38), centered on each
# variant position, and stored as integer-encoded tensors. Each model receives
# sequences matched to its own required input length.
#
# _`_load_variant_data` helper hidden for brevity._

# %% tags=["hide-cell"]
def _load_variant_data(input_length: int) -> VariantData:
    """Load variants from resolved input path (VCF or normalized GWAS TSV)."""
    if VCF_PATH is not None:
        return VariantData.from_vcf(
            vcf_path=INPUT_PATH,
            fasta_path=FASTA_INPUT,
            input_length=input_length,
            max_variants=MAX_VARIANTS,
        )
    return VariantData.from_tsv(
        tsv_path=INPUT_PATH,
        fasta_path=FASTA_INPUT,
        input_length=input_length,
        max_variants=MAX_VARIANTS,
    )

# %%
vd_enformer = _load_variant_data(enformer.input_length)
vd_alphagenome = _load_variant_data(alphagenome.input_length)

logger.info("Variants loaded — Enformer: %d, AlphaGenome: %d", len(vd_enformer), len(vd_alphagenome))
if len(vd_enformer) != len(vd_alphagenome):
    msg = (
        f"Variant counts differ: Enformer={len(vd_enformer)}, "
        f"AlphaGenome={len(vd_alphagenome)}"
    )
    logger.error(msg)
    raise ValueError(msg)

# %% [markdown]
# ## Compute SAD scores
#
# For each variant we run a forward pass on the reference (WT) and alternative
# (ALT) sequence, then sum the per-bin predictions across output bins to get a
# single scalar per track. The difference ALT − WT is the SAD score.
#
# We also compute a **normalized SAD**: dividing each delta by the absolute
# reference signal in the same region. This corrects for track-scale differences
# that would otherwise dominate cross-model comparisons.

# %%
# Enformer: run once across all human tracks, then subset by assay.
enf_sad_all_parts: list[np.ndarray] = []
enf_ref_all_parts: list[np.ndarray] = []
n_enf_batches = int(np.ceil(len(vd_enformer) / BATCH_SIZE))
log_every = max(1, n_enf_batches // 10)
logger.info("Enformer SAD: %d variants, %d batches", len(vd_enformer), n_enf_batches)
for _enf_batch_i, (wt_batch, alt_batch, _) in enumerate(vd_enformer.iter_batches(BATCH_SIZE)):
    if _enf_batch_i % log_every == 0 or _enf_batch_i == n_enf_batches - 1:
        logger.info("  Enformer batch %d/%d", _enf_batch_i + 1, n_enf_batches)
    n = len(wt_batch)
    seqs = torch.cat([wt_batch, alt_batch], dim=0).to(DEVICE)
    with torch.no_grad():
        out = enformer(seqs)["human"]
    out_sum = out.sum(dim=1)
    wt_sum = out_sum[:n].cpu().numpy()
    delta = (out_sum[n:] - out_sum[:n]).cpu().numpy()
    enf_ref_all_parts.append(wt_sum)
    enf_sad_all_parts.append(delta)

enf_sad_all = np.concatenate(enf_sad_all_parts, axis=0)
enf_ref_all = np.concatenate(enf_ref_all_parts, axis=0)
enf_sad: dict[str, np.ndarray] = {
    assay: enf_sad_all[:, enf_track_indices[assay]] for assay in ASSAYS
}
enf_ref: dict[str, np.ndarray] = {
    assay: enf_ref_all[:, enf_track_indices[assay]] for assay in ASSAYS
}

# AlphaGenome: request multiple assay heads in one call.
ag_sad_parts: dict[str, list[np.ndarray]] = {assay: [] for assay in ASSAYS}
ag_ref_parts: dict[str, list[np.ndarray]] = {assay: [] for assay in ASSAYS}
n_ag_batches = int(np.ceil(len(vd_alphagenome) / BATCH_SIZE))
log_every = max(1, n_ag_batches // 10)
logger.info("AlphaGenome SAD: %d variants, %d batches", len(vd_alphagenome), n_ag_batches)
for _ag_batch_i, (wt_batch, alt_batch, _) in enumerate(vd_alphagenome.iter_batches(BATCH_SIZE)):
    if _ag_batch_i % log_every == 0 or _ag_batch_i == n_ag_batches - 1:
        logger.info("  AlphaGenome batch %d/%d", _ag_batch_i + 1, n_ag_batches)
    n = len(wt_batch)
    seqs = torch.cat([wt_batch, alt_batch], dim=0).to(DEVICE)
    seqs_oh = indices_to_onehot(seqs).float()
    org_idx = torch.full((2 * n,), alphagenome.organism_index, dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        outputs = alphagenome.model(
            seqs_oh,
            org_idx,
            resolutions=(128,),
            heads=ASSAYS,
            channels_last=True,
        )

    for assay in ASSAYS:
        out = outputs[assay][128]
        out_sum = out.sum(dim=1)
        wt_sum = out_sum[:n].cpu().numpy()
        delta = (out_sum[n:] - out_sum[:n]).cpu().numpy()
        ag_ref_parts[assay].append(wt_sum)
        ag_sad_parts[assay].append(delta)

ag_sad: dict[str, np.ndarray] = {
    assay: np.concatenate(ag_sad_parts[assay], axis=0) for assay in ASSAYS
}
ag_ref: dict[str, np.ndarray] = {
    assay: np.concatenate(ag_ref_parts[assay], axis=0) for assay in ASSAYS
}

# Normalized SAD: delta divided by absolute reference signal in the same region.
# This reduces scale differences between models/tracks while keeping sign.
enf_sad_norm: dict[str, np.ndarray] = {
    assay: enf_sad[assay] / (np.abs(enf_ref[assay]) + SAD_NORMALIZATION_EPS)
    for assay in ASSAYS
}
ag_sad_norm: dict[str, np.ndarray] = {
    assay: ag_sad[assay] / (np.abs(ag_ref[assay]) + SAD_NORMALIZATION_EPS)
    for assay in ASSAYS
}

for assay in ASSAYS:
    if not ag_track_names[assay]:
        n_tracks = ag_sad[assay].shape[1]
        ag_track_names[assay] = [f"{assay}_track_{i}" for i in range(n_tracks)]
    logger.info(
        "%s SAD shapes — Enformer: %s | AlphaGenome: %s",
        assay,
        enf_sad[assay].shape,
        ag_sad[assay].shape,
    )

# %% [markdown]
# ## Variant effect distributions
#
# Before ranking variants, we verify the SAD distributions look healthy: most
# SNPs should be near-neutral (distribution centered near zero) with a heavy
# tail of potentially functional variants. A bimodal or skewed distribution
# can indicate data quality issues worth investigating before proceeding.

# %%
fig, axes = plt.subplots(len(ASSAYS), 2, figsize=(12, 3.5 * len(ASSAYS)))
axes = np.atleast_2d(axes)

for row_i, assay in enumerate(ASSAYS):
    for col_i, (sad_matrix, model_label) in enumerate([
        (enf_sad_norm[assay], "Enformer"),
        (ag_sad_norm[assay], "AlphaGenome"),
    ]):
        ax = axes[row_i, col_i]
        values = sad_matrix.ravel()
        median_val = float(np.median(values))

        # Clip x-axis at 1st–99th percentile so outliers don't compress the main body.
        x_lo, x_hi = np.percentile(values, [1.0, 99.0])
        x_pad = (x_hi - x_lo) * 0.05
        x_lo -= x_pad
        x_hi += x_pad
        bin_edges = np.linspace(x_lo, x_hi, 100)

        ax.hist(values, bins=bin_edges, color="steelblue", alpha=0.75)
        ax.axvline(0, color="black", linewidth=1.0, linestyle="--")
        ax.axvline(median_val, color="firebrick", linewidth=1.2, linestyle="-",
                   label=f"median = {median_val:.3f}")
        ax.set_yscale("log")
        ax.set_xlim(x_lo, x_hi)
        ax.set_xlabel("Normalized SAD")
        ax.set_ylabel("Count (log scale)")
        ax.set_title(f"{model_label} — {assay.upper()}")
        ax.legend(fontsize=9)

fig.suptitle("Variant effect distributions (signed normalized SAD)", y=1.02)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "variant_effect_distributions.png", dpi=150, bbox_inches="tight")
display(fig)

# %% [markdown]
# ## Per-assay model similarity
#
# We compare the max|SAD| per variant across Enformer and AlphaGenome for each
# assay type. High Spearman ρ indicates both models agree on which variants have
# the largest predicted effect — agreement across two architecturally distinct
# models is a stronger indicator of functional relevance than either alone.

# %%
enf_max = {assay: np.abs(enf_sad_norm[assay]).max(axis=1) for assay in ASSAYS}
ag_max = {assay: np.abs(ag_sad_norm[assay]).max(axis=1) for assay in ASSAYS}

if "SNP_GROUP_ID" in vd_enformer.metadata_df.columns:
    snp_group_ids = vd_enformer.metadata_df["SNP_GROUP_ID"].astype(str).to_numpy()
else:
    snp_group_ids = (
        vd_enformer.metadata_df["chrom"].astype(str) + ":" + vd_enformer.metadata_df["pos"].astype(str)
    ).to_numpy()


fig, axes = plt.subplots(1, len(ASSAYS), figsize=(5 * len(ASSAYS), 4.5))
axes = np.atleast_1d(axes)

for ax, assay in zip(axes, ASSAYS):
    paired = pd.DataFrame(
        {
            "enf": grouped_max_scores(enf_max[assay], snp_group_ids),
            "ag": grouped_max_scores(ag_max[assay], snp_group_ids),
        }
    ).dropna()
    x = np.log1p(paired["enf"].to_numpy())
    y = np.log1p(paired["ag"].to_numpy())
    rho, _ = spearmanr(x, y)

    ax.scatter(x, y, alpha=0.45, s=16, linewidths=0)
    ax.set_xlabel("Enformer log1p max|SAD|")
    ax.set_ylabel("AlphaGenome log1p max|SAD|")
    ax.set_title(f"{assay.upper()} — Spearman ρ={rho:.2f}")

fig.suptitle("Cross-model variant-effect concordance by assay", y=1.02)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "cross_model_assay_scatter.png", dpi=150, bbox_inches="tight")
display(fig)

# Reuse top-track indices from effect-size ranking for downstream region plots.
ASSAY = "chip_tf"
ASSAY_LABEL = ASSAY.replace("_", " ").upper()
enf_top_track_local = int(np.argmax(np.abs(enf_sad_norm[ASSAY]).mean(axis=0)))
ag_top_track_local = int(np.argmax(np.abs(ag_sad_norm[ASSAY]).mean(axis=0)))

# %% [markdown]
# ## Top concordant variants across assays
#
# Variants are ranked by a joint score: the sum of max|SAD| across all five
# assay types and both models. Variants that rank highly here are predicted as
# functionally relevant by both models across multiple assay types — the most
# compelling candidates for follow-up.

# %%
meta_df = vd_enformer.metadata_df.copy()
meta_df["variant_index"] = np.arange(len(meta_df))
for assay in ASSAYS:
    meta_df[f"enf_{assay}"] = enf_max[assay]
    meta_df[f"ag_{assay}"] = ag_max[assay]

meta_df["joint_score"] = sum(meta_df[f"enf_{assay}"] + meta_df[f"ag_{assay}"] for assay in ASSAYS)
group_col = "SNP_GROUP_ID" if "SNP_GROUP_ID" in meta_df.columns else None
if group_col is not None:
    # For SNPs expanded from '?' alleles, keep the ALT with largest joint effect.
    meta_df = (
        meta_df.sort_values("joint_score", ascending=False)
        .drop_duplicates(subset=[group_col], keep="first")
        .reset_index(drop=True)
    )
else:
    meta_df = meta_df.sort_values("joint_score", ascending=False).reset_index(drop=True)

display_cols = (
    ["chrom", "pos", "ref", "alt"]
    + [f"enf_{assay}" for assay in ASSAYS]
    + [f"ag_{assay}" for assay in ASSAYS]
    + ["joint_score"]
)

logger.info("Top 10 variants by joint score across all assays and both models:")
meta_df.head(10)[display_cols]

# %% [markdown]
# ## Genomic region plots around a top SNP (CHIP TF)
#
# Aggregate SAD scores tell us *which* variants matter; genomic region plots
# show *how* and *where* the effect manifests. For each model we visualise the
# WT and ALT track signals across the prediction window, plus the delta track,
# for the top CHIP TF variant selected by that model.
#
# Two views are produced per model:
#
# - **Zoomed (~5 kb)** — focuses on the local chromatin context around the SNP.
# - **Full window** — shows the complete model prediction span, useful for
#   identifying long-range effects or checking whether the signal is genuinely
#   centred on the variant.

# %% tags=["hide-cell"]
def _enformer_ref_alt_bins(idx: int, global_track_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Return WT and ALT per-bin predictions for one Enformer variant and track.

    Runs a single forward pass for the WT and ALT sequences at *idx*, then
    returns the 1-D bin arrays for *global_track_idx* (index into the full
    Enformer human track list, not the assay-local index).

    Args:
        idx: Row index into ``vd_enformer``.
        global_track_idx: Index into the full Enformer human track list.

    Returns:
        Tuple of ``(wt_bins, alt_bins)``, each shape ``(output_bins,)``.
    """
    wt = vd_enformer.wt_sequences[idx : idx + 1].to(DEVICE)
    alt = vd_enformer.alt_sequences[idx : idx + 1].to(DEVICE)
    with torch.no_grad():
        wt_out = enformer(wt)["human"][0, :, global_track_idx]
        alt_out = enformer(alt)["human"][0, :, global_track_idx]
    return wt_out.cpu().numpy(), alt_out.cpu().numpy()


def _alphagenome_ref_alt_bins(idx: int, assay: str, track_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """Return WT and ALT per-bin predictions for one AlphaGenome variant and track.

    Runs two forward passes (WT and ALT) requesting only the given *assay* head
    at 128 bp resolution.  Returns the 1-D bin arrays for *track_idx* within
    that assay.

    Args:
        idx: Row index into ``vd_alphagenome``.
        assay: Assay head name, e.g. ``"chip_tf"``.
        track_idx: Index within the assay head output (0-based).

    Returns:
        Tuple of ``(wt_bins, alt_bins)``, each shape ``(output_bins,)``.
    """
    wt = vd_alphagenome.wt_sequences[idx : idx + 1].to(DEVICE)
    alt = vd_alphagenome.alt_sequences[idx : idx + 1].to(DEVICE)
    wt_oh = indices_to_onehot(wt).float()
    alt_oh = indices_to_onehot(alt).float()
    org = torch.full((1,), alphagenome.organism_index, dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        wt_out = alphagenome.model(
            wt_oh,
            org,
            resolutions=(128,),
            heads=(assay,),
            channels_last=True,
        )[assay][128][0, :, track_idx]
        alt_out = alphagenome.model(
            alt_oh,
            org,
            resolutions=(128,),
            heads=(assay,),
            channels_last=True,
        )[assay][128][0, :, track_idx]
    return wt_out.cpu().numpy(), alt_out.cpu().numpy()


def _plot_model_variant(
    *,
    model_label: str,
    variant_idx: int,
    vd: VariantData,
    wt_bins: np.ndarray,
    alt_bins: np.ndarray,
    bin_size: int,
    track_name: str,
    out_prefix: str,
) -> None:
    """Produce and save zoomed and full-window variant effect plots.

    Derives prediction window coordinates from the variant position and input
    sequence length, delegates rendering to :func:`plot_variant_effect`, then
    applies :func:`rescale_variant_effect_axes` so the y-axis limits reflect
    local signal rather than the global maximum.

    Two PNG files are written to ``OUTPUT_DIR``:

    * ``{out_prefix}_zoom.png`` — ``REGION_ZOOM_BP`` bp centred on the variant.
    * ``{out_prefix}_full.png`` — the full model prediction window.

    Args:
        model_label: Display name used in plot titles (e.g. ``"Enformer"``).
        variant_idx: Row index into *vd*.
        vd: :class:`VariantData` container the variant belongs to.
        wt_bins: WT per-bin predictions, shape ``(output_bins,)``.
        alt_bins: ALT per-bin predictions, same shape as *wt_bins*.
        bin_size: Genomic bp per output bin.
        track_name: Track label shown in the figure title.
        out_prefix: Filename stem for the saved PNG files.
    """
    row = vd.metadata_df.iloc[variant_idx]
    chrom = str(row["chrom"])
    pos_1based = int(row["pos"])
    ref_base = str(row["ref"])
    alt_base = str(row["alt"])

    input_span = int(vd.wt_sequences.shape[1])
    input_window_start = max(0, (pos_1based - 1) - input_span // 2)
    input_window_end = input_window_start + input_span

    # Plot in the model's actual prediction coordinate span inferred from
    # returned bins, not wrapper metadata (which can be stale).
    pred_span_bp = int(len(wt_bins) * bin_size)
    if pred_span_bp <= 0:
        msg = f"Invalid prediction span: n_bins={len(wt_bins)}, bin_size={bin_size}"
        logger.error(msg)
        raise ValueError(msg)

    input_span_bp = input_window_end - input_window_start
    if input_span_bp < pred_span_bp:
        msg = f"Input span ({input_span_bp}) is smaller than prediction span ({pred_span_bp})"
        logger.error(msg)
        raise ValueError(msg)

    # Model outputs represent a centered crop of the input sequence window.
    pred_window_start = input_window_start + (input_span_bp - pred_span_bp) // 2
    pred_window_end = pred_window_start + pred_span_bp

    variant_0based = pos_1based - 1
    if not (pred_window_start <= variant_0based < pred_window_end):
        msg = (
            f"Variant position {variant_0based} outside prediction span "
            f"[{pred_window_start}, {pred_window_end}) for {model_label}"
        )
        logger.error(msg)
        raise ValueError(msg)
    pred_var_offset = variant_0based - pred_window_start

    half_zoom = REGION_ZOOM_BP // 2
    plot_start = max(pred_window_start, variant_0based - half_zoom)
    plot_end = min(pred_window_end, variant_0based + half_zoom)

    # Zoomed ~5 kb view
    fig = plot_variant_effect(
        chrom=chrom,
        window_start=pred_window_start,
        window_end=pred_window_end,
        var_pos=pred_var_offset,
        ref_base=ref_base,
        alt_allele=alt_base,
        wt_bins=wt_bins,
        alt_bins=alt_bins,
        bin_size=bin_size,
        title="\n".join(
            [
                f"{model_label} {ASSAY_LABEL} (top {model_label} variant)",
                f"{chrom}:{pos_1based} {ref_base}>{alt_base}",
            ]
        ),
        plot_start=plot_start,
        plot_end=plot_end,
    )
    if fig._suptitle is not None:
        fig._suptitle.set_y(1.0)
        fig._suptitle.set_fontsize(16)
    rescale_variant_effect_axes(
        fig,
        wt_bins,
        alt_bins,
        window_start=pred_window_start,
        window_end=pred_window_end,
        plot_start=plot_start,
        plot_end=plot_end,
        bin_size=bin_size,
    )
    fig.savefig(OUTPUT_DIR / f"{out_prefix}_zoom.png", dpi=150, bbox_inches="tight")
    display(fig)

    # Full model window view
    fig = plot_variant_effect(
        chrom=chrom,
        window_start=pred_window_start,
        window_end=pred_window_end,
        var_pos=pred_var_offset,
        ref_base=ref_base,
        alt_allele=alt_base,
        wt_bins=wt_bins,
        alt_bins=alt_bins,
        bin_size=bin_size,
        title="\n".join(
            [
                f"{model_label} {ASSAY_LABEL} (full window)",
                f"{chrom}:{pos_1based} {ref_base}>{alt_base}",
            ]
        ),
    )
    if fig._suptitle is not None:
        fig._suptitle.set_y(1.0)
        fig._suptitle.set_fontsize(16)
    rescale_variant_effect_axes(
        fig,
        wt_bins,
        alt_bins,
        window_start=pred_window_start,
        window_end=pred_window_end,
        plot_start=pred_window_start,
        plot_end=pred_window_end,
        bin_size=bin_size,
        signal_percentile=100.0,
    )
    fig.savefig(OUTPUT_DIR / f"{out_prefix}_full.png", dpi=150, bbox_inches="tight")
    display(fig)

# %%
ASSAY = "chip_tf"
enf_track_local = enf_top_track_local
ag_track_local = ag_top_track_local
enf_track_global = enf_track_indices[ASSAY][enf_track_local]

enf_variant_idx = top_variant_idx(enf_max[ASSAY], snp_group_ids)
ag_variant_idx = top_variant_idx(ag_max[ASSAY], snp_group_ids)

enf_track_name = enf_track_names[ASSAY][enf_track_local]
ag_track_name = ag_track_names[ASSAY][ag_track_local]

enf_wt_bins, enf_alt_bins = _enformer_ref_alt_bins(enf_variant_idx, enf_track_global)
ag_wt_bins, ag_alt_bins = _alphagenome_ref_alt_bins(ag_variant_idx, ASSAY, ag_track_local)

_plot_model_variant(
    model_label="Enformer",
    variant_idx=enf_variant_idx,
    vd=vd_enformer,
    wt_bins=enf_wt_bins,
    alt_bins=enf_alt_bins,
    bin_size=enformer.bin_size,
    track_name=enf_track_name,
    out_prefix="region_plot_enformer_chip_tf",
)

_plot_model_variant(
    model_label="AlphaGenome",
    variant_idx=ag_variant_idx,
    vd=vd_alphagenome,
    wt_bins=ag_wt_bins,
    alt_bins=ag_alt_bins,
    bin_size=alphagenome.bin_size,
    track_name=ag_track_name,
    out_prefix="region_plot_alphagenome_chip_tf",
)

# %% [markdown]
# ## Save outputs
#
# Results are written to `OUTPUT_DIR`: a TSV of per-variant scores for
# inspection in a spreadsheet or downstream analysis, and per-assay `.npy`
# arrays containing the full SAD matrices for programmatic use.

# %%
meta_df.to_csv(OUTPUT_DIR / "vep_comparison.tsv", sep="\t", index=False)
for assay in ASSAYS:
    np.save(OUTPUT_DIR / f"enformer_sad_{assay}.npy", enf_sad[assay])
    np.save(OUTPUT_DIR / f"alphagenome_sad_{assay}.npy", ag_sad[assay])

logger.info("Saved outputs to %s", OUTPUT_DIR)
