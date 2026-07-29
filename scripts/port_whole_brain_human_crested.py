"""Port the whole-brain human CRESTED (dilated_cnn) Keras model to a RegRex checkpoint.

The ``02.keras`` model predicts accessibility for the 386 whole-brain human ATAC
cell types. Target names (and their exact ordering) are recovered by rebuilding
the training AnnData with ``crested.import_bigwigs`` the same way
``analysis/model_training/train_crested_human_atac.py`` does, then reading
``adata.obs_names``.

Requires the optional 'crested' dependency group (TensorFlow):
    uv sync --group crested

Run:
    uv run --group crested python scripts/port_whole_brain_human_crested.py
"""

from __future__ import annotations

import os

# CRESTED / TensorFlow backend must be selected before keras is imported.
os.environ.setdefault("KERAS_BACKEND", "tensorflow")

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

# Reuse the porting helpers from the model_porting module.
sys.path.insert(0, str(Path(__file__).parent))
from model_porting import crested as porting  # noqa: E402

from regrex.models import load_model  # noqa: E402
from regrex.utils.logger import setup_logger  # noqa: E402
from regrex.utils.sequence_encoding import NUM_BASES  # noqa: E402

logger = setup_logger(__name__)

KERAS_MODEL_PATH = Path(
    "/s3_data/data/nelson/DNASeq-model/model-zoo/whole_brain/whole_brain_human_CRESted_package/24.keras"
)
DATA_DIR = Path("/s3_data/data/nelson/DNASeq-model/data/ATAC/whole_brain/human")
BIGWIGS_FOLDER = DATA_DIR
REGIONS_FILE = DATA_DIR / "consensus_peaks_250hw.bed"
GENOME_FASTA = Path("/s3_data/data/nelson/genomes/human/genome.fa")
CHROMSIZES_FILE = Path("/s3_data/data/nelson/genomes/human/genome.chrom.sizes")
CKPT_PATH = KERAS_MODEL_PATH.with_name("24_pytorch.ckpt")


def derive_target_names() -> list[str]:
    """Rebuild the training AnnData with CRESTED and return ``adata.obs_names``.

    Mirrors the ``crested.import_bigwigs(...)`` call in
    ``train_crested_human_atac.py`` so the class ordering matches training
    exactly. Only ``obs_names`` is needed here; downstream preprocessing
    (chromosome filtering, region widening, splits) acts on ``var`` and does
    not affect the cell-type ordering.
    """
    import crested  # noqa: PLC0415 — optional 'crested' dependency group

    crested.register_genome(crested.Genome(GENOME_FASTA))
    adata = crested.import_bigwigs(
        bigwigs_folder=str(BIGWIGS_FOLDER),
        regions_file=str(REGIONS_FILE),
        chromsizes_file=str(CHROMSIZES_FILE),
        target="mean",
        target_region_width=500,
    )
    logger.info(f"Rebuilt AnnData: {adata.shape[0]} cell types x {adata.shape[1]} regions")
    return adata.obs_names.tolist()


def main() -> None:
    target_names = derive_target_names()
    logger.info(f"Derived {len(target_names)} target names ({target_names[0]} ... {target_names[-1]})")

    # Port: infer the architecture from the weights, build the RegRex model, transfer weights.
    keras_model = porting.load_keras_model(KERAS_MODEL_PATH)
    if keras_model.output_shape[-1] != len(target_names):
        msg = f"Model outputs {keras_model.output_shape[-1]} classes but derived {len(target_names)} target names"
        logger.error(msg)
        raise ValueError(msg)

    architecture = porting.infer_architecture(keras_model)
    logger.info(f"Inferred architecture: {architecture}")
    ported = porting.get_porter(architecture)(keras_model, target_names)
    porting.verify_transfer(keras_model, ported)
    porting.validate(keras_model, ported, rel_tol=1e-2)

    torch.save(porting.build_lightning_checkpoint(ported, target_names), str(CKPT_PATH))
    logger.info(f"Saved checkpoint to {CKPT_PATH}")

    # Load it back with RegRex and run a forward pass as a sanity check.
    model = load_model(str(CKPT_PATH), device="cpu")
    seq = torch.randint(0, NUM_BASES, (1, model.input_length))  # integer-encoded DNA (B, L)
    with torch.no_grad():
        out = model(seq)
    logger.info(
        f"Loaded {type(model).__name__}: {len(model.target_names)} targets, "
        f"input_length={model.input_length}, output shape={tuple(out.shape)}"
    )


if __name__ == "__main__":
    main()
