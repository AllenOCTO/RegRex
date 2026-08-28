"""
Interpretability analysis: understand what a trained model has learned.

Runs one interpretation task per invocation. Available tasks:

- **contributions** — gradient or DeepLIFT attribution scores
- **seqlets** — motif discovery from attribution scores (TF-MoDISco)
- **saturation_mutagenesis** — in silico mutagenesis at every position
- **marginalization** — test effect of inserting motifs
- **genomic_region** — visualize predictions and annotations at a genomic locus

Usage examples::

    # Gradient-based contribution scores
    uv run python regrex/interpret.py \\
        task=contributions \\
        data.file_path=my_enhancers.tsv \\
        contributions.n_sequences=10

    # Seqlet discovery with tangermeme
    uv run python regrex/interpret.py \\
        task=seqlets \\
        data.file_path=my_enhancers.tsv \\
        seqlets.motifs_file=data/motifs/JASPAR2024.meme

    # Saturation mutagenesis
    uv run python regrex/interpret.py \\
        task=saturation_mutagenesis \\
        data.file_path=my_enhancers.tsv

    # Contribution scores from a FASTA file
    uv run python regrex/interpret.py \\
        task=contributions \\
        data=inference/fasta \\
        data.file_path=my_sequences.fa
"""

import os

import hydra
import matplotlib
from dotenv import load_dotenv
from omegaconf import DictConfig

from regrex.inference_tasks.interpretation import run_interpretation

matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))


@hydra.main(version_base=None, config_path="../conf", config_name="config_interpret")
def main(cfg: DictConfig) -> None:
    """Run an interpretability analysis task."""
    load_dotenv()
    run_interpretation(cfg)


if __name__ == "__main__":
    main()
