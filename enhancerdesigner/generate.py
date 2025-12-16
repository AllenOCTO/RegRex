"""
Main script using Ledidi and Enformer and Hydra.
"""
# ---------------- Standard library ----------------
import inspect

# ---------------- Third-party libraries ------------
import hydra
from hydra.core.hydra_config import HydraConfig

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import wandb

from enformer_pytorch import from_pretrained, seq_indices_to_one_hot
from ledidi import ledidi
from ledidi.plot import plot_history
from omegaconf import DictConfig, ListConfig, OmegaConf
from tangermeme.predict import predict
from tangermeme.utils import random_one_hot

# ---------------- Local application ----------------
from enhancerdesigner.models.enformer import create_model
from enhancerdesigner.utils.logger import setup_logger


logger = setup_logger(__name__)

latin_to_common = {"Homo_sapiens": "human", "Callithrix_jacchus": "marmoset", "Macaca_mulatta": "macaque"}
improvement = 4.0

def species_str(species):
    if isinstance(species, list | ListConfig):
        return "_".join(sorted(latin_to_common.get(s, s) for s in species))

    return latin_to_common.get(species, species)

# --- helper utilities -----------------------------------------------------
def one_hot_to_seq(X_onehot: torch.Tensor):
    """
    Accepts:
      (4, L)
      (1, 4, L)
      (B, 4, L)
    Returns:
      str or list[str]
    """
    if X_onehot.dim() == 2:
        X = X_onehot.unsqueeze(0)
    elif X_onehot.dim() == 3:
        X = X_onehot
    else:
        raise ValueError(f"Unexpected shape {X_onehot.shape}")

    if X.shape[1] != 4:
        raise ValueError(f"Expected channel dim=4, got {X.shape}")

    table = np.array(list("ACGT"))
    seqs = []

    for x in X:
        idx = x.argmax(dim=0).cpu().numpy()
        seqs.append("".join(table[idx]))

    return seqs[0] if len(seqs) == 1 else seqs

def plot_predictions(y_orig: torch.Tensor, y_hat: torch.Tensor, targets: list, title="predictions"):
    """Return a matplotlib Figure comparing original and edited predictions for selected targets."""
    y_orig = y_orig.detach().cpu().numpy().ravel()
    y_hat = y_hat.detach().cpu().numpy().ravel()
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(len(targets))
    ax.plot(x, y_orig, marker="o", label="orig")
    ax.plot(x, y_hat, marker="o", label="designed")
    ax.set_xticks(x)
    ax.set_xticklabels([str(t) for t in targets], rotation=45)
    ax.set_ylabel("value")
    ax.set_title(title)
    ax.legend()
    plt.tight_layout()
    return fig


OmegaConf.register_new_resolver("species_str", species_str)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):

    """Main training function."""

    # Print config for debugging
    logger.info("Configuration:")
    logger.info(OmegaConf.to_yaml(cfg))


    # Instantiate model 
    logger.info(f"Initializing generator with {cfg.editor} and Oracle Model {cfg.model} ...")
    

    # --------------------- Initialize W&B ---------------------------------
    # Make sure WANDB_API_KEY is set in the environment or that you're logged in.
    
    # Use resolved config for logging
    resolved_cfg = OmegaConf.to_container(cfg, resolve=True)

    # init W&B
    wandb.init(
        project=cfg.logger.project,
        name=cfg.logger.name,
        config=resolved_cfg,
        reinit=True,
    )

    X = random_one_hot((1, 4, 2000), random_state=0).float()

    

    enformer = create_model(
        species_list=["Homo_sapiens"],
        target_names=[625],
        **cfg.model,
        )
    #print("ENFORMER WRAPPER FILE:", enformer.__class__.__module__)
    #print("ENFORMER WRAPPER SOURCE:", enformer.__class__)
    #print(inspect.getsource(enformer.forward))
    y_orig = predict(enformer, X)
    y_bar = torch.tensor([[improvement]])

    X_bar, history = ledidi(enformer, X, y_bar, l=0.001, verbose=True, return_history=True)
    y_hat = predict(enformer, X_bar)

    plt.rcParams.update({
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "lines.linewidth": 2,
    })
    import io

    ## Plot this history of changes
    plt.figure(figsize=(8, 5))
    plot_history(history)
    sns.despine(bottom=True, left=True)

    buf = io.StringIO()
    plt.savefig(buf, format="svg", bbox_inches="tight")
    plt.close()

    wandb.log({
        "ledidi/history": wandb.Html(buf.getvalue())
    })


    ## Plot the scaled input/output loss

    scaled_output_loss = np.array(history['output_loss']) * 10

    plt.figure(figsize=(5, 3))
    plt.plot(history['input_loss'], c='0.7', label="Input Loss")
    plt.plot(scaled_output_loss, c='0.3', label="Scaled Output Loss")
    plt.legend(fontsize=10)
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.xlim(0, 120)

    sns.despine(left=True, bottom=True)

    buf2 = io.StringIO()
    plt.savefig(buf2, format="svg", bbox_inches="tight")
    wandb.log({"ledidi/input_output_loss": wandb.Html(buf2.getvalue())})
    plt.close()         


    breakpoint()
    ## Plot y_hat distribution
    y1 = y_bar.numpy(force=True)[0, 0]
    y0 = y1 - improvement

    plt.figure(figsize=(6, 3))
    ax = plt.subplot(111)
    plt.title("Y Hat Distribution")
    plt.hist(y_hat, facecolor='0.5', edgecolor='0.5')
    plt.plot([y0, y0], [0, 15], label="Original Output", c='c')
    plt.plot([y1, y1], [0, 15], label="Desired Output", c='m', linestyle=(0, (2, 2)))

    plt.legend(loc=(1.01, 0.5))
    plt.xlabel("Predicted Log Counts")
    plt.ylabel("# Sequences")
    sns.despine(left=True)
    plt.grid(False)
    plt.setp(ax.spines.values(), linewidth=2, color='0.5')


    plt.tight_layout()
    seaborn.despine(left=True, bottom=True)

    buf = io.StringIO()
    plt.savefig(buf, bbox_inches="tight")
    plt.close()

    wandb.log({
        "ledidi/y_hat_distribution": wandb.Html(buf.getvalue())
    })

    breakpoint()
    wandb.finish()

    

    """
    # --------------------- Log simple numeric metrics ---------------------
    # Log per-target values and simple deltas
    y_orig_vals = y_orig.detach().cpu().numpy().ravel().tolist()
    y_hat_vals = y_hat.detach().cpu().numpy().ravel().tolist()
    delta_vals = (y_hat - y_orig).detach().cpu().numpy().ravel().tolist()

    # log per-target with keys like target/0/orig, target/0/edited
    for i, (o, h, d) in enumerate(zip(y_orig_vals, y_hat_vals, delta_vals)):
        wandb.log({f"target/{i}/orig": o, f"target/{i}/edited": h, f"target/{i}/delta": d})

    # Log aggregated metrics
    wandb.log({
        "design/mean_orig": float(np.mean(y_orig_vals)),
        "design/mean_edited": float(np.mean(y_hat_vals)),
        "design/mean_delta": float(np.mean(delta_vals)),
    })

    # --------------------- Build a W&B Table for human inspection -----------
    seq_orig_str = one_hot_to_seq(X)
    seq_designed_str = one_hot_to_seq(X_bar)

    # Table rows: original, designed, numeric arrays, requested y_bar
    table = wandb.Table(columns=["name", "sequence", "y_values", "y_target"])
    table.add_data("original", seq_orig_str, y_orig_vals, y_bar.detach().cpu().numpy().ravel().tolist())
    table.add_data("designed", seq_designed_str, y_hat_vals, y_bar.detach().cpu().numpy().ravel().tolist())
    wandb.log({"predictions_table": table})

    # --------------------- Log figure (matplotlib) -------------------------
    breakpoint()
    fig = plot_predictions(y_orig, y_hat, targets=enformer.target_names, title="Original vs Designed predictions")
    wandb.log({"predictions_plot": wandb.Image(fig)})
    plt.close(fig)

    # --------------------- Save FASTA as artifact (optional) ---------------
    # create a tiny FASTA-like file and upload as artifact
    fasta_text = f">original\n{seq_orig_str}\n>designed\n{seq_designed_str}\n"
    fasta_path = "designs.fasta"
    with open(fasta_path, "w") as fh:
        fh.write(fasta_text)

    artifact = wandb.Artifact("designed_sequences", type="sequences")
    artifact.add_file(fasta_path)
    wandb.log_artifact(artifact)

    # --------------------- Finish -----------------------------------------
    logger.info("W&B run finished, calling wandb.finish()")
    wandb.finish()
    """

if __name__ == "__main__":
    main()
