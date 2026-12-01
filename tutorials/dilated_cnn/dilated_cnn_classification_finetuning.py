# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Classifying enhancers by target cell class
#
# **Question:** can a pretrained accessibility model tell, from an enhancer's DNA alone,
# which broad class of cortical cells it drives expression in? We take enhancers that were
# validated in mouse cortex, each assigned the broad class of the cells it labelled:
# **glutamatergic**, **GABAergic** or **non-neuronal**, and turn the pretrained `BG-human-dilatedCNN`
# into a three-class classifier. It takes three calls:
#
# ```python
# model = rr.Model("dilated_cnn", checkpoint="BG-human-dilatedCNN", head="dilated_cnn_logits", data=data)
# result = rr.experiments.Training(model=model, data=data, task="sequence_classification", ...).run()
# result.model  # the classifier, with its best-by-validation weights
# ```
#
# **Expected result:** training only a new output layer (1,539 parameters) on 184 enhancers
# reaches a one-vs-rest AUROC of about **0.87** on 63 held-out enhancers, and a balanced
# accuracy of about 0.7 (chance is 0.33). Non-neuronal enhancers separate best from the
# rest; most errors confuse the two neuronal classes.
#
# **Requirements:** install RegRex. Training takes about a minute on a GPU or 7 minutes on
# a CPU. Downloads the public 25 MB
# [`BG-human-dilatedCNN`](https://huggingface.co/AllenInstitute/BG-human-dilatedCNN)
# checkpoint and a checksum-verified 0.15 MB table of enhancers.

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pooch
import torch

import regrex as rr
from regrex.data import SequenceData
from regrex.plotting import plot_heatmap, plot_roc
from regrex.training.metrics import MulticlassAUROCMetric, MulticlassBalancedAccuracyMetric

RUN_DIR = Path("outputs") / "enhancer_classification"  # move it away to run the page again

# %% [markdown]
# ## Load validated enhancers
#
# The table is Table S2 of
# [Ben-Simon, Hooper, Narayan et al. 2025](https://doi.org/10.1016/j.cell.2025.05.002)
# (cite them when you use the data), a suite of enhancer AAVs for cortical cell types, with
# each enhancer's tested genomic sequence added. Each enhancer was designed for one target
# population (`primary_tcp`, for example `L5_ET` or `Sst`), packaged into an AAV and
# scored by whether it labelled that population in mouse cortex (`labeling`).
#
# We keep the enhancers that labelled their target (`On_Target_strong` or `On_Target_weak`);
# for them, the target's broad `cell_class` is a validated label. A few inserts were tested
# under several IDs, so we keep one row per sequence. The `split` column assigns train,
# validation and test rows so that orthologous mouse and human versions of an enhancer
# always share a split. The
# [bundle README](https://regrex-data.s3.amazonaws.com/tutorial/cortical-enhancers/v1/README.md)
# records the sources and how the split was drawn.

# %%
path = pooch.retrieve(
    "https://regrex-data.s3.amazonaws.com/tutorial/cortical-enhancers/v1/cortical_enhancers.tsv.gz",
    known_hash="sha256:42fce06f7aba4506fa698115ff384f72320101a98293214d83afe8fa605454a8",
)
enhancers = pd.read_csv(path, sep="\t")
validated = enhancers["labeling"].str.startswith("On_Target", na=False) & enhancers["cell_class"].notna()
enhancers = enhancers[validated].drop_duplicates("sequence").reset_index(drop=True)
pd.crosstab(enhancers["cell_class"], enhancers["split"], margins=True)

# %% [markdown]
# ## Build the dataset
#
# The model reads 2,114 bp; the enhancers are 200 to 2,200 bp long (median 559 bp).
# `SequenceData` centres each sequence and fills both sides with the canonical padding
# value (`PADDING_INDEX`), which the model sees as an uninformative base; the one longer
# enhancer is centre-cropped. The label is stored as a one-hot target over the
# three classes, shaped `(enhancers, 1, 3)`, in the order given by `class_order`.
# `to_zarr` writes the dataset store that training reads.

# %%
CLASSES = ["Glutamatergic", "GABAergic", "Non-neuronal"]
INPUT_LENGTH = 2114  # BG-human-dilatedCNN input length; rr.Model checks it

seq = SequenceData(enhancers["sequence"].tolist(), INPUT_LENGTH).integer_encoded.numpy()
labels = enhancers["cell_class"].map(CLASSES.index).to_numpy()
data = rr.Data.from_arrays(
    seq,
    np.eye(len(CLASSES), dtype=np.float32)[labels][:, None, :],
    tracks=pd.DataFrame({"track_id": CLASSES}),
    sequences=enhancers[["enhancer_id", "split"]].rename(columns={"enhancer_id": "id"}),
    species="mouse_and_human",  # a label for this group of rows
    target_metadata={"target": {"kind": "categorical", "class_order": CLASSES}},
    sequence_roles={"split": "split"},
)
data = data.to_zarr(RUN_DIR / "cortical_enhancers.zarr").split("split")

# %% [markdown]
# ## Declare the classifier
#
# `BG-human-dilatedCNN` predicts chromatin accessibility in 59 human basal ganglia cell
# types. The `dilated_cnn_logits` head replaces its last layer with a new one that has one
# output per class and no output activation, so it returns the raw scores (logits) that
# the cross-entropy loss expects. The rest of the network keeps its pretrained weights.

# %%
model = rr.Model("dilated_cnn", checkpoint="BG-human-dilatedCNN", head="dilated_cnn_logits", data=data)

# %% [markdown]
# ## Train the new output layer
#
# The `sequence_classification` task trains with cross-entropy and reports multiclass
# AUROC, F1, MCC and balanced accuracy. With a checkpoint and a new head, the default is a
# **linear probe**: only the head trains, and the pretrained network stays frozen. We change:
#
# | Argument | Value | Why |
# | --- | --- | --- |
# | `max_epochs`, `learning_rate` | `30`, `1e-3` | Enough for 1,539 parameters to converge on 184 enhancers |
# | `augment` | `[]` | Keep each enhancer in its tested orientation |
# | `overrides` | see below | Warm the learning rate up over one epoch instead of the default 5,000 steps, train in 32-bit precision so CPUs run it too, keep one best checkpoint and log locally without W&B |
#
# `training.preview()` checks the setup against the data and task without building
# anything; its `stages` entry shows that only the `head` group trains.

# %%
BATCH_SIZE = 32
batches_per_epoch = (data.sequences["split"] == "train").sum() // BATCH_SIZE  # the last partial batch is dropped
training = rr.experiments.Training(
    model=model,
    data=data,
    task="sequence_classification",
    max_epochs=30,
    batch_size=BATCH_SIZE,
    learning_rate=1e-3,
    num_workers=0,
    augment=[],
    seed=0,
    output_dir=RUN_DIR / "run",
    overrides=[
        f"scheduler.total_iters={batches_per_epoch}",
        "trainer.precision=32",
        "trainer.devices=1",
        "trainer.enable_model_summary=false",
        "callbacks.model_checkpoint.save_top_k=1",
        "~logger",
    ],
)
training.preview()["stages"]

# %%
result = training.run()
pd.Series({name: float(value) for name, value in result.metrics.items() if name.startswith("val__")}, name="value")

# %% [markdown]
# These are the validation metrics of the last epoch. `result.model` holds the weights of
# the best epoch (lowest validation loss).
#
# ## Score the held-out enhancers
#
# The classifier takes integer-encoded sequences and returns one logit per class, shaped
# `(enhancers, 1, 3)`. AUROC is the mean one-vs-rest area under the ROC curve; balanced
# accuracy is the mean per-class recall, so the larger GABAergic class cannot dominate it.

# %%
test = data.select(sequences=data.sequences["split"] == "test")
classifier = result.model.module.cpu().eval()
with torch.inference_mode():
    logits = classifier(torch.as_tensor(test.seq())).float()
target = torch.as_tensor(test.target())

scores = {}
for name, metric in {"AUROC": MulticlassAUROCMetric(), "balanced accuracy": MulticlassBalancedAccuracyMetric()}.items():
    metric.update(logits, target)
    scores[name] = metric.compute().item()
pd.Series(scores, name=f"{len(test.sequences)} test enhancers").round(3)

# %%
probabilities = torch.softmax(logits[:, 0], dim=-1).numpy()
true_class = target[:, 0].argmax(dim=-1).numpy()
plot_roc(
    {name: (true_class == c, probabilities[:, c]) for c, name in enumerate(CLASSES)},
    title="Held-out enhancers, one class vs the rest",
)
plt.show()

# %% [markdown]
# Each curve ranks the held-out enhancers by the predicted probability of one class
# against all others. Non-neuronal enhancers (astrocyte, oligodendrocyte and endothelial)
# separate best, with an AUC of 0.91; glutamatergic and GABAergic reach 0.85 and 0.86.
#
# The confusion matrix assigns each enhancer to its most probable class. Each row is a true
# class, and the cells show the fraction of its enhancers assigned to each predicted class.

# %%
predicted_class = probabilities.argmax(axis=1)
confusion = pd.crosstab(
    pd.Categorical(np.array(CLASSES)[true_class], CLASSES),
    pd.Categorical(np.array(CLASSES)[predicted_class], CLASSES),
    normalize="index",
    dropna=False,
)
plot_heatmap(
    confusion.to_numpy(),
    row_labels=CLASSES,
    col_labels=CLASSES,
    annotate=True,
    vmin=0,
    vmax=1,
    colorbar_label="Fraction of true class",
    xlabel="Predicted class",
    ylabel="True class",
    title="Held-out enhancers",
    figsize=(4.5, 3.5),
)
plt.show()

# %% [markdown]
# Most errors fall between the two neuronal classes: 6 of the 21 glutamatergic enhancers
# are called GABAergic, and 5 of the 30 GABAergic ones glutamatergic. Neuronal enhancers
# are almost never called non-neuronal, but 3 of the 12 non-neuronal ones are called
# glutamatergic. The pretrained model learned its features from the basal ganglia, where
# few neurons are glutamatergic, which may limit how well they separate the two neuronal
# classes. With 12 to 30 test enhancers per class, each fraction moves by several points
# between seeds.
#
# ## Check the result
#
# These checks hold for this checkpoint, table and seed. They would fail if the classifier
# lost its signal or the class order were scrambled between the data and the model.

# %%
assert list(classifier.target_names) == CLASSES
assert logits.shape == (len(test.sequences), 1, len(CLASSES))
assert scores["AUROC"] > 0.8, f"test AUROC {scores['AUROC']:.3f} dropped"
assert scores["balanced accuracy"] > 0.6, f"test balanced accuracy {scores['balanced accuracy']:.3f} dropped"

# %% [markdown]
# ## Next steps
#
# * **Cross-validate.** With 63 test enhancers the scores move by a few hundredths between
#   seeds. The table's `fold` column holds five grouped folds (`split` is fold 0 as test
#   and fold 1 as validation); rebuild `split` from another fold to rotate the test set.
# * **Fine-tune the whole network.** Pass `freezing=None` to `Training` to update the
#   pretrained layers too. On these 184 enhancers it overfits and scores lower (test AUROC
#   about 0.77) than the linear probe.
# * **Ask another question.** Classify finer target populations (`primary_tcp`), or
#   predict whether an enhancer labelled its target at all (`labeling`) from all rows.
# * **Reuse the classifier.** `result.load_model("best")` rebuilds it from the checkpoint
#   file, as a later session would with `rr.Model.from_checkpoint(path)`;
#   `training.to_yaml("run.yaml")` writes the configuration for `python -m regrex.train`.
