import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import zarr

from regrex.data.storage.annotation_storage import resolve
from regrex.plotting import SIGNAL_COLORS, plot_distributions

# TODO: make it into a proper script to visualize different datasets
_ZARR_PATH = "/scratch1/basal_ganglia_overlap/dataset.zarr"
dataset = zarr.open(_ZARR_PATH, mode="r")
# read in the Homo_sapiens target data
targets = dataset["Homo_sapiens"]["target"][:]
# Compute statistics per cell type
stats_list = []
for cell_type_idx in range(targets.shape[2]):
    # Flatten across regions and bins to get all values for this cell type
    values = targets[:, :, cell_type_idx].flatten()

    stats_list.append(
        {
            "cell_type_idx": cell_type_idx,
            "min": values.min(),
            "max": values.max(),
            "mean": values.mean(),
            "median": np.median(values),
            "q25": np.percentile(values, 25),
            "q75": np.percentile(values, 75),
            "q95": np.percentile(values, 95),
            "q99": np.percentile(values, 99),
            "std": values.std(),
            "n_zeros": (values == 0).sum(),
            "n_nonzeros": (values != 0).sum(),
        }
    )

stats_df = pd.DataFrame(stats_list)

celltype_names = resolve(_ZARR_PATH, "Homo_sapiens", "tracks").read()["track_id"].tolist()
stats_df["cell_type_name"] = celltype_names

print(stats_df.head())
stats_df.to_csv("celltype_statistics.csv", index=False)

# Sample data for boxplot (all values would be too many points)
# Take a random sample of 10000 values per cell type for visualization
sample_size = 10000
boxplot_data = []
for cell_type_idx in range(targets.shape[2]):
    values = targets[:, :, cell_type_idx].flatten()
    if len(values) > sample_size:
        sampled = np.random.choice(values, size=sample_size, replace=False)
    else:
        sampled = values
    boxplot_data.append(sampled)

fig = plot_distributions(
    boxplot_data,
    [str(index + 1) for index in range(len(boxplot_data))],
    kind="box",
    colors=[SIGNAL_COLORS["predicted"]] * len(boxplot_data),
    showfliers=False,
    label_rotation=90 if targets.shape[2] > 20 else 0,
    xlabel="Cell Type Index",
    ylabel="Signal Value",
    title="Signal Distribution per Cell Type (mean per bin)",
    figsize=(7.2, 2.8),
)
ax = fig.axes[0]
ax.grid(axis="y", alpha=0.2, linewidth=0.5)

plt.tight_layout()
plt.savefig("celltype_boxplots.png", dpi=150, bbox_inches="tight")
plt.show()

# Alternative: violin plot (often better for comparing distributions)
fig = plot_distributions(
    boxplot_data,
    [str(index + 1) for index in range(len(boxplot_data))],
    kind="violin",
    colors=[SIGNAL_COLORS["predicted"]] * len(boxplot_data),
    showmeans=True,
    showmedians=True,
    xlabel="Cell Type Index",
    ylabel="Signal Value",
    title="Signal Distribution per Cell Type (violin plot)",
    figsize=(7.2, 2.8),
)
ax = fig.axes[0]
ax.grid(axis="y", alpha=0.2, linewidth=0.5)
plt.tight_layout()
plt.savefig("celltype_violinplots.png", dpi=150, bbox_inches="tight")
plt.show()

print("\nStatistics saved to: celltype_statistics.csv")
print("Boxplot saved to: celltype_boxplots.png")
print("Violin plot saved to: celltype_violinplots.png")
