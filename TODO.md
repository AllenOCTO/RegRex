
# TODOs and next steps

## Ultra-urgent tasks

* [ ] **Sanity check the dataset** - check if the signal values in the Zarr files are correctly aligned with the sequences.
* [x] **Create tiny dataset iwth `create_tiny_dataset.py`** - to facilitate quick testing of the training pipeline.
* [x] **Test the training pipeline**
* [x] **Write beaker scripts** - for running experiments on the cluster. (prototype)
* [ ] **Correct the running from checkpoint instructions** -- post lightning migration
* [ ] **Run experiments with scheduler** [in progress]
* [ ] **Run experiments -- single species, multi-species, conservation** - to ensure everything works end-to-end.

For this, since `zarr_build` is taking a long time to run, I will modify the train to match the dimension of targets to predictions, i.e., only predict the center 896 bins. This will be a temporary fix to get things running quickly. Later, I should implement that logic in the zarr building step, once I decide on the final dataset format.

## 🚨 High-priority next steps

These are immediate improvements that directly impact model performance or training stability.

* [x] **Increase dataset diversity:** Add single (non-orthologous) sequences to the training set — currently only orthologous windows are used.
* [ ] **Handle overlapping windows:** Add logic for overlapping regions in train/test splits.

* [ ] ~**Batch composition experiment:** Test whether including orthologous sequences in each batch improves model performance.~

Decided against for now to keep batches simpler. There are several issues that would be introduced by including orthologous sequences in each batch, such as - how do you compose batches when the number of orthologs varies per sequence? For example, from a component like this:

```code
component_123 = {
    "human": [45, 46, 47],  # 3 sequences
    "mouse": [102],         # 1 sequence
    "rat": [88, 89]         # 2 sequences
}
```

One can have multiple options for batch composition - would repeating exact samples be acceptable? How to handle the imbalance in representation? This could lead to overfitting on certain sequences or under-representation of others. For now, we will keep batches simpler and avoid these complications.

## 🔧 Medium- to long-term improvements

These require more development effort or design work but will improve scalability and maintainability.

* [ ] **Scaling to more species:**

  * Handle complex orthology graphs and dataset splits.
  * Explore mapping larger genomic regions and creating region-based train/test splits, with smaller windows aligned within them.

## Minor issues

* [x] Stop calling single-species mode 1, multi-species mode 2 — use clearer names like `single_species` and `multi_species`. Modes only matter for experimentation, not for code logic.
* [x] Fix the typos: it should be `species`, not `specie` (singular of species is still species). Make sure it's always `single-species` or `multi-species`.
* [x] **Numerical instability in variance calculation (GitHub Issue #14):** The MetricsAccumulator class that used the numerically unstable two-pass variance formula was removed during the PyTorch Lightning refactoring (commit 5dd4d59, Oct 2025). Current code uses numerically stable one-pass method in `pearson_correlation_per_sample_per_celltype`.

## 💭 Open questions and considerations

These are exploratory points or cleanup tasks that don’t block core progress but should be revisited.

* [ ] **Data format choice:** Is Zarr the best choice?
  * Current data volume may be small enough that a simpler format (e.g., HDF5) would suffice.

* [ ] **Repository organization:** The `scripts` directory is becoming cluttered — consider moving it to a separate repo.

## 🧬 Inference / prediction dataset

**Current setup (SingleSpecieDataset, MultiSpecieRandomDataset):**

* Assumes `targets` and `masks` exist in Zarr.
* Designed for training only.

**Next step:** Create a dedicated dataset class for inference/prediction.

**Requirements:**

* Loads sequences only (no targets/masks).
* Input options:

  * BED file + FASTA (most flexible)
  * Zarr file (reuse existing sequences)
* Returns dictionary: `{seq, chrom, start, end, index}`
* No dependency on `splits.pkl`.

Add a check if the model works with the data sequence length (i.e. is model dim compatible with dataset input size)
