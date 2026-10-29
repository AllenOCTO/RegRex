# Changelog

## Unreleased

### ⚠ BREAKING CHANGES

* **data storage:** responsibilities previously implemented in
    `regrex.data.storage.dataset_store` now have dedicated owners. Update deep imports
    and monkeypatch targets using the mapping below; `dataset_store` does not re-export
    these implementations.

    | Symbols previously in `regrex.data.storage.dataset_store` | New owner |
    | --- | --- |
    | `Rows`, `validate_species_arrays`, `stored_shift_pad`, `model_input_length`, `read_seq`, `is_target_array_name`, `target_array_names`, `target_array`, `read_target`, `validate_sequence_input`, `validate_target_inputs`, `write_species_arrays` | `regrex.data.storage.store_arrays` |
    | `SEQUENCE_HASH_VARIABLE`, `DUPLICATE_SEQUENCE_POLICY_ATTR`, `DuplicateSequencePolicy`, `SEQUENCE_HASH_BATCH_BYTES`, `check_sequence_integrity` and private hashing/duplicate-policy helpers | `regrex.data.storage.sequence_integrity` |
    | `ANNOTATION_CHUNK_ROWS`, `AnnotationStatus`, `AnnotationRef`, `annotation_label`, `check_store_alignment`, `check_entry`, `require_present`, `variable_names`, `resolve`, `publish`, `publish_many` and private annotation readers/writers | `regrex.data.storage.annotation_storage` |

    Store opening, schema/layout checks, species lookup and inventory records remain in
    `dataset_store`. `ValidationSession` and `ValidationReport` remain in
    `validation_session`; `annotations` remains the schema layer and `annotation_access`
    remains the convenience API. Top-level public imports remain stable, and existing
    datasets require **no schema migration**. Hash serialization, duplicate diagnostics,
    read bounds, verification opt-outs, certificate invalidation and publication ordering
    are unchanged. Publication still stages and verifies candidates before switching
    the inventory and cleaning up superseded generations.

* **data:** deep imports and Hydra `_target_` paths now follow package ownership.
    Top-level public imports from `regrex.data` and `regrex` remain stable and refer
    to the same implementations. Existing datasets require **no schema migration**:
    arrays, annotations, masks, target geometry, hashes and validation semantics are unchanged.
    Removed deep paths have no forwarding modules or aliases.

    For each module below, replace `regrex.data.<module>` with the new prefix plus
    the same module name; keep the imported symbol or Hydra class suffix unchanged.

    | Old modules under `regrex.data` | New prefix |
    | --- | --- |
    | `base`, `sequence_data`, `genomic_data`, `variant_data`, `labeled_sequence_data`, `regression_sequence_data`, `sequences`, `synthetic` | `regrex.data.inputs.` |
    | `dataset`, `dataset_store`, `annotations`, `annotation_access`, `data_view`, `memory_store`, `store_assembly`, `store_export`, `target_storage`, `validation`, `validation_session` | `regrex.data.storage.` |
    | `zarr_dataset`, `lightning_datamodule`, `sequence_table`, `sequence_classification`, `sequence_regression`, `augmentations` | `regrex.data.loading.` |
    | `table_source`, `table_preparation`, `table_export`, `mpra_preparation`, `splitters`, `orthology`, `bigwig_signal`, `bigwig_backend`, `zarr_build`, `tfr_to_zarr`, `target_conversion` | `regrex.data.preparation.` |
    | `target_geometry`, `target_processing`, `target_transforms` | `regrex.data.targets.` |

    Two helpers have more specific owners:

    | Before | After |
    | --- | --- |
    | `regrex.data.target_conversion.one_hot_targets` | `regrex.data.targets.encoding.one_hot_targets` |
    | `regrex.data.specificity.compute_specificity` | `regrex.data.storage.specificity.compute_specificity` |
    | Numerical functions and `score_specificity` in `regrex.data.specificity` | `regrex.data.targets.specificity` |

    For example, update `_target_: regrex.data.lightning_datamodule.ZarrDataModule`
    to `_target_: regrex.data.loading.lightning_datamodule.ZarrDataModule`, and
    `python -m regrex.data.zarr_build` to `python -m regrex.data.preparation.zarr_build`.
    Update custom configs, scripts and monkeypatch targets as well as Python imports.
    The `borzoi_targets/` and `enformer_targets/` resources remain under `regrex/data/`;
    their resource lookup anchor remains `regrex.data`.

* **api:** `regrex.TrainingExperiment`, the contract-only scaffold whose every method raised
  `NotImplementedError`, is removed. `regrex.experiments.Training` is the one training entry point:
  it composes, previews, exports and runs a training. `TrainingResult` and `TrainingStageResult` stay in `regrex`.

* **models:** DilatedCNN geometry now uses the same names as every other model:
  `input_length` and `output_bins`. The `create_dilated_cnn` factory, the `DilatedCNN`
  constructor and `conf/model/{dilated_cnn,crested}.yaml` use these names.

  | Before          | After          |
  | --------------- | -------------- |
  | `seq_len`       | `input_length` |
  | `output_length` | `output_bins`  |

  Outputs, shapes and architecture are unchanged for equivalent values. Update custom
  YAML files and command-line overrides (for example `model.seq_len=500` becomes
  `model.input_length=500`).

  DilatedCNN Lightning checkpoints saved before this change cannot be loaded; they fail with
  `DilatedCNN.__init__() got an unexpected keyword argument 'seq_len'`. Convert
  each one once with the script below. It renames the keys in every DilatedCNN
  `model_config` (plain or OmegaConf) in the checkpoint's `hyper_parameters`, leaves
  weights and config types untouched and writes a new file; the original is never modified.

  ```python
  import sys
  from pathlib import Path

  import torch
  from omegaconf import DictConfig, ListConfig, OmegaConf

  RENAMES = {"seq_len": "input_length", "output_length": "output_bins"}
  TARGETS = {"regrex.models.dilated_cnn.create_dilated_cnn", "regrex.models.dilated_cnn.DilatedCNN"}


  def rename(node, old, new):
      """Rename ``old`` to ``new`` in ``node``, keeping an OmegaConf node's own flags."""
      if not isinstance(node, DictConfig):
          node[new] = node.pop(old)
          return
      flags = {flag: node._get_node_flag(flag) for flag in ("struct", "readonly")}
      OmegaConf.set_struct(node, False)
      OmegaConf.set_readonly(node, False)
      try:
          node[new] = node.pop(old)
      finally:
          OmegaConf.set_struct(node, flags["struct"])
          OmegaConf.set_readonly(node, flags["readonly"])


  def convert(node):
      """Return the number of DilatedCNN configs renamed in ``node`` (modified in place)."""
      count = 0
      if isinstance(node, (dict, DictConfig)):
          if node.get("_target_") in TARGETS:
              renamed = [old for old in RENAMES if old in node]
              for old in renamed:
                  if RENAMES[old] in node:
                      raise ValueError(f"config has both {old!r} and {RENAMES[old]!r}: {node}")
                  rename(node, old, RENAMES[old])
              count += bool(renamed)
          count += sum(convert(node[key]) for key in list(node.keys()))
      elif isinstance(node, (list, ListConfig)):
          count += sum(convert(value) for value in node)
      return count


  src, dst = Path(sys.argv[1]), Path(sys.argv[2])
  if dst.exists() or dst.resolve() == src.resolve():
      raise SystemExit(f"refusing to overwrite {dst}; choose a new output path")
  checkpoint = torch.load(src, map_location="cpu", weights_only=False)
  if convert(checkpoint.get("hyper_parameters", {})) == 0:
      raise SystemExit(f"{src} has no DilatedCNN config with old geometry keys; nothing to convert")
  torch.save(checkpoint, dst)
  ```

  Run it as `python convert_dilated_cnn.py old.ckpt new.ckpt`, then check that
  `regrex.models.model_zoo.load_model("new.ckpt")` loads and gives the same predictions as
  before. A finetuned checkpoint rebuilds its backbone from
  `finetuning_config.pretrained_model`: a zoo name loads the converted zoo weights, but a
  local path or Hugging Face repository ID must point at a converted backbone.

* **models:** the four DilatedCNN zoo models load converted checkpoints from private
  `-v2` Hugging Face repositories. Zoo names and `conf/checkpoint/` names are unchanged.

  | Zoo name                | Repository                                  |
  | ----------------------- | ------------------------------------------- |
  | `BG-human-dilatedCNN`   | `AllenInstitute/BG-human-dilatedCNN-v2`     |
  | `BG-macaque-dilatedCNN` | `AllenInstitute/BG-macaque-dilatedCNN-v2`   |
  | `DeepBICCN`             | `AllenInstitute/DeepBICCN-v2`               |
  | `DeepBICCN2`            | `AllenInstitute/DeepBICCN2-v2`              |

  The original repositories are unchanged, so earlier releases keep loading the original
  checkpoints. Rollout, for each repository:

  1. Download the original `.ckpt`, keep a backup and record its SHA-256.
  2. Convert it with the script above and record the output SHA-256.
  3. Check that the converted file loads with this release and matches the original's
     predictions on the same inputs.
  4. Create a private `-v2` repository in the same organization. Upload the
     converted file as the repository's only `.ckpt`, with the other files unchanged.
  5. Check that `load_model("<zoo name>")` loads from the `-v2` repository.

  Rollback: code and checkpoints go back together. Install the previous release, or revert
  this whole change; its code and repository references load the untouched originals.
  Reverting only the repository references does not work, because this release's code
  cannot load original-format checkpoints. To keep this release's code, keep the converted
  `-v2` checkpoints. A later release moves the converted checkpoints back to the original
  repository names.

* **models:** finetuning head blocks (`finetuning.adapter`, `conf/head/*.yaml`) name the head
  class in `_target_` and, optionally, the backbone cut point it attaches at in `attach`
  (default `output`, the whole model). One shared head builder,
  `regrex.models.head_builder.attach_head`, builds every head for the CLI and later for the
  Python API. `get_adapter_for_model` and `model_type` are removed.

  | Before (`model_type`) | After (`_target_`)                                                       |
  | --------------------- | ------------------------------------------------------------------------ |
  | `enformer`            | `regrex.models.head_adapters.EnformerAdapter`                            |
  | `borzoi`              | `regrex.models.head_adapters.BorzoiAdapter`                              |
  | `alphagenome`         | `regrex.models.head_adapters.AlphaGenomeAdapter`                         |
  | `dilated_cnn`         | `regrex.models.head_adapters.DilatedCNNAdapter`                          |
  | `generic` (default)   | `regrex.models.head_adapters.GenericHeadAdapter`                         |
  | `alphagenome_mpra`    | `regrex.models.readout_head.ScalarReadoutHead` with `attach: encoder`    |

  The `mpra` head is a `ScalarReadoutHead` at the backbone's `encoder` cut point, replacing
  `AlphaGenomeAdapter(readout="scalar")`; `AlphaGenomeAdapter` keeps only the tracks head and
  rejects unknown arguments. State-dict names (`base_model.*`, `readout.*`), freezing groups
  (`backbone`, `encoder`, `head`), outputs and content-mask handling are unchanged. The
  builder fills `in_channels` (from the cut point), `num_tracks` and the input length (from
  the data), so head blocks no longer set them. `FlattenPool` `n_bins: auto` resolves to
  `ceil(input_length / 128)` at the AlphaGenome encoder (3 for 281 bp).
  `ALPHAGENOME_ENCODER_DIM` in `head_adapters` is now `ALPHAGENOME_ENCODER_CHANNELS` in
  `regrex.models.alphagenome`.

  `train.py` passes the data's input length to `BaseLightningModule(input_length=...)`, which
  saves it and the resolved head block (no `auto`) in the hyperparameters, so a checkpoint
  reloads without data. A finetuned model whose input length differs from the data's now
  fails before training instead of at the first batch; a head at a cut point takes the data
  length.

  Finetune checkpoints saved before this change fail to load with
  `Head config has no '_target_' naming the head class`. Convert each one once (or retrain);
  the script writes a new file and never modifies the original. A scalar (MPRA) head now
  needs the training data's input length; the script reads the saved head's `input_length`,
  or takes it as a third argument when the head did not store one:

  ```python
  import sys
  from pathlib import Path

  import torch

  HEAD_CLASSES = {
      "enformer": "regrex.models.head_adapters.EnformerAdapter",
      "borzoi": "regrex.models.head_adapters.BorzoiAdapter",
      "alphagenome": "regrex.models.head_adapters.AlphaGenomeAdapter",
      "dilated_cnn": "regrex.models.head_adapters.DilatedCNNAdapter",
      "generic": "regrex.models.head_adapters.GenericHeadAdapter",
  }

  src, dst = Path(sys.argv[1]), Path(sys.argv[2])
  data_length = int(sys.argv[3]) if len(sys.argv) > 3 else None
  if dst.exists() or dst.resolve() == src.resolve():
      raise SystemExit(f"refusing to overwrite {dst}; choose a new output path")
  checkpoint = torch.load(src, map_location="cpu", weights_only=False)
  hyper_parameters = checkpoint["hyper_parameters"]
  head = dict(hyper_parameters["finetuning_config"]["adapter"] or {})
  if not head or "_target_" in head:
      raise SystemExit(f"{src} has no head block to convert")
  kind = head.pop("model_type", "generic")
  if kind == "alphagenome_mpra" or head.get("readout") == "scalar":
      # The encoder cut point supplies in_channels; the input length moves to the module.
      saved_length = head.pop("input_length", None)
      if saved_length is None and data_length is None:
          raise SystemExit(
              f"{src} has a scalar head without input_length; pass the training data's input "
              "length in bp as the third argument (e.g. 281 for the lentiMPRA construct)"
          )
      if saved_length is not None and data_length is not None and saved_length != data_length:
          raise SystemExit(f"{src} stores input_length={saved_length}; the argument says {data_length}")
      hyper_parameters["input_length"] = saved_length if saved_length is not None else data_length
      for key in ("readout", "in_channels", "modality", "primary_resolution"):
          head.pop(key, None)
      if head.get("pooling") is None:  # the scalar adapter read a missing or null pooling as MeanPool
          head["pooling"] = {"_target_": "regrex.models.pooling.MeanPool"}
      head = {"_target_": "regrex.models.readout_head.ScalarReadoutHead", "attach": "encoder", **head}
  else:
      head.pop("readout", None)
      head = {"_target_": HEAD_CLASSES[kind], **head}
  hyper_parameters["finetuning_config"] = {**hyper_parameters["finetuning_config"], "adapter": head}
  torch.save(checkpoint, dst)
  ```

  Run it as `python convert_head_block.py old.ckpt new.ckpt [input_length]`, then check that
  `BaseLightningModule(**torch.load("new.ckpt", weights_only=False)["hyper_parameters"])`
  loads the state dict and gives the same predictions as before. Custom head YAML files and
  overrides change the same way (for example `finetuning.adapter.model_type=borzoi` becomes
  `finetuning.adapter._target_=regrex.models.head_adapters.BorzoiAdapter`).

* **models:** `BaseModel` gains `constraints` (`ModelConstraints`: verified geometry rules,
  default `None`), `cut_points` (`CutPoint`) and `embed(x, at)`. `min_input_length` reads
  `constraints`. AlphaGenome declares the `encoder` cut point (128 bp bins, 1536 channels);
  its 2048 bp minimum applies to the full model only. Pooling strategies own
  `check_input_bins`, shared by `forward` and the head builder.

### Features

* **training:** every checkpoint the runner writes carries the complete resolved run config and a
  provenance block (versions, git commit, seed, accelerator, devices, precision, data path, species
  and digest) under the `regrex` key. `Model.from_checkpoint` reads it; `Model.training_config` and
  `Model.provenance` expose it, and a Model trained by `Training.run` holds its best checkpoint's.

* **models:** `Model(..., checkpoint=..., output_tracks=[...])` selects and orders learned DilatedCNN outputs by
  name; `head="dilated_cnn_logits"` now also replaces the readout of an already-headed DilatedCNN checkpoint.
  `Model.config` gains an `output_tracks` key, and finetuning configs accept `output_tracks` (in place of
  `adapter`) to keep those learned outputs, so CLI runs and checkpoint reloads rebuild the selection.
  `DilatedCNNAdapter` gains `dense_bias` (default `true`) so a bias-free readout can be rebuilt.

### Bug Fixes

* **training:** composition replaces setup-provided checkpoint, adapter and output-selection settings
    with the Model declaration, including absent adaptations, while preserving setup-owned freezing.
    YAML replay keeps custom root interpolation dependencies for loss, metrics and task metadata without
    treating unrelated training settings as Task parameters.

* **models:** `DilatedCNNAdapter` now passes `content_mask` to the DilatedCNN pooling and reports
  `consumes_content_mask=True`, so a finetuned DilatedCNN averages over real sequence only, like the bare
    model, instead of letting padding dilute its predictions. All-real masks preserve the mathematical mean
    for fixed-length data, but reduced-precision rounding may differ. A DilatedCNN finetuned through the
    adapter before this fix learned with padding included, so its
  predictions on padded inputs change; retrain it if it is used with variable-length, padded data.

* **training:** checkpoint restoration checks saved `target_names` against the live model in order,
    including each species, before restoring weights or optimizer state. Same-width reordered or renamed
    outputs now fail instead of silently inheriting another output's learned parameters and Adam state.
    Restore the original selection to resume; to adapt outputs, load the pretrained checkpoint explicitly
    and start a new run with a fresh optimizer. Checkpoints without target-name metadata are rejected;
    recover the verified original names from the training configuration before restoring them.

* **models:** masked pooling promotes FP16/BF16 values and masks to FP32 for products, sums, counts
    and division, then casts the mean back to the feature dtype. Representable means no longer overflow
    just because their intermediate sums or counts exceed FP16 range.

* **training:** validation track plots use the same sequence normalization, content-mask resolution
    and mask-aware model forwarding as validation loss and metrics, including multi-species batches.
    Collected plot predictions are converted to FP32 for NumPy compatibility under BF16 autocast.

* **models:** `EnformerWrapper` now crops its output to exactly `output_bins`, in `create_enformer`,
  checkpoint reloads and `from_pretrained`. Before, the crop stayed at 896 bins whatever `output_bins`
  said, so the declared and actual output shapes disagreed, or shorter inputs failed at the first forward
  pass. The upstream crop is replaced by `ExactOutputCrop`: it keeps the same central bins for an even
  difference and, for an odd difference (where upstream returned one bin too few, or nothing for
  `output_bins=1`), drops the extra bin from the end. An explicit `target_length` must equal
  `output_bins`; drop it and set `output_bins` instead.

## [0.4.2](https://github.com/AllenOCTO/RegRex/compare/regrex-bio-v0.4.1...regrex-bio-v0.4.2) (2026-08-15)


### Bug Fixes

* guard fromJSON(pr) against empty string in release-please workflow ([566fa76](https://github.com/AllenOCTO/RegRex/commit/566fa76707f55cee7b90d4b526622495c257a167))
* guard fromJSON(pr) against empty string in release-please workflow ([566fa76](https://github.com/AllenOCTO/RegRex/commit/566fa76707f55cee7b90d4b526622495c257a167))
* guard fromJSON(pr) with fallback to avoid empty-string parse error ([5d764a0](https://github.com/AllenOCTO/RegRex/commit/5d764a02f1942c66735370119c0c368443868d09))

## [0.4.1](https://github.com/AllenOCTO/RegRex/compare/regrex-bio-v0.4.0...regrex-bio-v0.4.1) (2026-08-15)


### Features

* add bigWig score source for validated-enhancer evaluation ([#299](https://github.com/AllenOCTO/RegRex/issues/299)) ([0949f17](https://github.com/AllenOCTO/RegRex/commit/0949f173cd3169a3437362b1e975719cceaf2713))
* add reusable code review skill ([#333](https://github.com/AllenOCTO/RegRex/issues/333)) ([b758954](https://github.com/AllenOCTO/RegRex/commit/b75895416e828177f06748853146c563cac70ff9))
* **data:** add lifted motor cortex coordinates ([#334](https://github.com/AllenOCTO/RegRex/issues/334)) ([4bf3d04](https://github.com/AllenOCTO/RegRex/commit/4bf3d0476934e20a622e2688399276128541f0c0))
* **data:** Enformer & Borzoi TFRecord→zarr conversion  ([#326](https://github.com/AllenOCTO/RegRex/issues/326)) ([8cd6f71](https://github.com/AllenOCTO/RegRex/commit/8cd6f71837b9477f2f413a21d444a4f7c2a7c681))
* **data:** store shift flank so stochastic shift works on the parity datasets ([#368](https://github.com/AllenOCTO/RegRex/issues/368)) ([560f457](https://github.com/AllenOCTO/RegRex/commit/560f457233c489565c9531a93b3802e96c8dcd03))
* local checkpoint source and fixed architecture finetuning ([#360](https://github.com/AllenOCTO/RegRex/issues/360)) ([542fbaf](https://github.com/AllenOCTO/RegRex/commit/542fbaf1ac58dd9146749cd07795791363674739))
* **models:** opt-in flash-attention support for Borzoi ([#371](https://github.com/AllenOCTO/RegRex/issues/371)) ([67daaef](https://github.com/AllenOCTO/RegRex/commit/67daaef6d2153654633698435a8b4eef869cec9b))
* **models:** path head_factory through BorzoiAdapter ([#320](https://github.com/AllenOCTO/RegRex/issues/320)) ([96bd2cb](https://github.com/AllenOCTO/RegRex/commit/96bd2cb291d403501aa4b10dc610a0e0ae27d43b))
* **training:** two-stage finetuning (probe -&gt; reload-best -&gt; unfreeze encoder) ([#336](https://github.com/AllenOCTO/RegRex/issues/336)) ([408b571](https://github.com/AllenOCTO/RegRex/commit/408b571ec138b43a3f08f3c1f62ebab68426e004))


### Bug Fixes

* correct genomic region generation inputs ([#339](https://github.com/AllenOCTO/RegRex/issues/339)) ([941e234](https://github.com/AllenOCTO/RegRex/commit/941e2341396fb846334fc926c9e366cdeb379006))
* **data:** DP-05 target-coordinate validity and explicit sequence masks ([#341](https://github.com/AllenOCTO/RegRex/issues/341)) ([d871862](https://github.com/AllenOCTO/RegRex/commit/d871862bbc5a3c66a42903c3b45a3e617d94bfaf))
* **data:** store ZarrDataModule hyperparameters as plain types (checkpoint resume) ([#331](https://github.com/AllenOCTO/RegRex/issues/331)) ([412b0cd](https://github.com/AllenOCTO/RegRex/commit/412b0cd92c9fe1270c3084446ed3a17f865db30a))
* **data:** swap stranded tracks during reverse complement ([#369](https://github.com/AllenOCTO/RegRex/issues/369)) ([388e948](https://github.com/AllenOCTO/RegRex/commit/388e9483f9b359459e66877e18307eec6cdd9a6a))
* invalidate stale evaluation prediction caches ([#357](https://github.com/AllenOCTO/RegRex/issues/357)) ([93ca502](https://github.com/AllenOCTO/RegRex/commit/93ca50299dc47fcfad6240dbcfccad0fbde7307d))
* **models:** Borzoi output_bins is 6144, not 16384 ([#390](https://github.com/AllenOCTO/RegRex/issues/390)) ([bbf3916](https://github.com/AllenOCTO/RegRex/commit/bbf3916a0c974f9ceec17c7ab4584ab8f95124a2))
* **models:** unify AlphaGenome prediction space ([#358](https://github.com/AllenOCTO/RegRex/issues/358)) ([6d5b763](https://github.com/AllenOCTO/RegRex/commit/6d5b763cb5f38e6c90503dd367c809ce63a7ca3a))
* repair Beaker experiment image build and release lock drift ([#399](https://github.com/AllenOCTO/RegRex/issues/399)) ([bddb292](https://github.com/AllenOCTO/RegRex/commit/bddb29211e1be581afa079a43249be6dc51b607a))
* **train:** defer held-out testing to inference.py ([#338](https://github.com/AllenOCTO/RegRex/issues/338)) ([30cfbed](https://github.com/AllenOCTO/RegRex/commit/30cfbed936efa375144b039f09bc267474bcabb9))
* **training:** single-track per-target metric logging ([#337](https://github.com/AllenOCTO/RegRex/issues/337)) ([d7357b0](https://github.com/AllenOCTO/RegRex/commit/d7357b0e2ac2019fbdb866f7c143b165b7f16132))


### Documentation

* add actionable issue templates ([#363](https://github.com/AllenOCTO/RegRex/issues/363)) ([a4818f5](https://github.com/AllenOCTO/RegRex/commit/a4818f537ed95a91a28f5b2f651c34ccb539204f))
* render executable tutorials through CI ([#322](https://github.com/AllenOCTO/RegRex/issues/322)) ([69befee](https://github.com/AllenOCTO/RegRex/commit/69befee423239015b017b8927c6e972a30732922))
* **tutorials:** AlphaGenome lentiMPRA two-stage finetuning tutorial ([#375](https://github.com/AllenOCTO/RegRex/issues/375)) ([43c8dc3](https://github.com/AllenOCTO/RegRex/commit/43c8dc3e5b5cb259d79f0c29040c0e76fcf8313c))


### Code Refactoring

* **models:** pluggable pooling strategies for ScalarReadoutHead ([#364](https://github.com/AllenOCTO/RegRex/issues/364)) ([d087a2e](https://github.com/AllenOCTO/RegRex/commit/d087a2e5d5f20035e9033dc0ed1abc6f5bc3f620))
* streamline agent guidance and review workflows ([#388](https://github.com/AllenOCTO/RegRex/issues/388)) ([e2cce1d](https://github.com/AllenOCTO/RegRex/commit/e2cce1d0e06c73fb251cdbc52f0eb09827e930b1))


### Miscellaneous

* **main:** release regrex-bio 0.4.0 ([#332](https://github.com/AllenOCTO/RegRex/issues/332)) ([3efb34e](https://github.com/AllenOCTO/RegRex/commit/3efb34e2a7bb7cc49b9ce87e0de670ce6de7dc87))

## [0.4.0](https://github.com/AllenOCTO/RegRex/compare/regrex-bio-v0.3.1...regrex-bio-v0.4.0) (2026-07-28)


### ⚠ BREAKING CHANGES

* DilatedCNN classification checkpoints trained before this change reflect the diluted (unmasked) GAP behavior. With a content_mask the GAP now averages real positions only, so padded-input predictions change. Re-evaluate or retrain affected DilatedCNN classification models. Genomic full-window inputs (all-content mask) and mask-less calls are numerically unchanged.

### Features

* add multinomial Poisson loss ([#284](https://github.com/AllenOCTO/RegRex/issues/284)) ([6bd9e0e](https://github.com/AllenOCTO/RegRex/commit/6bd9e0e499992fe9dd07a7d0c1a4f8d24f1c752c))
* add per-cell-type accuracy-by-model comparison plot ([#300](https://github.com/AllenOCTO/RegRex/issues/300)) ([176558b](https://github.com/AllenOCTO/RegRex/commit/176558bf2a82ad7f015b9d2709f9a402332d6548))
* classification metrics ([#259](https://github.com/AllenOCTO/RegRex/issues/259)) ([5b9eb3b](https://github.com/AllenOCTO/RegRex/commit/5b9eb3b059ca2e4c3c4a6fe70eaf877e1b925ed1))
* configurable inference fill strategies ([#309](https://github.com/AllenOCTO/RegRex/issues/309)) ([c7570d1](https://github.com/AllenOCTO/RegRex/commit/c7570d1d7605f6d3ea116a23c59ff8e99b1415e9))
* CRESted-style specificity filter for fine-tuning ([#297](https://github.com/AllenOCTO/RegRex/issues/297)) ([e21c443](https://github.com/AllenOCTO/RegRex/commit/e21c443c1ff1bd3528886d0536b73c9cb3d713f6))
* **data:** empty train_chroms uses all chromosomes not in val/test. Update yamls to set only val_chroms ([#302](https://github.com/AllenOCTO/RegRex/issues/302)) ([18e9ae7](https://github.com/AllenOCTO/RegRex/commit/18e9ae7f1e3883e549b0ac0e6b217e0577e1ae8e))
* **data:** flexible split modes for sequence table data modules ([#318](https://github.com/AllenOCTO/RegRex/issues/318)) ([a60b5ce](https://github.com/AllenOCTO/RegRex/commit/a60b5cea3bbdc56a50565594bc4b573f02cb8cea))
* **data:** sequence-to-label classification datamodule ([#276](https://github.com/AllenOCTO/RegRex/issues/276)) ([90a0a73](https://github.com/AllenOCTO/RegRex/commit/90a0a73bc5a6e2132f4cf429e251b1abc26a87c5))
* **data:** sequence-to-value regression datamodule + lentiMPRA prep ([#306](https://github.com/AllenOCTO/RegRex/issues/306)) ([dd7904a](https://github.com/AllenOCTO/RegRex/commit/dd7904a923076cb8e4ee728574107860d875bcc0))
* default pattern to centre crop long DNA ([#258](https://github.com/AllenOCTO/RegRex/issues/258)) ([71d8053](https://github.com/AllenOCTO/RegRex/commit/71d8053a02288224d9cff7d19f191e2601a3e6aa))
* end-to-end DilatedCNN classifier finetuning ([#154](https://github.com/AllenOCTO/RegRex/issues/154)) ([#277](https://github.com/AllenOCTO/RegRex/issues/277)) ([259af88](https://github.com/AllenOCTO/RegRex/commit/259af8815f4ef7846d6d5ec2a7e22b594295ef08))
* exclude fill from DilatedCNN GAP via content_mask (masked_mean) ([#308](https://github.com/AllenOCTO/RegRex/issues/308)) ([3193133](https://github.com/AllenOCTO/RegRex/commit/31931339f58c8ec9d2fb5dcb9b4dd4657d5c4403))
* introduce content_mask decoupling validity from the pad value ([#305](https://github.com/AllenOCTO/RegRex/issues/305)) ([361d2a0](https://github.com/AllenOCTO/RegRex/commit/361d2a0dd3acd92a0b660baa0f20315935bc046e))
* **loss:** add cross_entropy and bce loss configs for classification ([#255](https://github.com/AllenOCTO/RegRex/issues/255)) ([3ec2381](https://github.com/AllenOCTO/RegRex/commit/3ec2381e19248522927168a4181406ef795a2e0b))
* **models:** configurable head_factory for finetuning adapters ([#253](https://github.com/AllenOCTO/RegRex/issues/253)) ([90527c7](https://github.com/AllenOCTO/RegRex/commit/90527c739e5f4664ee6519e456baff4be18f732f))
* **models:** model-agnostic ScalarReadoutHead (masked pooling readout) ([#311](https://github.com/AllenOCTO/RegRex/issues/311)) ([76039e4](https://github.com/AllenOCTO/RegRex/commit/76039e47e76e449cb273707c509a9da71347d7d2))
* port legacy checkpoint targets ([#257](https://github.com/AllenOCTO/RegRex/issues/257)) ([f5d26c5](https://github.com/AllenOCTO/RegRex/commit/f5d26c535fa2b565491d890bddfccabf848c759e))
* stochastic shift-pad augmentation for zarr datasets ([#301](https://github.com/AllenOCTO/RegRex/issues/301)) ([950cb36](https://github.com/AllenOCTO/RegRex/commit/950cb369e7e0a8df22b6b5243de15ad8121dde1d))


### Bug Fixes

* CREsted dilated_cnn porting and regularization ([#291](https://github.com/AllenOCTO/RegRex/issues/291)) ([0d5c4c2](https://github.com/AllenOCTO/RegRex/commit/0d5c4c2f952e84dea0244e193023fd40b333c8bb))
* **data:** validate split-column values and fail fast on empty train split ([#307](https://github.com/AllenOCTO/RegRex/issues/307)) ([5e14913](https://github.com/AllenOCTO/RegRex/commit/5e14913caa220bde3ce8fd162a74a80d417b6014))
* **generator:** batch predictions to prevent OOM errors for large models ([#280](https://github.com/AllenOCTO/RegRex/issues/280)) ([59e700c](https://github.com/AllenOCTO/RegRex/commit/59e700ccc01e9bb700f58c7b5080bba2cbb28e1e))
* **generator:** flatten output tensor to 3D when n_repeats &gt; 1 to pre… ([#281](https://github.com/AllenOCTO/RegRex/issues/281)) ([8ba8755](https://github.com/AllenOCTO/RegRex/commit/8ba87556eb2ed2a3952bae1312158b41eacd8343))
* seqlets task respects cfg.device instead of always running on CPU ([#275](https://github.com/AllenOCTO/RegRex/issues/275)) ([1653ad5](https://github.com/AllenOCTO/RegRex/commit/1653ad58bf981ab0e049a4bf977381e1ca0f6477))


### Documentation

* unify tensor-shape notation across the codebase ([#312](https://github.com/AllenOCTO/RegRex/issues/312)) ([104098a](https://github.com/AllenOCTO/RegRex/commit/104098a4261a3119fa49a052fc1e367538be06cb))


### Code Refactoring

* **data:** extract SequenceTableDataModule base for file-backed … ([#296](https://github.com/AllenOCTO/RegRex/issues/296)) ([a2f05e0](https://github.com/AllenOCTO/RegRex/commit/a2f05e07fbc5a722218087475b4929fc4a3ee16f))
* unify loss/metric bin-masking on content_mask ([#310](https://github.com/AllenOCTO/RegRex/issues/310)) ([883e4f9](https://github.com/AllenOCTO/RegRex/commit/883e4f9b3fbfad629fc1e1f60d2dbddaa08027ef))


### Tests

* replace hardcoded nucleotide 4 with NUM_BASES in tests ([#304](https://github.com/AllenOCTO/RegRex/issues/304)) ([f535997](https://github.com/AllenOCTO/RegRex/commit/f535997a3e3126a60fb588281cfee2d34487b8d1))


### CI/CD

* back-merge release version bumps from main into dev ([30c9911](https://github.com/AllenOCTO/RegRex/commit/30c9911fdb4787d35b3a22bd45a84ac826e85fb0))


### Miscellaneous

* add license ([#251](https://github.com/AllenOCTO/RegRex/issues/251)) ([d06dc49](https://github.com/AllenOCTO/RegRex/commit/d06dc49d659a45cde7bee58d3140b95b8c4e10b2))
* update main with changes that landed on dev ([864bd65](https://github.com/AllenOCTO/RegRex/commit/864bd65a555b5670cb0caeeed775f94294b8c664))

## [0.3.1](https://github.com/AllenOCTO/RegRex/compare/regrex-bio-v0.3.0...regrex-bio-v0.3.1) (2026-07-01)


### CI/CD

* fix close-issue association race ([#247](https://github.com/AllenOCTO/RegRex/issues/247)) ([89e5c12](https://github.com/AllenOCTO/RegRex/commit/89e5c125862765e84ae8219b363ffa48b1eee557))
* workflow cleanup (dedup tests, size labels, close-issue, release, badges) ([#246](https://github.com/AllenOCTO/RegRex/issues/246)) ([5b04bea](https://github.com/AllenOCTO/RegRex/commit/5b04bea003d43f952f5c33ac155b1b9d2c461d26))

## [0.3.0](https://github.com/AllenOCTO/RegRex/compare/regrex-bio-v0.2.0...regrex-bio-v0.3.0) (2026-07-01)

### ⚠ BREAKING CHANGES

* Add Base and Sequence/GenomicData classes for simplified data handling for analysis/inference ([#118](https://github.com/AllenOCTO/RegRex/issues/118))

### Features

* Add Base and Sequence/GenomicData classes for simplified data handling for analysis/inference ([#118](https://github.com/AllenOCTO/RegRex/issues/118)) ([49e3df2](https://github.com/AllenOCTO/RegRex/commit/49e3df21592ca3e4712818cad252b024c3b82171))
* add batch size calculation for distributed training ([ce4524a](https://github.com/AllenOCTO/RegRex/commit/ce4524a96e7941513d96ddbd403e5783d8f061c1))
* add borzoi ([#108](https://github.com/AllenOCTO/RegRex/issues/108)) ([fd9ae67](https://github.com/AllenOCTO/RegRex/commit/fd9ae676d3e441140c798833faa3aa719ccece02))
* add contirbution scores ([#96](https://github.com/AllenOCTO/RegRex/issues/96)) ([ffed7a5](https://github.com/AllenOCTO/RegRex/commit/ffed7a575b5da5163de2cbac611ba720993a40a9))
* add create_bin_mask_from_sequence function for bin-level masking from sequence padding & apply llms suggestions ([87f7ddd](https://github.com/AllenOCTO/RegRex/commit/87f7dddd4396e8863394e211c66001b046ed567b))
* add data splits ([d202cf5](https://github.com/AllenOCTO/RegRex/commit/d202cf585c8a28c7f41a619b143d9cbb593ea8ce))
* add Dockerfile and update README for GPU setup and testing ([5734949](https://github.com/AllenOCTO/RegRex/commit/5734949de94e8ee6adba1be3535f9ce1330f825b))
* add early stopping & fix saving checkpoints ([#6](https://github.com/AllenOCTO/RegRex/issues/6)) ([087a264](https://github.com/AllenOCTO/RegRex/commit/087a2644760db6b11f26590d1b20e26e8523f02c))
* add early stopping and saving best checkpoint ([2205e08](https://github.com/AllenOCTO/RegRex/commit/2205e085851608828ecf0996c27f1f59174a67e7))
* add Enfomer single specie and multiple species training ([#1](https://github.com/AllenOCTO/RegRex/issues/1)) ([ebfe130](https://github.com/AllenOCTO/RegRex/commit/ebfe13075af070dd449195d7e02f1fca44506e0e))
* add function to compute within-species overlaps and integrate into orthology index building ([200bfcc](https://github.com/AllenOCTO/RegRex/commit/200bfcc14302a4c48df38c3b227da74d59d38270))
* add generate_zarr_config script for building zarr config from bigwig directory ([c86fb22](https://github.com/AllenOCTO/RegRex/commit/c86fb22b647bc861a40eb41a760971300dcb772d))
* add homology scores to zarrs ([0b70ba6](https://github.com/AllenOCTO/RegRex/commit/0b70ba6d39bf8703e8e9da0ce18f3b34dfc9915d))
* add initial configuration and data processing files for enhancer designer ([d98d2bb](https://github.com/AllenOCTO/RegRex/commit/d98d2bbef11276e44ada562d86b5713bf8b33581))
* add learning rate finder ([cd26b4e](https://github.com/AllenOCTO/RegRex/commit/cd26b4e3d9dc57686ae0d4f057567025429ef6a2))
* add ledidi vector optimaztion ([#57](https://github.com/AllenOCTO/RegRex/issues/57)) ([a68d167](https://github.com/AllenOCTO/RegRex/commit/a68d167e2d397a546e1b2b46208e4e75410928b4))
* add logger utility with GPU/RAM monitoring and update dependencies ([7533c46](https://github.com/AllenOCTO/RegRex/commit/7533c465b8dff13854c06319f4bd95c6a7db6640))
* add losses ([842337c](https://github.com/AllenOCTO/RegRex/commit/842337c5236a739f20de538dd83bc7caf58cbb61))
* add model zoo ([#109](https://github.com/AllenOCTO/RegRex/issues/109)) ([9b3f4c9](https://github.com/AllenOCTO/RegRex/commit/9b3f4c93749b5d568f96b769c348e0bcddc2445c))
* add options to skip within-species edges and set overlap threshold in orthology index building ([34d21d1](https://github.com/AllenOCTO/RegRex/commit/34d21d1f61844970969d113bef2a9b0d8b5311ca))
* add parallel execution to pytest suite ([#128](https://github.com/AllenOCTO/RegRex/issues/128)) ([57da932](https://github.com/AllenOCTO/RegRex/commit/57da932f9674214de5fc68bf9b7e94393dc18de9))
* add Pearson correlation tracking callbacks and integrate into training process ([531d9da](https://github.com/AllenOCTO/RegRex/commit/531d9da3de676a4bc936d421a43b8d1e9bec9c4d))
* add plotting callbacks ([c9d586c](https://github.com/AllenOCTO/RegRex/commit/c9d586c383afadfcbe082dd05f411e599cdfdd82))
* add portable Docker image and move Beaker setup into docs ([#146](https://github.com/AllenOCTO/RegRex/issues/146)) ([1b738bf](https://github.com/AllenOCTO/RegRex/commit/1b738bfde5b123c36318753639a3f3d96aebb276))
* add process_paired_overlaps script to collapse the pairs of overlaps to useable set ([b432fd2](https://github.com/AllenOCTO/RegRex/commit/b432fd2b6be724ca44da7a8de56befa0ccbb59a1))
* add range-based input_mask and FASTA output parser ([#116](https://github.com/AllenOCTO/RegRex/issues/116)) ([34fb762](https://github.com/AllenOCTO/RegRex/commit/34fb76291b60f1bd23fc553765772b4631815acc))
* add release ([#114](https://github.com/AllenOCTO/RegRex/issues/114)) ([a1cfc12](https://github.com/AllenOCTO/RegRex/commit/a1cfc122e3bf587eeeb80a07c0f8246f1af70228))
* add resume from checkpoint ([da90f06](https://github.com/AllenOCTO/RegRex/commit/da90f06bb401fd4f8f9d0b3058b77a824755e939))
* add reverse complement augmentation to SingleSpecieDataset ([#74](https://github.com/AllenOCTO/RegRex/issues/74)) ([673770c](https://github.com/AllenOCTO/RegRex/commit/673770ca382e6d7896b58a30a44b2a20c51840d3))
* add script to remap chromosome names (marmoset) in orthology graph ([7357fcb](https://github.com/AllenOCTO/RegRex/commit/7357fcb6552ed6b9b8f4a11eeab25e21b163e6ef))
* add scripts for bigwig file matching and cleanup process ([ac093a1](https://github.com/AllenOCTO/RegRex/commit/ac093a184bf55b0da9402b946a8d03b2a0e3feee))
* add single specie test configuration for quick setup and training ([6d56f57](https://github.com/AllenOCTO/RegRex/commit/6d56f57f35da06f57a3334e41d4be4e603bd113e))
* add support for multiple LLM setups ([#63](https://github.com/AllenOCTO/RegRex/issues/63)) ([f1fca44](https://github.com/AllenOCTO/RegRex/commit/f1fca44a297edfd2e5bd396c8a69fccab4193b07))
* add synteny analysis module and CLI script for conservation analysis ([c271fde](https://github.com/AllenOCTO/RegRex/commit/c271fdec1e9aaa1522ca7fb4511d2a5ef92dacfb))
* add t-SNE and PCA support in embeddings module with corresponding tests ([#234](https://github.com/AllenOCTO/RegRex/issues/234)) ([3e73d80](https://github.com/AllenOCTO/RegRex/commit/3e73d802724f7f5f7d36be4c5c3a17dc79fc466f))
* add tests for zarr_build ([8ea5901](https://github.com/AllenOCTO/RegRex/commit/8ea59012cf3780108652901bc8656d9851bdf693))
* add training jobs & organized testing jobs ([27242bd](https://github.com/AllenOCTO/RegRex/commit/27242bdd1d463af43d93dca7ed3196fbe97dec78))
* add utility script to inspect checkpoint files ([0e029ba](https://github.com/AllenOCTO/RegRex/commit/0e029bac8ae7b15867c843436e6b46d4667ba461))
* add validated-enhancer evaluation mode ([#191](https://github.com/AllenOCTO/RegRex/issues/191)) ([832da0d](https://github.com/AllenOCTO/RegRex/commit/832da0d42259153c1bfeacfca8f5ff624d4fd858))
* add VEP and refactor inference/interpret ([#187](https://github.com/AllenOCTO/RegRex/issues/187)) ([4da98ed](https://github.com/AllenOCTO/RegRex/commit/4da98edeee7a6efcff5c73f2419be3ca4c245731))
* add verification script to sanity check triplets ([8290415](https://github.com/AllenOCTO/RegRex/commit/8290415512bfafa3c5dc4ebc7b0df12a68b7104d))
* add warmup and AMP ([ffd7d94](https://github.com/AllenOCTO/RegRex/commit/ffd7d946734bc0e95df817daf8c95394c9402e62))
* added cell types to dataset ([b515d48](https://github.com/AllenOCTO/RegRex/commit/b515d4829bc6d5670ad9130520451c89f9bbf977))
* added experiments ([d6e772f](https://github.com/AllenOCTO/RegRex/commit/d6e772fd20971917f561e2208978a9d96f7c3f60))
* added plotting to lr finder callback ([6394313](https://github.com/AllenOCTO/RegRex/commit/6394313873a02ea27444fa3a13910ec41c50e258))
* added retraining single and multiple speices Enformer ([ebfe130](https://github.com/AllenOCTO/RegRex/commit/ebfe13075af070dd449195d7e02f1fca44506e0e))
* added scheduler and cleaned up defaults ([4d1499e](https://github.com/AllenOCTO/RegRex/commit/4d1499e1ff5d49f2b4527452d07cc56b9d460cf6))
* added script to generate tasks in a job beaker ([f6241f9](https://github.com/AllenOCTO/RegRex/commit/f6241f903d134595470f6105b5358ae10c37a525))
* added wrapper for scheduler ([785c97e](https://github.com/AllenOCTO/RegRex/commit/785c97ee5591ca8e6b5a5d5dd4d94a9101c1982c))
* allow empty val/test chrom lists to skip those splits ([#198](https://github.com/AllenOCTO/RegRex/issues/198)) ([bde011a](https://github.com/AllenOCTO/RegRex/commit/bde011a09d43228573a5aafaf1589ef1eb7db96e))
* copilot/refactor model card generation ([#175](https://github.com/AllenOCTO/RegRex/issues/175)) ([e054635](https://github.com/AllenOCTO/RegRex/commit/e054635639208939c9bf32c03d43ecb758bf5edb))
* Copilot/use scipy for r2 ([#196](https://github.com/AllenOCTO/RegRex/issues/196)) ([55c9c60](https://github.com/AllenOCTO/RegRex/commit/55c9c6088341e97197a534ee2a880a6d8c47d2dd))
* enable crested, more data processing options, cross cell-type metrics and loss ([#201](https://github.com/AllenOCTO/RegRex/issues/201)) ([1244dc0](https://github.com/AllenOCTO/RegRex/commit/1244dc0dc76b23904ed0f3824fe72fe126ebd51b))
* enhance early stopping logging and update checkpoint saving documentation per copilot suggestion ([f477f67](https://github.com/AllenOCTO/RegRex/commit/f477f67e90e5327a8f42c2586de71cc726c3a9aa))
* evaluation / benchmarking harness ([#182](https://github.com/AllenOCTO/RegRex/issues/182)) ([e5ebdfe](https://github.com/AllenOCTO/RegRex/commit/e5ebdfeaa7bbd3ef68e2a15c48e4abbfa55e1b28))
* handle shorter inputs & add genomic seqs ([#48](https://github.com/AllenOCTO/RegRex/issues/48)) ([fe105fd](https://github.com/AllenOCTO/RegRex/commit/fe105fd6de61fb2bbb48db8debfd4b1fe602f479))
* **hub:** add HuggingFace Hub integration for private model access and pushing ([#142](https://github.com/AllenOCTO/RegRex/issues/142)) ([c1311dc](https://github.com/AllenOCTO/RegRex/commit/c1311dc803206ab3430d2185a2c3cc545094e6ea))
* implement AMP training support and learning rate scheduler in trainer ([cdb3460](https://github.com/AllenOCTO/RegRex/commit/cdb3460313a0b9f1dab4e2fadc2edfe64cb2e1b0))
* implement cell type union mapping ([8171838](https://github.com/AllenOCTO/RegRex/commit/817183895c68bae0ba707953b5e2411ac5c49890))
* implement OrthologyZarrDataset and add test script for DataLoader validation ([a9f3562](https://github.com/AllenOCTO/RegRex/commit/a9f35620fce3d0a69a55b74af8ace4d8cfd68b09))
* implement single specie and multi species random dataloaders ([76ec077](https://github.com/AllenOCTO/RegRex/commit/76ec07789ac166f4e3f881337faff5dd83b993ee))
* implemented parts of data prep in a pipeline script ([545573f](https://github.com/AllenOCTO/RegRex/commit/545573f474cfedc2b325f7cabf69b6094d8250c5))
* improved the config handling, changed chunk size & cleaned up ([1d644e3](https://github.com/AllenOCTO/RegRex/commit/1d644e34a6dc3f871b51fe069aadee7d98aff5cf))
* modified the linewar_warmup_cosine scheduler, minor refactors & bug fixes ([#34](https://github.com/AllenOCTO/RegRex/issues/34)) ([434e636](https://github.com/AllenOCTO/RegRex/commit/434e636b1738b32a85a4ad31945ce85830c87dff))
* move metrics to torchmetrics ([#87](https://github.com/AllenOCTO/RegRex/issues/87)) ([dac40ff](https://github.com/AllenOCTO/RegRex/commit/dac40ff0eb873b98035b718d94b0d0a2365af82a))
* refactor porting and loading scripts for CRESTED models ([#183](https://github.com/AllenOCTO/RegRex/issues/183)) ([f4ab23e](https://github.com/AllenOCTO/RegRex/commit/f4ab23ed4554a7f745be82b87eb210585cf271ab))
* resume from checkpoints ([8cc6416](https://github.com/AllenOCTO/RegRex/commit/8cc6416eefa3af5571e21fa678b9e842a075cd6e))
* simplify the dataset preparation to include single-species and make it as useful ([7aa58cb](https://github.com/AllenOCTO/RegRex/commit/7aa58cbfc335c47e266429d22f1890b901029240))
* stable checkpoint directory, auto-resume, and W&B run continuity ([#141](https://github.com/AllenOCTO/RegRex/issues/141)) ([9f24640](https://github.com/AllenOCTO/RegRex/commit/9f2464042eb05d989769341b1b26445922c705fe))
* support abstract oracle in generation ([#69](https://github.com/AllenOCTO/RegRex/issues/69)) ([9f8225f](https://github.com/AllenOCTO/RegRex/commit/9f8225f1a555048a89b928a4ea4dcaa645cb992e))
* training single specie model works on toy dataset ([f367410](https://github.com/AllenOCTO/RegRex/commit/f367410c8e45b3bdb633b303bb64c482611ee71c))
* update CI workflow to cache Python environment and generate badges ([170aa88](https://github.com/AllenOCTO/RegRex/commit/170aa884c512a0e373e48f1a73e847da721a5b0f)), closes [#5](https://github.com/AllenOCTO/RegRex/issues/5)
* Update dataset handling and add synthetic bigWig creation script ([88e2542](https://github.com/AllenOCTO/RegRex/commit/88e2542285f0331f7589ba880ecccbd0adb826ca))
* update Dockerfile and dependencies for boto3 and type stubs ([c2df32d](https://github.com/AllenOCTO/RegRex/commit/c2df32d3e4d5bd60d02f2f90081cb0137220bb1d))

### Bug Fixes

* add realtime logging to ledidi sequence generation ([#46](https://github.com/AllenOCTO/RegRex/issues/46)) ([399ce67](https://github.com/AllenOCTO/RegRex/commit/399ce67b037968b583b29559dd96b8efa75b0a87))
* add reporting per cell type ([63b96da](https://github.com/AllenOCTO/RegRex/commit/63b96daf91ba0c1452b59e3415e64610a8150581))
* add toy dataset ([e461fbd](https://github.com/AllenOCTO/RegRex/commit/e461fbd55efda621391a381c89727a657ce4d0f5))
* added cosine & fixed the number of steps ([21d38c9](https://github.com/AllenOCTO/RegRex/commit/21d38c94d599a5771d6b8f6175a90a50a6246d22))
* after all bad bot ([3f19446](https://github.com/AllenOCTO/RegRex/commit/3f1944683abfe7b3839b11ad9e569229e7ce06db))
* badges push on main ([0b917e0](https://github.com/AllenOCTO/RegRex/commit/0b917e0dd65bc9c7d48751e1c89bb488e08200b2))
* better plot for lr finder? ([1d8d05e](https://github.com/AllenOCTO/RegRex/commit/1d8d05e7014f3e83f5cc20de95b3cdae50f13dcd))
* bug fixes for multi specie training ([27f3b90](https://github.com/AllenOCTO/RegRex/commit/27f3b901b4047b8e907e557c8fbe60458767fdd9))
* bug with dataloader single species ([4d8332f](https://github.com/AllenOCTO/RegRex/commit/4d8332fb7975c4111793a0a5890853e51e98e90a))
* change the name of arg for max epochs ([5fe24fe](https://github.com/AllenOCTO/RegRex/commit/5fe24fe3991bc76eeea5ad9b7feed979467d00e0))
* checkpoint resume custom dirpath ([#189](https://github.com/AllenOCTO/RegRex/issues/189)) ([c8f8e12](https://github.com/AllenOCTO/RegRex/commit/c8f8e12811b76d63381d27685e9007f0811532f3))
* chrom mapping ([#184](https://github.com/AllenOCTO/RegRex/issues/184)) ([8141619](https://github.com/AllenOCTO/RegRex/commit/8141619e57f769ad7ee0cb7e02fdf97c65264c2f))
* clarify padding logic in write_species function ([df8beca](https://github.com/AllenOCTO/RegRex/commit/df8beca9c5758ed6f4531becd190566f4bbb75bb))
* cleaner solution for grouping logs ([7f7db19](https://github.com/AllenOCTO/RegRex/commit/7f7db197c5d3decfeebec6c4696e28efc46f1453))
* comment out unused abstract methods in Callback class and skip logging for total avg loss ([e8f76ed](https://github.com/AllenOCTO/RegRex/commit/e8f76ed21e2803b3e8a16da9520b4a1e7a319341))
* correct special padding mapping in seq_to_indices function ([bc96dcd](https://github.com/AllenOCTO/RegRex/commit/bc96dcd41aee2b26a3c3454221052295ae4f08bd))
* **data:** move from `pyBigWig.stats` to intervals  ([#39](https://github.com/AllenOCTO/RegRex/issues/39)) ([6e94d4e](https://github.com/AllenOCTO/RegRex/commit/6e94d4e9c808d15fe72ae6bb61db0001ba5d1292))
* decouple zarr chunking from build batch size ([#181](https://github.com/AllenOCTO/RegRex/issues/181)) ([37ef462](https://github.com/AllenOCTO/RegRex/commit/37ef462adac048787ee888d0c23a3a314134bb0a))
* exclude badges from pre-commit ([7f1a8dd](https://github.com/AllenOCTO/RegRex/commit/7f1a8ddef18dc8e15fcda5ecaff51e71e54ddabf))
* fix accessing model with ddp and with single gpu consistently ([ee27c26](https://github.com/AllenOCTO/RegRex/commit/ee27c2640b300ff4447afd24eb0647bbce3d7538))
* fix logging the loss ([a3ceec9](https://github.com/AllenOCTO/RegRex/commit/a3ceec94bf6b1e373c165f15327e71923dc5a964))
* fix logging wandb image ([fe294ed](https://github.com/AllenOCTO/RegRex/commit/fe294ed95e8de7bfc466d50fa4a0628843fd1806))
* fix mock model in failing tests ([aee4a84](https://github.com/AllenOCTO/RegRex/commit/aee4a84d19ed56e633d5d6bda85da784ec4a935a))
* fix overwriting epochs in single specie launched at the same time ([a819b23](https://github.com/AllenOCTO/RegRex/commit/a819b2355737773173e6f4d77f3e43422bbbea4f))
* fix teh bug in single species target_names ([87a10af](https://github.com/AllenOCTO/RegRex/commit/87a10af181770cf7b1f6762d2c02e25a5f593af1))
* fix the early stopping ([53f373a](https://github.com/AllenOCTO/RegRex/commit/53f373ac607c5d032f663c1b61321cc29a3781c4))
* fix the early stopping in ddp ([7dc0746](https://github.com/AllenOCTO/RegRex/commit/7dc0746f35b52a1f9a18edf7997e55e0ecadbf2a))
* fix the training experiments ([150f110](https://github.com/AllenOCTO/RegRex/commit/150f110528d378e42d95bdde369b88fa3be50301))
* fixed branch with updated scheduler configurations ([2891f97](https://github.com/AllenOCTO/RegRex/commit/2891f97077c0b4ca1e97c6dd71b8bdfae14f15a8))
* fixed cropping in viz tracks ([18e0624](https://github.com/AllenOCTO/RegRex/commit/18e062455c043f74d5dab30386f5fc154183bb97))
* fixed logging and plotting ([c6e1eca](https://github.com/AllenOCTO/RegRex/commit/c6e1ecac701599655701ff6f688ef1fd92624e22))
* fixed mounting typo ([8c1698d](https://github.com/AllenOCTO/RegRex/commit/8c1698d4d98caa99969d328d7461d9496d7e8358))
* fixed multi-species run ([e505046](https://github.com/AllenOCTO/RegRex/commit/e5050466a0fa012d9262e156eef49e4f0841403c))
* fixed pearson correlation calculation & added reporting per cell type ([d8751e6](https://github.com/AllenOCTO/RegRex/commit/d8751e66532e1b836154de3cabd223d5ed281c72))
* fixed some bugs and set more reasonable defaults ([4c7d6cf](https://github.com/AllenOCTO/RegRex/commit/4c7d6cfa503fe7c7e13d3ea0a7ef67323ccdac6c))
* fixed tests to match redesign ([4d79946](https://github.com/AllenOCTO/RegRex/commit/4d799466053678635cfae5c12d9703024e4d231b))
* fixed tests to match the current org of the repo ([22b3d0f](https://github.com/AllenOCTO/RegRex/commit/22b3d0fb3301c25ebee34fae2fd6511ebe099b80))
* fixed the best checkpoint saving logic ([78f19ae](https://github.com/AllenOCTO/RegRex/commit/78f19ae105a963392e95e856988cb2872aa9f886))
* fixed the bug in counting components and udated teh tests ([0196502](https://github.com/AllenOCTO/RegRex/commit/0196502e9fa0e8628c4caa75b7db104d92ac44cc))
* fixed the chromosome mapping ([1971e8a](https://github.com/AllenOCTO/RegRex/commit/1971e8aa25f0fc86ade551e14469d86cd84f5208))
* fixed the mismatch between hal and fasta chromosomes in marmoset ([799bd51](https://github.com/AllenOCTO/RegRex/commit/799bd51d4d645ab552a77e992230594c54a8c8bf))
* fixes [#4](https://github.com/AllenOCTO/RegRex/issues/4) ([fed7cde](https://github.com/AllenOCTO/RegRex/commit/fed7cde2e126d760ca1e8d29e5f5c9b8c431c09d))
* fixes data leakage in splits ([c21a385](https://github.com/AllenOCTO/RegRex/commit/c21a3853849480f86e3d1257af8570acc42463dd))
* Fixes learning rate schedulers and adds init files ([9ea55c0](https://github.com/AllenOCTO/RegRex/commit/9ea55c00f4e798a068a4cf156dad73c3af9a3941))
* fixing the bugs in mock models ([3771c04](https://github.com/AllenOCTO/RegRex/commit/3771c040328a99209211a233d95d45dad2f466f2))
* handle unknown nucleotides in sequence tensor and update masking logic ([a7a5682](https://github.com/AllenOCTO/RegRex/commit/a7a5682b430272300b441219e526bda5bc753021))
* handled exceptions better in the zarr_build ([fc96077](https://github.com/AllenOCTO/RegRex/commit/fc960774fc5305fbd7039530e033fc1aef4d5fcb))
* hopefully fix epoch logging ([29b1e40](https://github.com/AllenOCTO/RegRex/commit/29b1e40e7781b091aa957dcf7e8cf59fa595a593))
* hopefully fix zigzaggy epoch plots ([6883011](https://github.com/AllenOCTO/RegRex/commit/68830115388df08236297ec0d2c4e99f1de253de))
* improve species string resolver ([0370988](https://github.com/AllenOCTO/RegRex/commit/03709885096d018015749e2fdfd47e405a902d50))
* **logger:** suppress duplicate logs from non-rank-0 processes in multi-GPU training ([#156](https://github.com/AllenOCTO/RegRex/issues/156)) ([fb4e3f6](https://github.com/AllenOCTO/RegRex/commit/fb4e3f6f89bef7c80f38ab1cabc56bc587459fe2))
* loss here doesn't have to be necessarily positive ([d911ee4](https://github.com/AllenOCTO/RegRex/commit/d911ee4d610bc46643436be4841fb6a0d9f938c3))
* loss here doesn't have to be necessarily positive & switch padding form 5 to -1 ([4b86c2a](https://github.com/AllenOCTO/RegRex/commit/4b86c2aec66546ffe7ca51c314ca401450dbb469))
* markdown offenses fixed to work with precommit branch ([12ad542](https://github.com/AllenOCTO/RegRex/commit/12ad542886fbd1f39bb4826609a23519e0a3816c))
* minor fixes & changes to defaults ([#54](https://github.com/AllenOCTO/RegRex/issues/54)) ([8033b99](https://github.com/AllenOCTO/RegRex/commit/8033b9903b4add15d5ec493d29b9d3a5035045da))
* move from mean to sum for agg holding, remove outlier ([f341e93](https://github.com/AllenOCTO/RegRex/commit/f341e93f96d62e80fc5d4b4a244c6e30c92084be))
* move to logger and fix the configs ([d135195](https://github.com/AllenOCTO/RegRex/commit/d135195f5b229ed3a93a983f23298ca99c44d93b))
* pin lightning away from compromised versions 2.6.2 and 2.6.3 ([#131](https://github.com/AllenOCTO/RegRex/issues/131)) ([3d50a76](https://github.com/AllenOCTO/RegRex/commit/3d50a7626b429cf1db5ecdc0f0c3241715131fea))
* pretrained borzoi output bins ([#120](https://github.com/AllenOCTO/RegRex/issues/120)) ([0cc81f9](https://github.com/AllenOCTO/RegRex/commit/0cc81f95f25087661baf226a0113a3ee2e12eb82))
* provide committers apikey ([50c45b6](https://github.com/AllenOCTO/RegRex/commit/50c45b6d9e4c7658bca62d594d1bb3c710d93d03))
* remove assertion for positive loss ([afb25f3](https://github.com/AllenOCTO/RegRex/commit/afb25f38b413c6e779a368c959b1fbedf183110a))
* remove commented-out epoch logging in log_batch function ([d58d0fa](https://github.com/AllenOCTO/RegRex/commit/d58d0fa6df420633c2f7716cc6bacd533d948c6f))
* remove debugging and hide docs for now ([487c36c](https://github.com/AllenOCTO/RegRex/commit/487c36c32f9e12c28fbb77620513b1231d8468da))
* remove on_step logging from validation ([d63d289](https://github.com/AllenOCTO/RegRex/commit/d63d28928f8f632d633cdea93f4c0f4c7d8fa631))
* remove schema from release json ([68b01c9](https://github.com/AllenOCTO/RegRex/commit/68b01c9dc761ef6ef201c3ae06309810df85498c))
* remove species reference from overlap and toy configuration files ([789869e](https://github.com/AllenOCTO/RegRex/commit/789869efb933a0181187170c6050202b6d87594f))
* remove the SMC from marmoset ([2d25c98](https://github.com/AllenOCTO/RegRex/commit/2d25c98e5e3df2c0674226b0c0aa19c95e739e05))
* remove wandb run type ([c21ac35](https://github.com/AllenOCTO/RegRex/commit/c21ac35f3d009fc19c7c324c4f2a626f825d0a1c))
* removed duplicated save_checkpoints ([e533436](https://github.com/AllenOCTO/RegRex/commit/e533436bf86ea94345d0642d66805b6527771dd4))
* renamed the args and set defaults ([4a95118](https://github.com/AllenOCTO/RegRex/commit/4a95118ad50618a86ba2eef9b1cb21145443da1e))
* reorganize flash-attn dependency in pyproject.toml and uv.lock ([34f7589](https://github.com/AllenOCTO/RegRex/commit/34f758957b70b8d2be644dac6951476d5a9e2a92))
* replace 5s with -1 in sequence processing for single and multi-species batches ([afba9b0](https://github.com/AllenOCTO/RegRex/commit/afba9b0f214cae36e9e5178b517d3a4531dfc757))
* replace general token with PR specific one ([efb9b85](https://github.com/AllenOCTO/RegRex/commit/efb9b85f5c6d36d1e1cc9f2df2aa6a749fe97e00))
* reverse complement preserves N and padding in index-mode sequences ([#95](https://github.com/AllenOCTO/RegRex/issues/95)) ([a07c78d](https://github.com/AllenOCTO/RegRex/commit/a07c78d23fe50ca93edea0f630dbe4e06ecf85af))
* reverted back to epoch ([0020089](https://github.com/AllenOCTO/RegRex/commit/0020089f5b718f11d4027cecc8e26fe2e885a479))
* scheduler ([a72db58](https://github.com/AllenOCTO/RegRex/commit/a72db58f44b2614b62b06de0f034c6af37d911c1))
* sequence dtype & ontology split assignments  ([#33](https://github.com/AllenOCTO/RegRex/issues/33)) ([eac02ef](https://github.com/AllenOCTO/RegRex/commit/eac02ef9e4cc7c4183be0fc48181ef89b6032914))
* ship package data with wheel and fix borzoi target name parsing ([#119](https://github.com/AllenOCTO/RegRex/issues/119)) ([57e7ef3](https://github.com/AllenOCTO/RegRex/commit/57e7ef3a1f892c368e087dd489ab55038615dfa7))
* sort per cell type metrics hopefully ([51a22c2](https://github.com/AllenOCTO/RegRex/commit/51a22c2252a56c2dad22db7b46ce8be508780f98))
* species names / filepaths ([c663f65](https://github.com/AllenOCTO/RegRex/commit/c663f6522846be932ca6b2d204554e9536e00156))
* strong feelings about hydra atm ([bdabed1](https://github.com/AllenOCTO/RegRex/commit/bdabed1e8cd87b0564e09c17ee2af986d7258c9d))
* types for yaml saving ([ad1f4d3](https://github.com/AllenOCTO/RegRex/commit/ad1f4d30b27d8047346d6441fed24121a707670c))
* typo ([684a963](https://github.com/AllenOCTO/RegRex/commit/684a9633b74d8fe88058d06660a4075f4a91cda3))
* typo ([51ee754](https://github.com/AllenOCTO/RegRex/commit/51ee7547cf8a5c82b885f4daa990ab74e692843a))
* typo omega listconfig ([d7df335](https://github.com/AllenOCTO/RegRex/commit/d7df3356c6ab76c63c11220b21258fe1c5980d2d))
* typo with the specie name ([5d7fdf7](https://github.com/AllenOCTO/RegRex/commit/5d7fdf713ccd00702209b307e37cb14603121219))
* typos and bugs in beaker experiments ([c497651](https://github.com/AllenOCTO/RegRex/commit/c4976515f97c39aae33473142ed9e7941aa1ab12))
* typos in  broken tests ([5175797](https://github.com/AllenOCTO/RegRex/commit/51757973c8b5575f5ea7219a62b106fd7d03f53a))
* unify sequence handling ([#105](https://github.com/AllenOCTO/RegRex/issues/105)) ([8716124](https://github.com/AllenOCTO/RegRex/commit/87161246cfe089a3eedf51167ae488c7b9600e42))
* update bigwig_bins_strict to handle no signal as valid data ([6334c45](https://github.com/AllenOCTO/RegRex/commit/6334c45d3081cbeecd3e6d3a03e29a134c3fe6b8))
* update checkpoint directory paths in config files ([93ca6dc](https://github.com/AllenOCTO/RegRex/commit/93ca6dce437b0bf4f1cdaf9e754b8de933f57cef))
* update checkpoint paths in multi species training configurations ([94c3c98](https://github.com/AllenOCTO/RegRex/commit/94c3c98faba5eca261e7081a4edd4cef5530b96d))
* update create_component_splits to use greedy bin-packing for better split ratios ([7f89de9](https://github.com/AllenOCTO/RegRex/commit/7f89de9c855cfd0420d65c29dd9d2e08e7abfb48))
* update dataset paths in test_gpu_single.yaml ([de3fe63](https://github.com/AllenOCTO/RegRex/commit/de3fe63393f58d270ed44d298472cd6de53ebefc))
* update dir & data vars ([1e2b4ac](https://github.com/AllenOCTO/RegRex/commit/1e2b4ac41e341b17e32a99f8ac0f3c375cdd3b3f))
* update id format in write_species to use underscores instead of colons ([f931916](https://github.com/AllenOCTO/RegRex/commit/f931916a1e71df912f4c2475094694ed43aa6ab6))
* update logging configuration and clean up DataLoader test script ([c387ef2](https://github.com/AllenOCTO/RegRex/commit/c387ef2a159fbda1c9c53f8a6df922ca7db6f108))
* update output directory paths in config for wandb and training checkpoints ([ce5e134](https://github.com/AllenOCTO/RegRex/commit/ce5e1341655fa533d2fe7d81560b54d55aff3f1d))
* update output directory references in config for wandb and training ([d6b220c](https://github.com/AllenOCTO/RegRex/commit/d6b220c2c54506a75e2d8fd698593eff9106fcc7))
* update setup-uv action to version 7 ([72b005b](https://github.com/AllenOCTO/RegRex/commit/72b005b6092da591e44f6f9b4f63bf23e4337816))
* update species names in generate_zarr_config to use full scientific names ([8a674a0](https://github.com/AllenOCTO/RegRex/commit/8a674a0d776c9cd4c3825ee955a8852aa116b9e1))
* update species string resolver for single and multi-species support ([800b3de](https://github.com/AllenOCTO/RegRex/commit/800b3debbd93d7804c107795fcc8e98f1a23f5c3))
* update toy.yaml configuration for dataset paths and batch size ([383d048](https://github.com/AllenOCTO/RegRex/commit/383d048858e7f953615d6d0525be3c2958544afc))
* update wandb and checkpoint directory paths in config ([c93af01](https://github.com/AllenOCTO/RegRex/commit/c93af01b4cc4018d31239fb89d0f2c447749503a))
* update WandB logging for batch and epoch metrics ([fc18d3e](https://github.com/AllenOCTO/RegRex/commit/fc18d3e73f933d20f38d9951bcc90c60dc9b87ff))
* updated trainer tests ([b27b373](https://github.com/AllenOCTO/RegRex/commit/b27b373eee9b96b9ae57e28ba62423a41c11780d))
* w&b logging & add callbacks ([#9](https://github.com/AllenOCTO/RegRex/issues/9)) ([e7a89d5](https://github.com/AllenOCTO/RegRex/commit/e7a89d5294f583f9d325d17f88508414204762dc))

### Documentation

* add docstring for max_grad_norm ([76b55da](https://github.com/AllenOCTO/RegRex/commit/76b55da86d4ffc49065ded7186a5707a35185869))
* add documentation ([#47](https://github.com/AllenOCTO/RegRex/issues/47)) ([36846cc](https://github.com/AllenOCTO/RegRex/commit/36846cc533d4f91b0fd5e4e1b6d008897949b50e))
* add lightning as dep ([1b18528](https://github.com/AllenOCTO/RegRex/commit/1b1852852c485edbadb98e9ace147ef976b67313))
* added docs on resuming from checkpoint ([c207ff0](https://github.com/AllenOCTO/RegRex/commit/c207ff0af877e5be7357bd5377412376c2e316cf))
* **agents:** scope/design, reuse & review guidance ([#216](https://github.com/AllenOCTO/RegRex/issues/216)) ([cda95a2](https://github.com/AllenOCTO/RegRex/commit/cda95a222abc4ca08ef8c857f9ea8d9908cb2dbe))
* fix and sync documentation ([#88](https://github.com/AllenOCTO/RegRex/issues/88)) ([d220104](https://github.com/AllenOCTO/RegRex/commit/d220104e2ff4b3f1572e11666e701b6b8255eebc))
* fix typos ([03ddd0b](https://github.com/AllenOCTO/RegRex/commit/03ddd0bf88ef0b45eedf47308332a3ac254d4fdc))
* improved docs for toy dataset ([f9be21c](https://github.com/AllenOCTO/RegRex/commit/f9be21c16ec4922da326a033170e5bf3e6715343))
* set up structured agent instruction files ([#153](https://github.com/AllenOCTO/RegRex/issues/153)) ([032cdaf](https://github.com/AllenOCTO/RegRex/commit/032cdaffca5e7987a4ba9be2f02a8b1175395881))
* update handling of within-species overlaps in orthology index building ([e4e84e8](https://github.com/AllenOCTO/RegRex/commit/e4e84e881c0d0e29d8c0eb3d7867b096db27e217))
* update README and add data preparation guides for single and multi-species datasets ([dc97741](https://github.com/AllenOCTO/RegRex/commit/dc97741619571fd832adaaf2412f24a74df67ee1))
* update README for clarity and consistency & update experiments and defaults ([4ed4415](https://github.com/AllenOCTO/RegRex/commit/4ed4415898e95aff8c837afdc088498eef565672))
* update README with installation instructions and usage details ([6170781](https://github.com/AllenOCTO/RegRex/commit/617078135dfc8146bc394d54965f588dba71f1d1))
* updated README ([928c42d](https://github.com/AllenOCTO/RegRex/commit/928c42dfe7a51a400dc0a781bcafc6bbb9a67d89))

### Code Refactoring

* add parallel processing to zarr_build and added test to average ([b467576](https://github.com/AllenOCTO/RegRex/commit/b46757688d5dd434aa34f38b09cc6058f188989f))
* change how to handle splits in single and multi species ([8a28358](https://github.com/AllenOCTO/RegRex/commit/8a2835836fe2c7962f047a466650134537ef735f))
* clarify approach to training data windows and update section titles ([57ec2a1](https://github.com/AllenOCTO/RegRex/commit/57ec2a1389adf455b832bedd78a1bb4a29024fbc))
* clean up config directory ([#145](https://github.com/AllenOCTO/RegRex/issues/145)) ([37d10f6](https://github.com/AllenOCTO/RegRex/commit/37d10f67de128ae47aa04bead11b52c386f29338))
* clean up enformer wrapper ([f74df15](https://github.com/AllenOCTO/RegRex/commit/f74df155decc0f3862bb026866e0a23f3109a940))
* clean up the org of the config files ([e9deb14](https://github.com/AllenOCTO/RegRex/commit/e9deb14d3cf5b226e5482b82eacdb1125e8f9de7))
* clean up the org of the files, moved the species to experiment ([129a1c7](https://github.com/AllenOCTO/RegRex/commit/129a1c7875230a11742afb4c7a3102fb23ede555))
* cleaned up signal aggregation ([8b94f9e](https://github.com/AllenOCTO/RegRex/commit/8b94f9ede2623eff9fdaaf31dd741b6f2dd9aa7a))
* consolidate model loading into a single load_model entry point ([#242](https://github.com/AllenOCTO/RegRex/issues/242)) ([7c1b677](https://github.com/AllenOCTO/RegRex/commit/7c1b67710013c6104d80b2200815a3ec4b14567f))
* cut on code duplication in tests ([c19a4e9](https://github.com/AllenOCTO/RegRex/commit/c19a4e91c4f146efa62f83e1f819ebf3c6ec7537))
* fix mypy complaints ([d74331b](https://github.com/AllenOCTO/RegRex/commit/d74331b8f241355ff4d50acef18c0940c0751c44))
* follow improved imports, modify defaults to transformer reasonable choices ([72da10a](https://github.com/AllenOCTO/RegRex/commit/72da10aab9143e1281e627c3a50336f434f056f8))
* llmed the data readme for readability ([aaea3c0](https://github.com/AllenOCTO/RegRex/commit/aaea3c0c40edb5aa32c3182b76fe770e0fadd603))
* move config to hydra ([0fc6651](https://github.com/AllenOCTO/RegRex/commit/0fc66519ffe155acbe3286fcf8be9d4b970f48d7))
* move data processing to enhancer-designer-data repo ([7774620](https://github.com/AllenOCTO/RegRex/commit/7774620298853547fd8074ec197f7acbe4ae041a))
* move notebooks to separate repo ([c82364c](https://github.com/AllenOCTO/RegRex/commit/c82364c39fb5ab1a5e8d5c71c673fec23a7d77f6))
* move training into lightning, cleaned up metrics ([abbdea8](https://github.com/AllenOCTO/RegRex/commit/abbdea825c34b266ec8df301c0145cf4b897c84e))
* optimize Pearson correlation calculation and metrics tracking ([0c74995](https://github.com/AllenOCTO/RegRex/commit/0c74995b90b17d69ac0d396764241dfac856c680))
* organize configs ([72a2585](https://github.com/AllenOCTO/RegRex/commit/72a2585034c73407032d0ac2ed5bcd8022db5aff))
* organized configs ([686f2ee](https://github.com/AllenOCTO/RegRex/commit/686f2eedf0d7e3d1af131faa238f30cb3c19d81a))
* remove deprecated Enformer finetuning code ([#237](https://github.com/AllenOCTO/RegRex/issues/237)) ([79f5ec2](https://github.com/AllenOCTO/RegRex/commit/79f5ec2130116bc3a4e1d2c2c7f6cba40da336f0))
* remove unused return values in validation batch processing ([2e8ee21](https://github.com/AllenOCTO/RegRex/commit/2e8ee21eefda083bd0b0aa4595ba1c44fd351fd6))
* rename EnformerDataModule to ZarrDataModule ([1e3170f](https://github.com/AllenOCTO/RegRex/commit/1e3170fc29f4fbfb2623403364f56e0c9a1680de))
* rename Enhancer Designer to RegRex ([#239](https://github.com/AllenOCTO/RegRex/issues/239)) ([552f31e](https://github.com/AllenOCTO/RegRex/commit/552f31ee2df805223c26c9e6d3cb7f885c22d369))
* reorganize configs in more natural order ([f7b2e75](https://github.com/AllenOCTO/RegRex/commit/f7b2e753374a50eeeaab24254f50f4d28310ee38))
* reorganized the dataset & training in lightning ([3ad198f](https://github.com/AllenOCTO/RegRex/commit/3ad198facc458d7a224ef3d5f1a6ec9e8cd5248d))
* restructured training with passing (sic!) tests ([c8b92fb](https://github.com/AllenOCTO/RegRex/commit/c8b92fb53645eb49126af275ffb5207d24e26482))
* shut down mypy errors ([95d267f](https://github.com/AllenOCTO/RegRex/commit/95d267fdb68d2da119dc520150f39bbb5c012761))

### Tests

* add passing callback tests ([599a07d](https://github.com/AllenOCTO/RegRex/commit/599a07d24256c52d1ae19d8f3a796b8fb754a9cc))
* early stopping and checkpoints working; closes [#3](https://github.com/AllenOCTO/RegRex/issues/3) ([f8e2c2c](https://github.com/AllenOCTO/RegRex/commit/f8e2c2c1d23e6ab6a4af33ca450da0b309ed8e93))
* sanity check for zarrs ([6df67ed](https://github.com/AllenOCTO/RegRex/commit/6df67ed3c140d7e0257efcfe00594efce95cd62a))
* saved passing exp for testing early stopping ([ec75797](https://github.com/AllenOCTO/RegRex/commit/ec75797f1470c135133ff41ed86b22677ba31354))
* test badges commit ([bb9e444](https://github.com/AllenOCTO/RegRex/commit/bb9e4440277af1db5824ed755f71376198cc7c78))
* test badges generation ([3fdb7f8](https://github.com/AllenOCTO/RegRex/commit/3fdb7f840d967170653ebb01c1673bdec0a6b1ca))
* train model before merging ([96e3a66](https://github.com/AllenOCTO/RegRex/commit/96e3a66bbe460297f39b7cf2623700387932ad6f))

### CI/CD

* add GitHub Action to label PRs based on size ([#214](https://github.com/AllenOCTO/RegRex/issues/214)) ([444bb46](https://github.com/AllenOCTO/RegRex/commit/444bb4664c92a09e289ae2feac6e97bbc1b4ac21))
* add workflow to close issues on merge to dev ([#205](https://github.com/AllenOCTO/RegRex/issues/205)) ([930e689](https://github.com/AllenOCTO/RegRex/commit/930e689d809b38a5cfc81e1e99f52eeb0d10533d))
* added caching to github actions ([741d637](https://github.com/AllenOCTO/RegRex/commit/741d6376d85ce6a9d889773cc0f96cf337a59e40))

### Miscellaneous

* add model parameter counts to wandb config for better tracking ([440f553](https://github.com/AllenOCTO/RegRex/commit/440f553e3250e9a3890b32591899b390c8172167))
* add TODO ([1ad443d](https://github.com/AllenOCTO/RegRex/commit/1ad443d0db5b10175193ac0cf7eb2b6eb3c7bb76))
* added beaker image notes ([80f4318](https://github.com/AllenOCTO/RegRex/commit/80f431849eec279a8c242b9c8aacea35492ba9e5))
* clean up logging messages ([0ec7861](https://github.com/AllenOCTO/RegRex/commit/0ec78617bc7f810b72e378c322f3d8c597ac6a1f))
* cleaned up env deps ([bd516c7](https://github.com/AllenOCTO/RegRex/commit/bd516c708af47025d6870949de740b1ed8090ec4))
* cleanup leftovers ([8874726](https://github.com/AllenOCTO/RegRex/commit/88747262ecd29c8d2117515b5701d98d8df19c08))
* **main:** release enhancerdesigner 0.1.1 ([#115](https://github.com/AllenOCTO/RegRex/issues/115)) ([5648bba](https://github.com/AllenOCTO/RegRex/commit/5648bba60af14db8f73576c403176402418165c9))
* **main:** release enhancerdesigner 0.2.0 ([#167](https://github.com/AllenOCTO/RegRex/issues/167)) ([cf113ca](https://github.com/AllenOCTO/RegRex/commit/cf113ca7a1724cd726a7f3d2c7f423afc7fb2100))
* merge dev into main ([#166](https://github.com/AllenOCTO/RegRex/issues/166)) ([36fd8e3](https://github.com/AllenOCTO/RegRex/commit/36fd8e33749e05041ad6b5862ecc278ac627cd4f))
* minor fixes ([8ec33f1](https://github.com/AllenOCTO/RegRex/commit/8ec33f13647db156bd606420b9f816b7dcbb9f9e))
* minor fixes, removed data from gitignore to include code in data module ([e61d290](https://github.com/AllenOCTO/RegRex/commit/e61d2902f7f0818076acf580236e4657119d3fc0))
* remove debugging code and update output directory structure for multi-species data preparation ([c16d411](https://github.com/AllenOCTO/RegRex/commit/c16d4116290885f8c1f22cf5b72f6820845670f5))
* remove obsolete correlation tracking test script ([9dd967b](https://github.com/AllenOCTO/RegRex/commit/9dd967ba44a34c34f1c66329729ad3224f3e08f4))
* update GitHub Actions workflow to remove Python version matrix and simplify setup; add badges? ([b96b3ef](https://github.com/AllenOCTO/RegRex/commit/b96b3ef027c902960f6800bedc61fdd7008c6466))
* update TODO ([9ba31f7](https://github.com/AllenOCTO/RegRex/commit/9ba31f7e84d0f3ce9bb54c1b02672c679f7a6fb5))
* update TODOs ([b43b157](https://github.com/AllenOCTO/RegRex/commit/b43b1570927c73531245268f6ef260542bebeb7b))
* update training configurations and improve AMP usage in trainer ([66e2982](https://github.com/AllenOCTO/RegRex/commit/66e2982e725abc659c41bb39b3bcc113cd41b42d))

## [0.2.0](https://github.com/AllenOCTO/enhancer-designer/compare/enhancerdesigner-v0.1.1...enhancerdesigner-v0.2.0) (2026-05-22)

### ⚠ BREAKING CHANGES

* Add Base and Sequence/GenomicData classes for simplified data handling for analysis/inference ([#118](https://github.com/AllenOCTO/enhancer-designer/issues/118))

### Features

* Add Base and Sequence/GenomicData classes for simplified data handling for analysis/inference ([#118](https://github.com/AllenOCTO/enhancer-designer/issues/118)) ([6e91f70](https://github.com/AllenOCTO/enhancer-designer/commit/6e91f708a07590ca029bfa8c14dee70b1dc1ccbd))
* add parallel execution to pytest suite ([#128](https://github.com/AllenOCTO/enhancer-designer/issues/128)) ([1a99d60](https://github.com/AllenOCTO/enhancer-designer/commit/1a99d60b1bd6355e9407dbbbd8162f8cfff9b9d8))
* add range-based input_mask and FASTA output parser ([#116](https://github.com/AllenOCTO/enhancer-designer/issues/116)) ([e6e2875](https://github.com/AllenOCTO/enhancer-designer/commit/e6e28751e9e0278f264768368e6400e551d4a772))
* **hub:** add HuggingFace Hub integration for private model access and pushing ([#142](https://github.com/AllenOCTO/enhancer-designer/issues/142)) ([b53207b](https://github.com/AllenOCTO/enhancer-designer/commit/b53207b0c931f831acd0de3ac7b397482a6c42df))
* stable checkpoint directory, auto-resume, and W&B run continuity ([#141](https://github.com/AllenOCTO/enhancer-designer/issues/141)) ([5b12afc](https://github.com/AllenOCTO/enhancer-designer/commit/5b12afccb6e0919e11261e5991c81af923e78c6f))

### Bug Fixes

* **logger:** suppress duplicate logs from non-rank-0 processes in multi-GPU training ([#156](https://github.com/AllenOCTO/enhancer-designer/issues/156)) ([e5d8820](https://github.com/AllenOCTO/enhancer-designer/commit/e5d882010956193de3d069dccf0749e8f164a60d))
* pin lightning away from compromised versions 2.6.2 and 2.6.3 ([#131](https://github.com/AllenOCTO/enhancer-designer/issues/131)) ([e805b5a](https://github.com/AllenOCTO/enhancer-designer/commit/e805b5a16115ad6cc6f94423967d3e8ab5d14411))
* pretrained borzoi output bins ([#120](https://github.com/AllenOCTO/enhancer-designer/issues/120)) ([7450483](https://github.com/AllenOCTO/enhancer-designer/commit/7450483908a401f4c3fd7877c730ed669c8af7cc))
* ship package data with wheel and fix borzoi target name parsing ([#119](https://github.com/AllenOCTO/enhancer-designer/issues/119)) ([d4f73bf](https://github.com/AllenOCTO/enhancer-designer/commit/d4f73bf9fe275b0c586b282bab770edd9bb9f982))

### Documentation

* set up structured agent instruction files ([#153](https://github.com/AllenOCTO/enhancer-designer/issues/153)) ([489f7e9](https://github.com/AllenOCTO/enhancer-designer/commit/489f7e97dfce9b40aadf12692bccb9fc7240aecc))

### Code Refactoring

* clean up config directory ([#145](https://github.com/AllenOCTO/enhancer-designer/issues/145)) ([28edd98](https://github.com/AllenOCTO/enhancer-designer/commit/28edd98d834958d1ff3bcdc24007c52aca8e7790))

### Miscellaneous

* merge dev into main ([#166](https://github.com/AllenOCTO/enhancer-designer/issues/166)) ([abc4801](https://github.com/AllenOCTO/enhancer-designer/commit/abc4801b9836043a7e698f6f3503dd3d405ae40b))

## [0.1.1](https://github.com/AllenOCTO/enhancer-designer/compare/enhancerdesigner-v0.1.0...enhancerdesigner-v0.1.1) (2026-03-26)

### Features

* add batch size calculation for distributed training ([ce4524a](https://github.com/AllenOCTO/enhancer-designer/commit/ce4524a96e7941513d96ddbd403e5783d8f061c1))
* add borzoi ([#108](https://github.com/AllenOCTO/enhancer-designer/issues/108)) ([87d9d43](https://github.com/AllenOCTO/enhancer-designer/commit/87d9d434f641d7de044a356a8a4fb51087af7ca6))
* add contirbution scores ([#96](https://github.com/AllenOCTO/enhancer-designer/issues/96)) ([a34c424](https://github.com/AllenOCTO/enhancer-designer/commit/a34c424db9b4b4e5a7063df698ad7d348b0bc8c8))
* add create_bin_mask_from_sequence function for bin-level masking from sequence padding & apply llms suggestions ([5ba3cdd](https://github.com/AllenOCTO/enhancer-designer/commit/5ba3cddef5bcf405513573c839eba6213e4b6bab))
* add data splits ([d202cf5](https://github.com/AllenOCTO/enhancer-designer/commit/d202cf585c8a28c7f41a619b143d9cbb593ea8ce))
* add Dockerfile and update README for GPU setup and testing ([5734949](https://github.com/AllenOCTO/enhancer-designer/commit/5734949de94e8ee6adba1be3535f9ce1330f825b))
* add early stopping & fix saving checkpoints ([#6](https://github.com/AllenOCTO/enhancer-designer/issues/6)) ([38b425f](https://github.com/AllenOCTO/enhancer-designer/commit/38b425f178c97ffeb51b6b27b140afa14f1dc80e))
* add early stopping and saving best checkpoint ([b0383a3](https://github.com/AllenOCTO/enhancer-designer/commit/b0383a3060415de271cb3c8a7afa06e2520eddb0))
* add Enfomer single specie and multiple species training ([#1](https://github.com/AllenOCTO/enhancer-designer/issues/1)) ([4c2fc49](https://github.com/AllenOCTO/enhancer-designer/commit/4c2fc491abe90536154c15595f93c949acee9c38))
* add function to compute within-species overlaps and integrate into orthology index building ([bda3944](https://github.com/AllenOCTO/enhancer-designer/commit/bda3944d249c68637d1b91b96af8ad9091dc4b2f))
* add generate_zarr_config script for building zarr config from bigwig directory ([c86fb22](https://github.com/AllenOCTO/enhancer-designer/commit/c86fb22b647bc861a40eb41a760971300dcb772d))
* add homology scores to zarrs ([0b70ba6](https://github.com/AllenOCTO/enhancer-designer/commit/0b70ba6d39bf8703e8e9da0ce18f3b34dfc9915d))
* add initial configuration and data processing files for enhancer designer ([d98d2bb](https://github.com/AllenOCTO/enhancer-designer/commit/d98d2bbef11276e44ada562d86b5713bf8b33581))
* add learning rate finder ([f3e1389](https://github.com/AllenOCTO/enhancer-designer/commit/f3e1389cf1365e824b0321285081c5b4726df89f))
* add ledidi vector optimaztion ([#57](https://github.com/AllenOCTO/enhancer-designer/issues/57)) ([5c4f19b](https://github.com/AllenOCTO/enhancer-designer/commit/5c4f19bc953cee5ea1e8082cf6b4532e77140aa8))
* add logger utility with GPU/RAM monitoring and update dependencies ([7533c46](https://github.com/AllenOCTO/enhancer-designer/commit/7533c465b8dff13854c06319f4bd95c6a7db6640))
* add losses ([842337c](https://github.com/AllenOCTO/enhancer-designer/commit/842337c5236a739f20de538dd83bc7caf58cbb61))
* add model zoo ([#109](https://github.com/AllenOCTO/enhancer-designer/issues/109)) ([8e66755](https://github.com/AllenOCTO/enhancer-designer/commit/8e667552ddc5437d9294397d83244b8414bec9fe))
* add options to skip within-species edges and set overlap threshold in orthology index building ([6d8f664](https://github.com/AllenOCTO/enhancer-designer/commit/6d8f664ee66209657d019050278056930c453e3b))
* add Pearson correlation tracking callbacks and integrate into training process ([06f64cb](https://github.com/AllenOCTO/enhancer-designer/commit/06f64cbfadbc40428e78c1228bbb704099cff96f))
* add plotting callbacks ([0d5c441](https://github.com/AllenOCTO/enhancer-designer/commit/0d5c44128f81397221922122c80426d159883152))
* add process_paired_overlaps script to collapse the pairs of overlaps to useable set ([b432fd2](https://github.com/AllenOCTO/enhancer-designer/commit/b432fd2b6be724ca44da7a8de56befa0ccbb59a1))
* add release ([#114](https://github.com/AllenOCTO/enhancer-designer/issues/114)) ([8c46d5d](https://github.com/AllenOCTO/enhancer-designer/commit/8c46d5d59070f48470c47847cbcc02cb504bd3d8))
* add resume from checkpoint ([ba20f4b](https://github.com/AllenOCTO/enhancer-designer/commit/ba20f4b376885ff51d6e8f5b33112b67758e437d))
* add reverse complement augmentation to SingleSpecieDataset ([#74](https://github.com/AllenOCTO/enhancer-designer/issues/74)) ([66b2902](https://github.com/AllenOCTO/enhancer-designer/commit/66b2902e12c6bf7b732fe70c41b0dd9488801700))
* add script to remap chromosome names (marmoset) in orthology graph ([7357fcb](https://github.com/AllenOCTO/enhancer-designer/commit/7357fcb6552ed6b9b8f4a11eeab25e21b163e6ef))
* add scripts for bigwig file matching and cleanup process ([ac093a1](https://github.com/AllenOCTO/enhancer-designer/commit/ac093a184bf55b0da9402b946a8d03b2a0e3feee))
* add single specie test configuration for quick setup and training ([03d4b3d](https://github.com/AllenOCTO/enhancer-designer/commit/03d4b3d4a14f277d99c07438922ce093c649c019))
* add support for multiple LLM setups ([#63](https://github.com/AllenOCTO/enhancer-designer/issues/63)) ([214f0af](https://github.com/AllenOCTO/enhancer-designer/commit/214f0afc3904e0fc9604effc3b222ba47c5ec977))
* add synteny analysis module and CLI script for conservation analysis ([c271fde](https://github.com/AllenOCTO/enhancer-designer/commit/c271fdec1e9aaa1522ca7fb4511d2a5ef92dacfb))
* add tests for zarr_build ([8ea5901](https://github.com/AllenOCTO/enhancer-designer/commit/8ea59012cf3780108652901bc8656d9851bdf693))
* add training jobs & organized testing jobs ([99463dd](https://github.com/AllenOCTO/enhancer-designer/commit/99463dd4edca22b268fde6045fac40803aacbdda))
* add utility script to inspect checkpoint files ([c1d64bb](https://github.com/AllenOCTO/enhancer-designer/commit/c1d64bb32b56ee35643e17002b07a5b564b0155a))
* add verification script to sanity check triplets ([8290415](https://github.com/AllenOCTO/enhancer-designer/commit/8290415512bfafa3c5dc4ebc7b0df12a68b7104d))
* add warmup and AMP ([d166e1f](https://github.com/AllenOCTO/enhancer-designer/commit/d166e1fdf6a7af2d49d2494764564ddda53838fe))
* added cell types to dataset ([b515d48](https://github.com/AllenOCTO/enhancer-designer/commit/b515d4829bc6d5670ad9130520451c89f9bbf977))
* added experiments ([d6e772f](https://github.com/AllenOCTO/enhancer-designer/commit/d6e772fd20971917f561e2208978a9d96f7c3f60))
* added plotting to lr finder callback ([a7aa1de](https://github.com/AllenOCTO/enhancer-designer/commit/a7aa1deec7a16b09e5c596330feee58a2619ecc7))
* added retraining single and multiple speices Enformer ([4c2fc49](https://github.com/AllenOCTO/enhancer-designer/commit/4c2fc491abe90536154c15595f93c949acee9c38))
* added scheduler and cleaned up defaults ([204a1d7](https://github.com/AllenOCTO/enhancer-designer/commit/204a1d7c0a8dfb05a4faaae381ce6d0cc7055fea))
* added script to generate tasks in a job beaker ([3f675e6](https://github.com/AllenOCTO/enhancer-designer/commit/3f675e6c54f3dac4d50710c2a25ec0167279dbe0))
* added wrapper for scheduler ([e59393c](https://github.com/AllenOCTO/enhancer-designer/commit/e59393cb956468f55e1becbaed272a2c23983bc9))
* enhance early stopping logging and update checkpoint saving documentation per copilot suggestion ([45d3c46](https://github.com/AllenOCTO/enhancer-designer/commit/45d3c46cf9917a600e95ad7978a5e50b076c03c9))
* handle shorter inputs & add genomic seqs ([#48](https://github.com/AllenOCTO/enhancer-designer/issues/48)) ([5bf7a4f](https://github.com/AllenOCTO/enhancer-designer/commit/5bf7a4fe8d4ceac8f702f7752f5c533e7cefea30))
* implement AMP training support and learning rate scheduler in trainer ([696921e](https://github.com/AllenOCTO/enhancer-designer/commit/696921e14182f64448afb4cfe12245bd4c7d0fb9))
* implement cell type union mapping ([8171838](https://github.com/AllenOCTO/enhancer-designer/commit/817183895c68bae0ba707953b5e2411ac5c49890))
* implement OrthologyZarrDataset and add test script for DataLoader validation ([a9f3562](https://github.com/AllenOCTO/enhancer-designer/commit/a9f35620fce3d0a69a55b74af8ace4d8cfd68b09))
* implement single specie and multi species random dataloaders ([76ec077](https://github.com/AllenOCTO/enhancer-designer/commit/76ec07789ac166f4e3f881337faff5dd83b993ee))
* implemented parts of data prep in a pipeline script ([545573f](https://github.com/AllenOCTO/enhancer-designer/commit/545573f474cfedc2b325f7cabf69b6094d8250c5))
* improved the config handling, changed chunk size & cleaned up ([66a4c9e](https://github.com/AllenOCTO/enhancer-designer/commit/66a4c9ec0a5747ab0cf1febdb9aa0ae3e052c57d))
* modified the linewar_warmup_cosine scheduler, minor refactors & bug fixes ([#34](https://github.com/AllenOCTO/enhancer-designer/issues/34)) ([02b4ea9](https://github.com/AllenOCTO/enhancer-designer/commit/02b4ea997a42177c474e5b7085a4cf9a0e083ba6))
* move metrics to torchmetrics ([#87](https://github.com/AllenOCTO/enhancer-designer/issues/87)) ([ea5670a](https://github.com/AllenOCTO/enhancer-designer/commit/ea5670af9411eb0eb72224b7c262e9c9ac5f17a8))
* resume from checkpoints ([9493607](https://github.com/AllenOCTO/enhancer-designer/commit/9493607a3887ed19c331ec757c2b316544d1c7ff))
* simplify the dataset preparation to include single-species and make it as useful ([4b24132](https://github.com/AllenOCTO/enhancer-designer/commit/4b24132a4f638e26518d9a3e87631aaa6c8141a8))
* support abstract oracle in generation ([#69](https://github.com/AllenOCTO/enhancer-designer/issues/69)) ([a740985](https://github.com/AllenOCTO/enhancer-designer/commit/a740985333e8ff8611d8b26ea3b746dd68b28e45))
* training single specie model works on toy dataset ([f367410](https://github.com/AllenOCTO/enhancer-designer/commit/f367410c8e45b3bdb633b303bb64c482611ee71c))
* update CI workflow to cache Python environment and generate badges ([f06de08](https://github.com/AllenOCTO/enhancer-designer/commit/f06de0875277158284984577012a43d06e844a0b)), closes [#5](https://github.com/AllenOCTO/enhancer-designer/issues/5)
* Update dataset handling and add synthetic bigWig creation script ([1e9491e](https://github.com/AllenOCTO/enhancer-designer/commit/1e9491e7cfbd5be71a10364fc2aa4d1420ed6988))
* update Dockerfile and dependencies for boto3 and type stubs ([c2df32d](https://github.com/AllenOCTO/enhancer-designer/commit/c2df32d3e4d5bd60d02f2f90081cb0137220bb1d))

### Bug Fixes

* add realtime logging to ledidi sequence generation ([#46](https://github.com/AllenOCTO/enhancer-designer/issues/46)) ([71ae8ed](https://github.com/AllenOCTO/enhancer-designer/commit/71ae8edfb3268a0b77a613e8bf5a9abaed16c0ea))
* add reporting per cell type ([30c038a](https://github.com/AllenOCTO/enhancer-designer/commit/30c038ac3db8d8adc7fa449d3a4ffe7984292bd6))
* add toy dataset ([27cbc0b](https://github.com/AllenOCTO/enhancer-designer/commit/27cbc0b87fd02bfbf53a2bc8eca9f434ac4a4700))
* added cosine & fixed the number of steps ([7a066f4](https://github.com/AllenOCTO/enhancer-designer/commit/7a066f479b5991da9e505177e139e72e6a43be90))
* after all bad bot ([170237d](https://github.com/AllenOCTO/enhancer-designer/commit/170237d7565c607f5efbbb179d5f421bd371f63f))
* better plot for lr finder? ([d6d18b9](https://github.com/AllenOCTO/enhancer-designer/commit/d6d18b9d5ff4db22f9a67b90583dfb6c442e3ad7))
* bug fixes for multi specie training ([27f3b90](https://github.com/AllenOCTO/enhancer-designer/commit/27f3b901b4047b8e907e557c8fbe60458767fdd9))
* bug with dataloader single species ([d141ce4](https://github.com/AllenOCTO/enhancer-designer/commit/d141ce4a43d12dc4db8f5f53c82affd2efb213e6))
* change the name of arg for max epochs ([be0f851](https://github.com/AllenOCTO/enhancer-designer/commit/be0f8519bd220b08a5d387a0d8850f8f022d2a51))
* clarify padding logic in write_species function ([61ce50c](https://github.com/AllenOCTO/enhancer-designer/commit/61ce50cd1c99848c2b6691312477b4ac3cf6d549))
* cleaner solution for grouping logs ([327e254](https://github.com/AllenOCTO/enhancer-designer/commit/327e25405dd269a4bb4cd1f86432884e583e1f43))
* comment out unused abstract methods in Callback class and skip logging for total avg loss ([946f31a](https://github.com/AllenOCTO/enhancer-designer/commit/946f31a117f89e64a48f2f5c0d69f2e013e6bea6))
* correct special padding mapping in seq_to_indices function ([7e9e34c](https://github.com/AllenOCTO/enhancer-designer/commit/7e9e34c6d2b236af61203ec4b84abdd1fba86a08))
* **data:** move from `pyBigWig.stats` to intervals  ([#39](https://github.com/AllenOCTO/enhancer-designer/issues/39)) ([00c242c](https://github.com/AllenOCTO/enhancer-designer/commit/00c242c893460900f8ad5c3f6340f9bb7cd2d1a3))
* exclude badges from pre-commit ([f97e515](https://github.com/AllenOCTO/enhancer-designer/commit/f97e5150de086b9ab5b716324cea1081631727c9))
* fix accessing model with ddp and with single gpu consistently ([aecc3af](https://github.com/AllenOCTO/enhancer-designer/commit/aecc3af6a26dba7bace3922e92fc2566ee267466))
* fix logging the loss ([db418f3](https://github.com/AllenOCTO/enhancer-designer/commit/db418f3ea2cb46c458e2172c1059a0deb4f0bf83))
* fix logging wandb image ([61fca40](https://github.com/AllenOCTO/enhancer-designer/commit/61fca40e7f79fea64808701444c6d1229915bd1a))
* fix mock model in failing tests ([08eb4b6](https://github.com/AllenOCTO/enhancer-designer/commit/08eb4b6cfb6f37c12b4594036a7cc0080912aa74))
* fix overwriting epochs in single specie launched at the same time ([312e4c0](https://github.com/AllenOCTO/enhancer-designer/commit/312e4c024fa4563029517d4b685df83b45038d51))
* fix teh bug in single species target_names ([ac8ae90](https://github.com/AllenOCTO/enhancer-designer/commit/ac8ae9079cfdd941bb5f629474473d2d51a23ff0))
* fix the early stopping ([26cb412](https://github.com/AllenOCTO/enhancer-designer/commit/26cb4127bd331f44a97ac51e29aa4ce62a7f8670))
* fix the early stopping in ddp ([f06358f](https://github.com/AllenOCTO/enhancer-designer/commit/f06358fdae33f280abc8a4a7d7c93a4bdcad4e82))
* fix the training experiments ([5ec6979](https://github.com/AllenOCTO/enhancer-designer/commit/5ec69797311e41a3f9aefa52c0c5d09414a785a2))
* fixed branch with updated scheduler configurations ([5bc8e45](https://github.com/AllenOCTO/enhancer-designer/commit/5bc8e45e7c412f386033a407fd7d93a0fbfae9e0))
* fixed cropping in viz tracks ([b785534](https://github.com/AllenOCTO/enhancer-designer/commit/b7855347b933895a1d5e0b41171beb5815af2c00))
* fixed logging and plotting ([30c955a](https://github.com/AllenOCTO/enhancer-designer/commit/30c955ac90ca7bd019fb1f491809645b5aa625ba))
* fixed mounting typo ([f2d918b](https://github.com/AllenOCTO/enhancer-designer/commit/f2d918b2b9ce2531abed325d1434982bfb7eb3d9))
* fixed multi-species run ([293a520](https://github.com/AllenOCTO/enhancer-designer/commit/293a5201167d652cacc57183c402f0ee88a33994))
* fixed pearson correlation calculation & added reporting per cell type ([dbeab4c](https://github.com/AllenOCTO/enhancer-designer/commit/dbeab4c1751826b091cddce76248d1a86886a249))
* fixed some bugs and set more reasonable defaults ([4c7d6cf](https://github.com/AllenOCTO/enhancer-designer/commit/4c7d6cfa503fe7c7e13d3ea0a7ef67323ccdac6c))
* fixed tests to match redesign ([7065842](https://github.com/AllenOCTO/enhancer-designer/commit/70658421fc4e91f4244b0383907cd5bc8a56c603))
* fixed tests to match the current org of the repo ([5cc436b](https://github.com/AllenOCTO/enhancer-designer/commit/5cc436bbfa041065597f5361d528ca232f6b0f61))
* fixed the best checkpoint saving logic ([ac2e189](https://github.com/AllenOCTO/enhancer-designer/commit/ac2e189c480e03ba7075eb123fc0cba22ceebb63))
* fixed the bug in counting components and udated teh tests ([0196502](https://github.com/AllenOCTO/enhancer-designer/commit/0196502e9fa0e8628c4caa75b7db104d92ac44cc))
* fixed the chromosome mapping ([1971e8a](https://github.com/AllenOCTO/enhancer-designer/commit/1971e8aa25f0fc86ade551e14469d86cd84f5208))
* fixed the mismatch between hal and fasta chromosomes in marmoset ([799bd51](https://github.com/AllenOCTO/enhancer-designer/commit/799bd51d4d645ab552a77e992230594c54a8c8bf))
* fixes [#4](https://github.com/AllenOCTO/enhancer-designer/issues/4) ([8d241b3](https://github.com/AllenOCTO/enhancer-designer/commit/8d241b331f75363a3434ef558fb2d5697f24153d))
* fixes data leakage in splits ([615c4fe](https://github.com/AllenOCTO/enhancer-designer/commit/615c4fe60cf3d0801f11abd9866901f1fdaf17fb))
* Fixes learning rate schedulers and adds init files ([586dc23](https://github.com/AllenOCTO/enhancer-designer/commit/586dc23a855220411e7d7462a92c6df7c0cf2656))
* fixing the bugs in mock models ([fc51449](https://github.com/AllenOCTO/enhancer-designer/commit/fc514493916dece70f7b0720f7e2cc4a8013e0a0))
* handle unknown nucleotides in sequence tensor and update masking logic ([7379acb](https://github.com/AllenOCTO/enhancer-designer/commit/7379acb41d79d8dfa80047b8d8ead81303dab32c))
* handled exceptions better in the zarr_build ([fc96077](https://github.com/AllenOCTO/enhancer-designer/commit/fc960774fc5305fbd7039530e033fc1aef4d5fcb))
* hopefully fix epoch logging ([afec52e](https://github.com/AllenOCTO/enhancer-designer/commit/afec52ee8a8cbf0babe9ae5ebddec98328b8da74))
* hopefully fix zigzaggy epoch plots ([b8d505d](https://github.com/AllenOCTO/enhancer-designer/commit/b8d505d6eeb549e2a1f6f8c371e2161c6ac0e90a))
* improve species string resolver ([f0ba1a4](https://github.com/AllenOCTO/enhancer-designer/commit/f0ba1a481dbf96d08be327d65c73de59166278eb))
* loss here doesn't have to be necessarily positive ([2252cb7](https://github.com/AllenOCTO/enhancer-designer/commit/2252cb77f4ecdb91d656d167692e3e70deed1214))
* loss here doesn't have to be necessarily positive & switch padding form 5 to -1 ([d8d3927](https://github.com/AllenOCTO/enhancer-designer/commit/d8d3927ceabad4798c562b3aaa34e8f2e6cab0f7))
* markdown offenses fixed to work with precommit branch ([52b1f8f](https://github.com/AllenOCTO/enhancer-designer/commit/52b1f8f87f8c85169d44982aa07568e7c42b81ff))
* minor fixes & changes to defaults ([#54](https://github.com/AllenOCTO/enhancer-designer/issues/54)) ([30f7910](https://github.com/AllenOCTO/enhancer-designer/commit/30f79103cfe07376bb3366534c6c4a62e6e195cc))
* move from mean to sum for agg holding, remove outlier ([b79c776](https://github.com/AllenOCTO/enhancer-designer/commit/b79c776f62e73b6608d2713a4e04dc598213daef))
* move to logger and fix the configs ([d135195](https://github.com/AllenOCTO/enhancer-designer/commit/d135195f5b229ed3a93a983f23298ca99c44d93b))
* provide committers apikey ([165011c](https://github.com/AllenOCTO/enhancer-designer/commit/165011c57aea8017d486cb6d654c9455a1a58e5c))
* remove assertion for positive loss ([6a3e0bd](https://github.com/AllenOCTO/enhancer-designer/commit/6a3e0bd99494944ec02f4608c2a182f066570a75))
* remove commented-out epoch logging in log_batch function ([cace409](https://github.com/AllenOCTO/enhancer-designer/commit/cace409e99514e66cbe88e19c8113491167a643c))
* remove debugging and hide docs for now ([c3f734f](https://github.com/AllenOCTO/enhancer-designer/commit/c3f734fa6e57aa951f8eb8517bbb75b88084f6a0))
* remove on_step logging from validation ([8b3daeb](https://github.com/AllenOCTO/enhancer-designer/commit/8b3daeb25c1bcfdde93aeb1b56fa43c1a8e5dc83))
* remove schema from release json ([be7e423](https://github.com/AllenOCTO/enhancer-designer/commit/be7e4231ca3ffa5ea9aa4808ab6535df14a8f764))
* remove species reference from overlap and toy configuration files ([774de2e](https://github.com/AllenOCTO/enhancer-designer/commit/774de2ebd385097c7bea5f5400863834a9dc7a01))
* remove the SMC from marmoset ([608032f](https://github.com/AllenOCTO/enhancer-designer/commit/608032f29bb10dbe30ef03cdef144cecf6f4d6fb))
* remove wandb run type ([cc85513](https://github.com/AllenOCTO/enhancer-designer/commit/cc85513a1ec0a2df2c48e8513ccc56f79aecb8ad))
* removed duplicated save_checkpoints ([ab5dd3f](https://github.com/AllenOCTO/enhancer-designer/commit/ab5dd3f84b269e2438bfcb1c6b4cb105d2cb3aa8))
* renamed the args and set defaults ([20227d2](https://github.com/AllenOCTO/enhancer-designer/commit/20227d285cafc92832b36f8935bf3340e9a73728))
* reorganize flash-attn dependency in pyproject.toml and uv.lock ([34f7589](https://github.com/AllenOCTO/enhancer-designer/commit/34f758957b70b8d2be644dac6951476d5a9e2a92))
* replace 5s with -1 in sequence processing for single and multi-species batches ([9a88167](https://github.com/AllenOCTO/enhancer-designer/commit/9a88167cb5afa55bc39235362c5257bdc56182e0))
* replace general token with PR specific one ([0c56a68](https://github.com/AllenOCTO/enhancer-designer/commit/0c56a68444acadb0fc29e19fbf2fdf82939880d3))
* reverse complement preserves N and padding in index-mode sequences ([#95](https://github.com/AllenOCTO/enhancer-designer/issues/95)) ([92893ca](https://github.com/AllenOCTO/enhancer-designer/commit/92893ca81a78ccd1cfddd115ada242a8cff4a07a))
* reverted back to epoch ([5b24498](https://github.com/AllenOCTO/enhancer-designer/commit/5b24498e9bd556872a684924573ab3fbc3f34f06))
* scheduler ([183cd92](https://github.com/AllenOCTO/enhancer-designer/commit/183cd92e2e33e8c76bb6f230a172fe80248d1bd7))
* sequence dtype & ontology split assignments  ([#33](https://github.com/AllenOCTO/enhancer-designer/issues/33)) ([284b14e](https://github.com/AllenOCTO/enhancer-designer/commit/284b14e58a742cbad8119c130235df08760a9a6c))
* sort per cell type metrics hopefully ([ad63b57](https://github.com/AllenOCTO/enhancer-designer/commit/ad63b5720146262fc3ffc96bec12c6f052caa703))
* species names / filepaths ([c663f65](https://github.com/AllenOCTO/enhancer-designer/commit/c663f6522846be932ca6b2d204554e9536e00156))
* strong feelings about hydra atm ([cc7093e](https://github.com/AllenOCTO/enhancer-designer/commit/cc7093ef9af1499624480cfea406846130ad88e2))
* types for yaml saving ([ad1f4d3](https://github.com/AllenOCTO/enhancer-designer/commit/ad1f4d30b27d8047346d6441fed24121a707670c))
* typo ([20b2ccc](https://github.com/AllenOCTO/enhancer-designer/commit/20b2ccc5c412585baab78f9547bf49dab63ccf2c))
* typo ([ca606cc](https://github.com/AllenOCTO/enhancer-designer/commit/ca606ccb06092a741e561cc2fc802a40a7ca9520))
* typo omega listconfig ([38c5980](https://github.com/AllenOCTO/enhancer-designer/commit/38c5980c39e8f52e5f9bdb254406b9096a9c6f29))
* typo with the specie name ([d90c26a](https://github.com/AllenOCTO/enhancer-designer/commit/d90c26a7aa2f37f15c31a7cc10a27b4f84fc0818))
* typos and bugs in beaker experiments ([24774f8](https://github.com/AllenOCTO/enhancer-designer/commit/24774f86890b60236c567cb18a79d6cf22bfbeaf))
* typos in  broken tests ([b1d089f](https://github.com/AllenOCTO/enhancer-designer/commit/b1d089f910d956f0ef359fe4ab9be8dbd36ae102))
* unify sequence handling ([#105](https://github.com/AllenOCTO/enhancer-designer/issues/105)) ([94a0e66](https://github.com/AllenOCTO/enhancer-designer/commit/94a0e6635bc215515e0d1f7465148ac17160581e))
* update bigwig_bins_strict to handle no signal as valid data ([de4e604](https://github.com/AllenOCTO/enhancer-designer/commit/de4e604337c84f630312db1b588c20bd05f56f8f))
* update checkpoint directory paths in config files ([c602266](https://github.com/AllenOCTO/enhancer-designer/commit/c6022669126506b67dc3e64d19d8921cfb4897a6))
* update checkpoint paths in multi species training configurations ([602bb73](https://github.com/AllenOCTO/enhancer-designer/commit/602bb7341bcd63d711fecde3a31a1bf317ca296d))
* update create_component_splits to use greedy bin-packing for better split ratios ([c38d18f](https://github.com/AllenOCTO/enhancer-designer/commit/c38d18f3b41d450f2c91fee246495037c810f04d))
* update dataset paths in test_gpu_single.yaml ([de3fe63](https://github.com/AllenOCTO/enhancer-designer/commit/de3fe63393f58d270ed44d298472cd6de53ebefc))
* update dir & data vars ([834b19e](https://github.com/AllenOCTO/enhancer-designer/commit/834b19ef6134a00dfc730d46307ef1065a072a47))
* update id format in write_species to use underscores instead of colons ([f931916](https://github.com/AllenOCTO/enhancer-designer/commit/f931916a1e71df912f4c2475094694ed43aa6ab6))
* update logging configuration and clean up DataLoader test script ([c387ef2](https://github.com/AllenOCTO/enhancer-designer/commit/c387ef2a159fbda1c9c53f8a6df922ca7db6f108))
* update output directory paths in config for wandb and training checkpoints ([abbabcf](https://github.com/AllenOCTO/enhancer-designer/commit/abbabcf99a06f1e95f51589e4ce3775d5fddc38c))
* update output directory references in config for wandb and training ([01326e9](https://github.com/AllenOCTO/enhancer-designer/commit/01326e9fbeda57f9d0957deb091334a7c79453b7))
* update setup-uv action to version 7 ([b1e2243](https://github.com/AllenOCTO/enhancer-designer/commit/b1e224314c7cf657962179d7c3cee34b2913283f))
* update species names in generate_zarr_config to use full scientific names ([8a674a0](https://github.com/AllenOCTO/enhancer-designer/commit/8a674a0d776c9cd4c3825ee955a8852aa116b9e1))
* update species string resolver for single and multi-species support ([2bfc4ba](https://github.com/AllenOCTO/enhancer-designer/commit/2bfc4bad929bec396882393de573ef43ff0c83c7))
* update toy.yaml configuration for dataset paths and batch size ([383d048](https://github.com/AllenOCTO/enhancer-designer/commit/383d048858e7f953615d6d0525be3c2958544afc))
* update wandb and checkpoint directory paths in config ([a33c8a1](https://github.com/AllenOCTO/enhancer-designer/commit/a33c8a1d7394952f1cb832c1c5ae002dc2186f55))
* update WandB logging for batch and epoch metrics ([4fb41f0](https://github.com/AllenOCTO/enhancer-designer/commit/4fb41f099838b788c97bfa6ea7ad7c365ba42dbf))
* updated trainer tests ([b27b373](https://github.com/AllenOCTO/enhancer-designer/commit/b27b373eee9b96b9ae57e28ba62423a41c11780d))
* w&b logging & add callbacks ([#9](https://github.com/AllenOCTO/enhancer-designer/issues/9)) ([ee6f876](https://github.com/AllenOCTO/enhancer-designer/commit/ee6f87605253318a9397e08969808ff6dd280c99))

### Documentation

* add docstring for max_grad_norm ([c8b84c3](https://github.com/AllenOCTO/enhancer-designer/commit/c8b84c3c10c6b56502388f4d84132d0a6a0c0c08))
* add documentation ([#47](https://github.com/AllenOCTO/enhancer-designer/issues/47)) ([9d7817c](https://github.com/AllenOCTO/enhancer-designer/commit/9d7817c20337fc2e2b18a62ebe1d5f7160c1ab04))
* add lightning as dep ([ee59cf2](https://github.com/AllenOCTO/enhancer-designer/commit/ee59cf23a35bef966a106a87a159e4ddaf6e7090))
* added docs on resuming from checkpoint ([89882fb](https://github.com/AllenOCTO/enhancer-designer/commit/89882fb2acf4afb3005c1da676a5966edc860a6f))
* fix and sync documentation ([#88](https://github.com/AllenOCTO/enhancer-designer/issues/88)) ([812401b](https://github.com/AllenOCTO/enhancer-designer/commit/812401bed9833a9e9368456e5ad44245a9ad22a6))
* fix typos ([f772360](https://github.com/AllenOCTO/enhancer-designer/commit/f7723602b830391aac6a185e3b9a7385fb97746a))
* improved docs for toy dataset ([d215db3](https://github.com/AllenOCTO/enhancer-designer/commit/d215db331bf119dddf2f9e80eb9d2891f4531a6b))
* update handling of within-species overlaps in orthology index building ([b942e4d](https://github.com/AllenOCTO/enhancer-designer/commit/b942e4d2ee31950f0e84911fca4b8f5472919e1a))
* update README and add data preparation guides for single and multi-species datasets ([17346c4](https://github.com/AllenOCTO/enhancer-designer/commit/17346c4dee88a7a75606c035d9a427c933ef07fd))
* update README for clarity and consistency & update experiments and defaults ([4027318](https://github.com/AllenOCTO/enhancer-designer/commit/40273189a9bac23567696c573d72cd7f04e255d1))
* update README with installation instructions and usage details ([6170781](https://github.com/AllenOCTO/enhancer-designer/commit/617078135dfc8146bc394d54965f588dba71f1d1))
* updated README ([928c42d](https://github.com/AllenOCTO/enhancer-designer/commit/928c42dfe7a51a400dc0a781bcafc6bbb9a67d89))

### Code Refactoring

* add parallel processing to zarr_build and added test to average ([b467576](https://github.com/AllenOCTO/enhancer-designer/commit/b46757688d5dd434aa34f38b09cc6058f188989f))
* change how to handle splits in single and multi species ([591767a](https://github.com/AllenOCTO/enhancer-designer/commit/591767a50e80d8dd47e519d943e6334f0242eb8d))
* clarify approach to training data windows and update section titles ([57ec2a1](https://github.com/AllenOCTO/enhancer-designer/commit/57ec2a1389adf455b832bedd78a1bb4a29024fbc))
* clean up enformer wrapper ([f74df15](https://github.com/AllenOCTO/enhancer-designer/commit/f74df155decc0f3862bb026866e0a23f3109a940))
* clean up the org of the config files ([9d9f0f8](https://github.com/AllenOCTO/enhancer-designer/commit/9d9f0f8963947675c5189230c7ecf6c918925280))
* clean up the org of the files, moved the species to experiment ([93f6e77](https://github.com/AllenOCTO/enhancer-designer/commit/93f6e7734d144908f9a569361c656049c09aebb6))
* cleaned up signal aggregation ([8b94f9e](https://github.com/AllenOCTO/enhancer-designer/commit/8b94f9ede2623eff9fdaaf31dd741b6f2dd9aa7a))
* cut on code duplication in tests ([2d49ed7](https://github.com/AllenOCTO/enhancer-designer/commit/2d49ed7bb3824fbebb987aafb5b243d34313d917))
* fix mypy complaints ([d74331b](https://github.com/AllenOCTO/enhancer-designer/commit/d74331b8f241355ff4d50acef18c0940c0751c44))
* follow improved imports, modify defaults to transformer reasonable choices ([a568619](https://github.com/AllenOCTO/enhancer-designer/commit/a568619f759d2952e893c1af1a0d60e5fcc4c91e))
* llmed the data readme for readability ([aaea3c0](https://github.com/AllenOCTO/enhancer-designer/commit/aaea3c0c40edb5aa32c3182b76fe770e0fadd603))
* move config to hydra ([0fc6651](https://github.com/AllenOCTO/enhancer-designer/commit/0fc66519ffe155acbe3286fcf8be9d4b970f48d7))
* move data processing to enhancer-designer-data repo ([6ca52f6](https://github.com/AllenOCTO/enhancer-designer/commit/6ca52f6a15dd421498defbe739e32eadbfc6f164))
* move notebooks to separate repo ([70c0c3a](https://github.com/AllenOCTO/enhancer-designer/commit/70c0c3ae601f6a07f87ddad15c50c348ab6d9a89))
* move training into lightning, cleaned up metrics ([5dd4d59](https://github.com/AllenOCTO/enhancer-designer/commit/5dd4d595b4498d61358c51621367c62dbcf6317f))
* optimize Pearson correlation calculation and metrics tracking ([a78d9f3](https://github.com/AllenOCTO/enhancer-designer/commit/a78d9f397a71c7604ac74f7719fe42be804943bd))
* organize configs ([9e26cdc](https://github.com/AllenOCTO/enhancer-designer/commit/9e26cdc165307443334d6722912e5cd9c18fdfc5))
* organized configs ([3e1f53d](https://github.com/AllenOCTO/enhancer-designer/commit/3e1f53d97c7e3a6ff2d8cc8646bf7a463ee3a681))
* remove unused return values in validation batch processing ([4257898](https://github.com/AllenOCTO/enhancer-designer/commit/425789827bb98699dce6aed738f0cfb4f68915e6))
* reorganize configs in more natural order ([0bc16d4](https://github.com/AllenOCTO/enhancer-designer/commit/0bc16d434f80d99b1a115b65ce002b154bad9906))
* reorganized the dataset & training in lightning ([a9be87e](https://github.com/AllenOCTO/enhancer-designer/commit/a9be87eac53fddcc5b4962ec38f2a31f608f11b9))
* restructured training with passing (sic!) tests ([c8b92fb](https://github.com/AllenOCTO/enhancer-designer/commit/c8b92fb53645eb49126af275ffb5207d24e26482))
* shut down mypy errors ([95d267f](https://github.com/AllenOCTO/enhancer-designer/commit/95d267fdb68d2da119dc520150f39bbb5c012761))

### Tests

* add passing callback tests ([3339e64](https://github.com/AllenOCTO/enhancer-designer/commit/3339e64a8f5d83e386b64492235aaf29e83d2df6))
* early stopping and checkpoints working; closes [#3](https://github.com/AllenOCTO/enhancer-designer/issues/3) ([0f77413](https://github.com/AllenOCTO/enhancer-designer/commit/0f77413f7a4f73e30ee6fc240d382791d784c5bc))
* sanity check for zarrs ([6df67ed](https://github.com/AllenOCTO/enhancer-designer/commit/6df67ed3c140d7e0257efcfe00594efce95cd62a))
* saved passing exp for testing early stopping ([2cd4de9](https://github.com/AllenOCTO/enhancer-designer/commit/2cd4de9ba97bdbe4073cbefd902c029885bdff58))
* test badges commit ([45119e4](https://github.com/AllenOCTO/enhancer-designer/commit/45119e4af5bac3ef6a80809329260d9f81f6c002))
* test badges generation ([4dd9471](https://github.com/AllenOCTO/enhancer-designer/commit/4dd9471afef98e76d601f10b6f957ada826d4916))
* train model before merging ([70e15a5](https://github.com/AllenOCTO/enhancer-designer/commit/70e15a581f912bb41851686c8efb716e8867990d))

### CI/CD

* added caching to github actions ([741d637](https://github.com/AllenOCTO/enhancer-designer/commit/741d6376d85ce6a9d889773cc0f96cf337a59e40))

### Miscellaneous

* add model parameter counts to wandb config for better tracking ([440f553](https://github.com/AllenOCTO/enhancer-designer/commit/440f553e3250e9a3890b32591899b390c8172167))
* add TODO ([1ad443d](https://github.com/AllenOCTO/enhancer-designer/commit/1ad443d0db5b10175193ac0cf7eb2b6eb3c7bb76))
* added beaker image notes ([80f4318](https://github.com/AllenOCTO/enhancer-designer/commit/80f431849eec279a8c242b9c8aacea35492ba9e5))
* clean up logging messages ([0ec7861](https://github.com/AllenOCTO/enhancer-designer/commit/0ec78617bc7f810b72e378c322f3d8c597ac6a1f))
* cleaned up env deps ([bd516c7](https://github.com/AllenOCTO/enhancer-designer/commit/bd516c708af47025d6870949de740b1ed8090ec4))
* cleanup leftovers ([c164290](https://github.com/AllenOCTO/enhancer-designer/commit/c1642902857ac3ecb7da401847e0b347b1d1a59d))
* minor fixes ([406d229](https://github.com/AllenOCTO/enhancer-designer/commit/406d2295f5bdd7086400f4c99c0ba3376cce4655))
* minor fixes, removed data from gitignore to include code in data module ([e61d290](https://github.com/AllenOCTO/enhancer-designer/commit/e61d2902f7f0818076acf580236e4657119d3fc0))
* remove debugging code and update output directory structure for multi-species data preparation ([a122dee](https://github.com/AllenOCTO/enhancer-designer/commit/a122dee3af2f2de29ce3f2f1ae219e61723b36c0))
* remove obsolete correlation tracking test script ([6655200](https://github.com/AllenOCTO/enhancer-designer/commit/6655200937b2f7383be0b4152ff4327526faccac))
* update GitHub Actions workflow to remove Python version matrix and simplify setup; add badges? ([b96b3ef](https://github.com/AllenOCTO/enhancer-designer/commit/b96b3ef027c902960f6800bedc61fdd7008c6466))
* update TODO ([406d6c4](https://github.com/AllenOCTO/enhancer-designer/commit/406d6c45c37c460cf344a80ac0ddde5145823f03))
* update TODOs ([b43b157](https://github.com/AllenOCTO/enhancer-designer/commit/b43b1570927c73531245268f6ef260542bebeb7b))
* update training configurations and improve AMP usage in trainer ([cdc9d6f](https://github.com/AllenOCTO/enhancer-designer/commit/cdc9d6fb39539f7b57d9231377253b21c173932b))
