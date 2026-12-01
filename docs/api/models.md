# Models API

## Discover and load pretrained models

Start with the [Python quick start](../getting-started/quick-start.md#python-api-from-dna-to-a-plot)
for an end-to-end prediction plot. `regrex.list_models()` exposes the same registry
as `regrex.models.list_models()`; `load_model()` returns the underlying PyTorch model.
`regrex.Model.from_checkpoint()` wraps a loaded checkpoint for notebook workflows
such as training, interpretation, and design.

<!-- autosummary:
regrex.models.model_zoo.list_models
regrex.models.model_zoo.load_model
-->

## Base interface

All models implement `BaseModel`. See [Contributing > Adding a new model](../contributing/development.md#adding-a-new-model) for how to implement it.

<!-- autosummary:
regrex.models.base.BaseModel
-->

## Enformer

<!-- autosummary:
regrex.models.enformer.EnformerWrapper
regrex.models.enformer.create_enformer
regrex.models.enformer.load_pretrained_target_names
-->

## DilatedCNN

<!-- autosummary:
regrex.models.dilated_cnn.DilatedCNN
regrex.models.dilated_cnn.create_dilated_cnn
regrex.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint
-->

## Lightning modules

### Training

<!-- autosummary:
regrex.models.lightning_module.BaseLightningModule
-->
