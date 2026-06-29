# Models API

## Base interface

All models implement `BaseModel`. See [Contributing > Adding a new model](../contributing/development.md#adding-a-new-model) for how to implement it.

::: regrex.models.base.BaseModel
    options:
      show_source: true
      members_order: source

## Enformer

::: regrex.models.enformer.EnformerWrapper
    options:
      show_source: true
      members_order: source

::: regrex.models.enformer.create_enformer
    options:
      show_source: false

::: regrex.models.enformer.load_pretrained_target_names
    options:
      show_source: false

## DilatedCNN

::: regrex.models.dilated_cnn.DilatedCNN
    options:
      show_source: true
      members_order: source

::: regrex.models.dilated_cnn.create_dilated_cnn
    options:
      show_source: false

::: regrex.models.dilated_cnn.load_dilated_cnn_from_lightning_checkpoint
    options:
      show_source: false

## Lightning modules

### Training

::: regrex.models.lightning_module.BaseLightningModule
    options:
      show_source: true
      members_order: source

### Finetuning

::: regrex.models.lightning_enformer_finetune.EnformerFinetuningModule
    options:
      show_source: true
      members_order: source
