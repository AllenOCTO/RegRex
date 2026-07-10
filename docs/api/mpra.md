# MPRA API

## Dataset

::: regrex.mpra.mpra_dataset.MPRADataset
    options:
      show_source: false
      members_order: source

## DataModule

::: regrex.mpra.lightning_datamodule.collate_mpra
    options:
      show_source: false

::: regrex.mpra.lightning_datamodule.MPRADataModule
    options:
      show_source: false
      members_order: source

## Model

::: regrex.mpra.mpra_model.MPRABaseModel
    options:
      show_source: false
      members_order: source

::: regrex.mpra.mpra_model.create_mpra_model
    options:
      show_source: false

::: regrex.mpra.feature_extractors.get_feature_extractor
    options:
      show_source: false

## Lightning module

::: regrex.mpra.lightning_mpra.MPRALightningModule
    options:
      show_source: false
      members_order: source
