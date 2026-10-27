# HuggingFace Hub

Load private models and push trained checkpoints to [HuggingFace Hub](https://huggingface.co/).

## Authentication

Set your token in the `.env` file (copied from the `dotenv` template):

```bash
HF_TOKEN=hf_your_token_here
```

Token resolution order: explicit argument → `HF_TOKEN` env var → `.env` file → anonymous.

!!! warning
    Never commit tokens to version control. The `.env` file is gitignored.

## Loading models

### From the registry

```python
from regrex.models import load_model

# Public model (no token needed)
model = load_model("enformer-pretrained")

# Private model in registry (token resolved automatically)
model = load_model("BG-human-enformer", hf_token="hf_...")
```

`regrex.list_models()` lists the registered names with a description, and
`regrex.Model.from_checkpoint(name)` loads one as a public-API `Model`
([Pretrained models](../api/python-contracts.md#model-declarations)). A name is the
only way to load third-party weights such as Enformer's: a bare repo ID loads a
Lightning `.ckpt` only.

### Directly from a HuggingFace repo

Models not in the registry can be loaded by passing the full repo ID:

```python
model = load_model("AllenInstitute/BG-human")
```

This will:

1. Download the `.ckpt` file from the repo
2. Auto-detect the architecture from checkpoint metadata
3. Load the model in eval mode

For private repos, ensure `HF_TOKEN` is set or pass `hf_token=` explicitly.

### From a local checkpoint or S3

`load_model` also accepts a local `.ckpt` path or an `s3://` uri:

```python
model = load_model("/data/zoo/V1_human_DCNN_2048.ckpt")
model = load_model("./checkpoints/best.ckpt")
model = load_model("s3://my-bucket/checkpoints/best.ckpt")
```

Names are resolved in one order: registered name, `conf/checkpoint/` config,
`s3://` URI, Hugging Face repo ID, then local file. A relative spelling such as
`best.ckpt` or `checkpoints/best.ckpt` is also a valid repo ID, so it is looked up
on the Hub first. A Hub error (missing, gated or private repo, no network) is
raised unchanged and never falls back to a local file. Write local files as
`./best.ckpt` or an absolute path to skip the Hub. Evaluation manifests and the
`alphagenome_from_checkpoint`/`borzoi_from_checkpoint` model configs resolve their
checkpoint strings the same way; `enformer_from_checkpoint` takes a local path only.

This order is `checkpoint_source="auto"`, the default. To name the source
yourself, pass one of `"zoo"`, `"config"`, `"s3"`, `"huggingface"` or `"local"`:
the name is read as that source only, and a mismatch is an error rather than a
fallback. `"local"` never contacts the Hub:

```python
model = load_model("best.ckpt", checkpoint_source="local")
model = load_model("AllenInstitute/BG-human-dilatedCNN", checkpoint_source="huggingface")
```

!!! note "DilatedCNN zoo checkpoints"
    The DilatedCNN zoo repositories (`AllenInstitute/BG-human-dilatedCNN`,
    `BG-macaque-dilatedCNN`, `DeepBICCN`, `DeepBICCN2`) hold checkpoints whose geometry
    is named `input_length` and `output_bins`. RegRex releases from before that rename
    cannot load them; the earlier `seq_len`/`output_length` checkpoint is kept at the
    repository tag `pre-input-length-rename`.

The two model configs expose the same option, for example
`model=borzoi_from_checkpoint model.name=best.ckpt model.checkpoint_source=local`.

!!! note "S3 needs the `s3` group"
    Loading from `s3://` requires the optional `s3` dependency group
    (`uv sync --group s3`); otherwise `load_model` raises a clear error.
    Credentials use the standard AWS chain (env vars, `~/.aws/credentials`,
    `AWS_PROFILE`, or an IAM role).

By default the model is returned in eval mode. Pass `mode="train"` to continue
training, and `device=` to place it (e.g. `load_model(name, device="cuda:0")`):

```python
model = load_model("BG-human-enformer", mode="train", device="cuda:0")
```

## Pushing models

### Python API

```python
from regrex.hub import push_to_hub

url = push_to_hub(
    "outputs/checkpoints/best.ckpt",
    repo_id="AllenInstitute/my-new-model",
    private=True,
    description="Dilated CNN trained on human brain enhancers",
    tags=["brain", "enhancer"],  # use alphanumeric strings; avoid [, {, &, *, !, leading #
)
```

### CLI

```bash
python scripts/push_model_to_hub.py path/to/checkpoint.ckpt \
    --repo AllenInstitute/my-model \
    --private \
    --description "Model description"
```

### Auto-push callback

Add the HuggingFace callback to your training config to automatically push the
best checkpoint at the end of training:

```yaml
# In your training config or via Hydra override
callbacks:
  huggingface:
    _target_: regrex.training.callbacks.HuggingFaceHubCallback
    repo_id: "AllenInstitute/my-model"
    private: true
```

Or via command line:

```bash
uv run python regrex/train.py \
    +callbacks=huggingface \
    callbacks.huggingface.repo_id="AllenInstitute/my-model"
```

## Model cards

When pushing, a model card (`README.md`) is auto-generated from checkpoint
metadata including:

- Architecture (auto-detected from `model_config._target_`)
- Species
- Number and names of target tracks
- Usage example

The card is rendered from the Jinja2 template at
`regrex/hub/templates/model_card.md.j2`. To customise the format,
edit that template directly.
