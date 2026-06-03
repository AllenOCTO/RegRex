"""Minimal end-to-end: convert the CRESTED DeepPBMC model and load it in Enhancer Designer.

Requires the optional 'crested' dependency group (TensorFlow):
    uv sync --group crested

Run:
    uv run python scripts/port_and_load_deeppbmc.py
"""

import sys
from pathlib import Path

import crested
import torch

# Reuse the porting helpers from the sibling script.
sys.path.insert(0, str(Path(__file__).parent))
import model_porting_crested_keras_to_ed_pytorch as porting  # noqa: E402

from enhancerdesigner.models.checkpoint_utils import load_model_from_lightning_checkpoint  # noqa: E402
from enhancerdesigner.utils.logger import setup_logger  # noqa: E402
from enhancerdesigner.utils.sequence_encoding import NUM_BASES  # noqa: E402

logger = setup_logger(__name__)


def main() -> None:
    # 1. Download the CRESTED model (returns the .keras path + output class names).
    model_path, output_names = crested.get_model("DeepPBMC")
    target_names = list(output_names)

    # 2. Port: infer the architecture from the weights, build the ED model, transfer weights.
    keras_model = porting.load_keras_model(Path(model_path))
    architecture = porting.infer_architecture(keras_model)
    ported = porting.get_porter(architecture)(keras_model, target_names)
    porting.validate(keras_model, ported, rel_tol=1e-2)

    # 3. Save a Lightning checkpoint.
    ckpt_path = Path("deeppbmc_pytorch.ckpt")
    torch.save(porting.build_lightning_checkpoint(ported, target_names), str(ckpt_path))
    logger.info(f"Saved checkpoint to {ckpt_path}")

    # 4. Load it back with Enhancer Designer and run a forward pass.
    model = load_model_from_lightning_checkpoint(ckpt_path, map_location="cpu").eval()
    seq = torch.randint(0, NUM_BASES, (1, model.input_length))  # integer-encoded DNA (B, L)
    with torch.no_grad():
        out = model(seq)
    logger.info(
        f"Loaded {type(model).__name__}: {len(model.target_names)} targets, "
        f"input_length={model.input_length}, output shape={tuple(out.shape)}"
    )


if __name__ == "__main__":
    main()
