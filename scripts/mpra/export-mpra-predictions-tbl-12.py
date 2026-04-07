"""Export MPRA predictions for all sequences in MOESM4 TSV.

Runs both borzoi and enformer models in batches, then writes a single
wide-format parquet: sequence, borzoi_K562, borzoi_HepG2, borzoi_SKNSH,
enformer_K562, enformer_HepG2, enformer_SKNSH.
"""

import sys
from pathlib import Path

import polars as pl
import torch
from tqdm import tqdm

# allow importing from scripts/eval.py
sys.path.insert(0, str(Path(__file__).parent))

from eval import INPUT_LENGTH, NUM_OUTPUTS, TARGET_NAMES  # noqa: E402

from enhancerdesigner.mpra.feature_extractors import get_feature_extractor
from enhancerdesigner.mpra.mpra_model import MPRABaseModel
from enhancerdesigner.utils.sequence_encoding import PADDING_INDEX, seq_to_indices

DATA_FILE = Path(__file__).parent / "41586_2024_8070_MOESM14_ESM.txt"
OUTPUT_FILE = Path(__file__).parent / "mpra_predictions.parquet"

MODEL_CHECKPOINTS = {
    "borzoi": "hydraruns/mpra/2026-03-27/06-35-29/checkpoints/last.ckpt",
    "enformer": "hydraruns/mpra/2026-03-27/04-53-38/checkpoints/last.ckpt",
}

BATCH_SIZE = 512
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_model(model_name: str, checkpoint: str) -> MPRABaseModel:
    feature_extractor = get_feature_extractor(model_name)
    mpra_model = MPRABaseModel(
        feature_extractor=feature_extractor,
        num_outputs=NUM_OUTPUTS,
        target_names=TARGET_NAMES,
        input_length=INPUT_LENGTH,
    )
    ckpt = torch.load(checkpoint, weights_only=False, map_location=DEVICE)
    state_dict = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    mpra_model.load_state_dict(state_dict)
    mpra_model.eval()
    mpra_model.to(DEVICE)
    return mpra_model


def predict_batched(model: MPRABaseModel, seqs: list[str]) -> list[list[float]]:
    all_preds: list[list[float]] = []
    for start in tqdm(range(0, len(seqs), BATCH_SIZE), desc="  batches", leave=False):
        batch = seqs[start : start + BATCH_SIZE]
        encoded = torch.stack(
            [
                torch.tensor(
                    seq_to_indices(s).tolist() + [PADDING_INDEX] * max(0, INPUT_LENGTH - len(s)),
                    dtype=torch.long,
                )[:INPUT_LENGTH]
                for s in batch
            ]
        ).to(DEVICE)
        with torch.no_grad():
            preds = model(encoded).squeeze(1).tolist()
        all_preds.extend(preds)
    return all_preds


def main() -> None:
    print(f"Reading sequences from {DATA_FILE}")
    seqs = pl.read_csv(DATA_FILE, separator="\t", columns=["sequence"])["sequence"].to_list()
    print(f"  {len(seqs):,} sequences loaded")

    result = pl.DataFrame({"sequence": seqs})

    for model_name, checkpoint in MODEL_CHECKPOINTS.items():
        print(f"Running {model_name} on {DEVICE}...")
        model = load_model(model_name, checkpoint)
        predictions = predict_batched(model, seqs)

        pred_df = pl.DataFrame(
            predictions,
            schema={f"{model_name}_{t}": pl.Float32 for t in TARGET_NAMES},
            orient="row",
        )
        result = pl.concat([result, pred_df], how="horizontal")
        del model  # free memory before loading next model

    print(f"Writing output to {OUTPUT_FILE}")
    result.write_parquet(OUTPUT_FILE)
    print(f"Done. Shape: {result.shape}")


if __name__ == "__main__":
    main()
