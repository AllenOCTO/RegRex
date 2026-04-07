import torch

from enhancerdesigner.mpra.feature_extractors import get_feature_extractor
from enhancerdesigner.mpra.mpra_model import MPRABaseModel
from enhancerdesigner.utils.sequence_encoding import PADDING_INDEX, seq_to_indices

TARGET_NAMES = ["K562", "HepG2", "SKNSH"]
NUM_OUTPUTS = len(TARGET_NAMES)  # number of cell lines
INPUT_LENGTH = 200


def evaluate_model(model: str, checkpoint: str, seqs: str | list[str]):
    # initiate base model with custom params
    feature_extractor = get_feature_extractor(model)

    mpra_model = MPRABaseModel(
        feature_extractor=feature_extractor,
        num_outputs=NUM_OUTPUTS,
        target_names=TARGET_NAMES,
        input_length=INPUT_LENGTH,
    )

    ckpt = torch.load(checkpoint, weights_only=False)
    state_dict = {k.removeprefix("model."): v for k, v in ckpt["state_dict"].items()}
    mpra_model.load_state_dict(state_dict)
    mpra_model.eval()

    if isinstance(seqs, str):
        seqs = [seqs]

    encoded = torch.stack(
        [
            torch.tensor(
                seq_to_indices(s).tolist() + [PADDING_INDEX] * max(0, INPUT_LENGTH - len(s)),
                dtype=torch.long,
            )[:INPUT_LENGTH]
            for s in seqs
        ]
    )  # shape: (N, seq_len)

    with torch.no_grad():
        predictions = mpra_model(encoded).squeeze(1).tolist()  # list of lists: [[k562, hep, sknsh], ...]

    return predictions
