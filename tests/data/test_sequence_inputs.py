"""Data inputs and training loading share annotation-owned content geometry."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
import zarr

from regrex import Data
from regrex.data.loading.zarr_dataset import SingleSpecieDataset
from regrex.data.storage.annotations import InvalidAnnotationError
from regrex.utils.sequence_encoding import N_INDEX, NUM_BASES, PADDING_INDEX, indices_to_onehot
from tests.data.store_helpers import make_store, publish_annotations

INPUT_LENGTH = 8
IDS = ("row_c", "row_a", "row_b")


def _store(tmp_path: Path, *, shift_pad: int = 0, padding: bool = True, onehot: bool = False) -> tuple[str, np.ndarray]:
    width = INPUT_LENGTH + 2 * shift_pad
    sequences = pd.DataFrame(
        {
            "id": IDS,
            "chromosome": ["chr1"] * len(IDS),
            "start": np.arange(len(IDS)) * 100,
            "end": np.arange(len(IDS)) * 100 + INPUT_LENGTH,
        }
    )
    if padding:
        sequences["left_pad"] = [2, 0, 1]
        sequences["right_pad"] = [0, 3, 1]
        if shift_pad:
            # Row 0's right stored flank contains fill invisible to the central crop.
            sequences["wide_left_pad"] = [2 + shift_pad, 0, 1 + shift_pad]
            sequences["wide_right_pad"] = [1, 3 + shift_pad, 1 + shift_pad]
    store = make_store(tmp_path / "inputs.zarr", input_length=width, sequences=sequences, annotations=False)
    values = (np.arange(len(IDS) * width).reshape(len(IDS), width) % NUM_BASES).astype(np.int8)
    # N and the padding code are deliberately inside biological content. Neither
    # their presence nor the concrete A/C/G/T edge fill defines the content mask.
    values[:, shift_pad + 3] = N_INDEX
    values[:, shift_pad + 4] = PADDING_INDEX
    group = zarr.open_group(store, mode="a")["human"]
    encoded = indices_to_onehot(torch.from_numpy(values)).numpy() if onehot else values
    group.create_array("seq", data=encoded, overwrite=True)
    group["seq"].attrs["shift_pad"] = shift_pad
    publish_annotations(store, "human", sequences, ("t0", "t1"))
    return store, values[:, shift_pad : shift_pad + INPUT_LENGTH].astype(np.int64)


def _training(store: str) -> SingleSpecieDataset:
    return SingleSpecieDataset(store, "train", "human", {"method": "chromosome", "train_chroms": ["chr1"]})


@pytest.mark.parametrize("shift_pad", [0, 2])
@pytest.mark.parametrize("onehot", [False, True])
def test_selected_inputs_keep_values_masks_and_ids_aligned(tmp_path: Path, shift_pad: int, onehot: bool) -> None:
    store, expected_values = _store(tmp_path, shift_pad=shift_pad, onehot=onehot)
    data = Data(store)
    view = data.isel(sequences=[1, 2, 0]).select(sequences=["row_b", "row_c"])

    values, content_mask, ids = view.sequence_inputs()

    assert ids == ("row_b", "row_c")
    assert values.dtype == np.int64
    assert content_mask.dtype == np.bool_
    assert values.shape == content_mask.shape == (2, INPUT_LENGTH)
    np.testing.assert_array_equal(values, expected_values[[2, 0]])
    np.testing.assert_array_equal(values, view.seq())
    np.testing.assert_array_equal(
        content_mask,
        [[False, True, True, True, True, True, True, False], [False, False, True, True, True, True, True, True]],
    )
    assert tuple(data.sequences["id"]) == IDS
    # No target values or output-track choice is needed to read sequence inputs.
    assert view.select(tracks=["t1"]).sequence_inputs()[2] == ids


@pytest.mark.parametrize("shift_pad", [0, 2])
def test_training_center_crop_matches_data_for_concrete_base_fill(tmp_path: Path, shift_pad: int) -> None:
    store, _ = _store(tmp_path, shift_pad=shift_pad)
    values, content_mask, ids = Data(store).sequence_inputs()
    dataset = _training(store)

    assert ids == IDS
    for row in range(len(ids)):
        sample = dataset[row]
        torch.testing.assert_close(sample["seq"], torch.from_numpy(values[row]))
        torch.testing.assert_close(sample["content_mask"], torch.from_numpy(content_mask[row]))
        assert content_mask[row, 3:5].all()  # N and padding-coded biological positions
        assert np.all(values[row, ~content_mask[row]] >= 0)  # concrete-base fill


def test_missing_padding_metadata_is_all_content_in_data_and_training(tmp_path: Path) -> None:
    store, expected = _store(tmp_path, padding=False)
    values, content_mask, ids = Data(store).isel(sequences=[2, 0]).sequence_inputs()

    np.testing.assert_array_equal(values, expected[[2, 0]])
    assert ids == ("row_b", "row_c")
    assert content_mask.all()
    assert _training(store)[0]["content_mask"].all()


def test_sequence_input_arrays_are_caller_owned(tmp_path: Path) -> None:
    store, expected = _store(tmp_path)
    data = Data(store)
    values, content_mask, _ = data.sequence_inputs()
    values[:] = N_INDEX
    content_mask[:] = False

    reread_values, reread_mask, _ = data.sequence_inputs()
    np.testing.assert_array_equal(reread_values, expected)
    assert reread_mask[:, 3:5].all()


def test_empty_selected_inputs_preserve_shape(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    values, content_mask, ids = Data(store).isel(sequences=[]).sequence_inputs()

    assert values.shape == content_mask.shape == (0, INPUT_LENGTH)
    assert ids == ()


def test_sequence_inputs_require_one_species(tmp_path: Path) -> None:
    store, _ = _store(tmp_path)
    make_store(store, species="mouse")
    with pytest.raises(ValueError, match=r"Data.sequence_inputs is per-species.*select\(species="):
        Data(store).sequence_inputs()


def test_flanked_store_without_padding_metadata_fails_in_data_and_training(tmp_path: Path) -> None:
    store, _ = _store(tmp_path, shift_pad=2, padding=False)
    with pytest.raises(InvalidAnnotationError, match="has no padding metadata"):
        Data(store).sequence_inputs()
    with pytest.raises(InvalidAnnotationError, match="has no padding metadata"):
        _training(store)
