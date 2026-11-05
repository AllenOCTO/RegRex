"""Synthetic target geometry, provenance and scalar training regressions."""

from pathlib import Path

import numpy as np
import pyBigWig
import pytest
import torch
import zarr
from torch.utils.data import DataLoader

from regrex.data.loading.augmentations import ReverseComplement, StochasticShift
from regrex.data.loading.zarr_dataset import MultiSpecieRandomDataset, SingleSpecieDataset
from regrex.data.preparation.zarr_build import build_from_cfg
from regrex.data.storage.annotation_storage import resolve
from regrex.data.storage.annotations import PROVENANCE_ATTR
from regrex.data.targets.target_geometry import target_bounds
from regrex.models.base import ModelConstraints
from regrex.models.dilated_cnn import DilatedCNN
from regrex.training.batch_utils import process_finetune_batch, process_multi_batch, process_single_batch
from regrex.training.execution import _effective_targets
from regrex.utils.crop_geometry import center_crop_bins_to_bp, center_crop_bounds
from regrex.utils.sequence_encoding import N_INDEX, PADDING_INDEX, reverse_complement


@pytest.fixture
def signal_config(tmp_path):
    """Two tiny chromosomes with bp-varying signals and interior/edge BED windows."""
    fasta = tmp_path / "genome.fa"
    fasta.write_text(">chr1\n" + "ACGT" * 1250 + "\n>short\n" + "ACGT" * 50 + "\n")
    bed = tmp_path / "regions.bed"
    bed.write_text(
        "chr1\t1000\t3114\n"  # nominal input starts at 1000
        "chr1\t0\t200\n"  # target crosses left boundary
        "chr1\t4800\t5000\n"  # target crosses right boundary
        "chr1\t0\t1000\n"  # padded input, but fully valid target
        "chr1\t4000\t5000\n"  # same at right boundary
        "short\t0\t200\n"  # both target edges padded
    )
    bigwigs = {}
    for channel in range(2):
        path = tmp_path / f"signal_{channel}.bw"
        with pyBigWig.open(str(path), "w") as bw:
            bw.addHeader([("chr1", 5000), ("short", 200)])
            for chrom, length in [("chr1", 5000), ("short", 200)]:
                positions = np.arange(length)
                bw.addEntries(
                    [chrom] * length,
                    positions.tolist(),
                    ends=(positions + 1).tolist(),
                    values=((channel + 1) * positions + 7 * channel).astype(float).tolist(),
                )
        bigwigs[f"track_{channel}"] = str(path)
    return {
        "out_zarr": str(tmp_path / "dataset.zarr"),
        "sequence_length": 2114,
        "target_length": 500,
        "bin_size": 500,
        "target_alignment": "bp_centered",
        "aggregation_method": "mean",
        "n_workers": 1,
        "species": {"human": {"fasta": str(fasta), "bed": str(bed), "bigwigs": bigwigs}},
    }


def test_exact_target_bounds():
    assert center_crop_bounds(2114, 500) == (807, 1307)
    assert target_bounds(2114, 500, 500, "bp_centered") == (807, 1307)
    assert center_crop_bins_to_bp(2048, 128, 7) == (512, 1408)
    assert target_bounds(2048, 896, 128, "bin_grid") == (512, 1408)
    assert target_bounds(2048, 896, 128, "bp_centered") == (576, 1472)
    # Odd differences use the shared helper's end-side tie break.
    assert target_bounds(10, 3, 1, "bp_centered") == (3, 6)


@pytest.mark.parametrize("alignment", ["bp_centered", "bin_grid"])
@pytest.mark.parametrize("target_length,bin_size", [(0, 1), (-1, 1), (2115, 1), (501, 500), (500, 0), (500, -1)])
def test_invalid_geometry_rejected(alignment, target_length, bin_size):
    with pytest.raises(ValueError):
        target_bounds(2114, target_length, bin_size, alignment)


@pytest.mark.parametrize("alignment", [None, "bin_grid", "typo"])
def test_builder_never_falls_back_to_bp_centering(signal_config, alignment):
    if alignment is None:
        signal_config.pop("target_alignment")
    else:
        signal_config["target_alignment"] = alignment
    message = "target_alignment" if alignment == "typo" else "not a multiple of bin_size"
    with pytest.raises(ValueError, match=message):
        build_from_cfg(signal_config)


def test_bin_grid_helper_remains_strict():
    with pytest.raises(ValueError, match="not a multiple of bin_size"):
        center_crop_bins_to_bp(2114, 500, 1)


@pytest.mark.parametrize("shift_pad", [0, 3])
def test_m1_values_coordinates_padding_and_provenance(signal_config, shift_pad):
    signal_config["shift_pad"] = shift_pad
    build_from_cfg(signal_config)
    group = zarr.open_group(signal_config["out_zarr"], mode="r")["human"]
    assert group["seq"].shape == (6, 2114 + 2 * shift_pad)
    assert group["target"].shape == (6, 1, 2)
    expected = np.zeros((6, 1, 2), dtype=np.float32)
    for row, start, end in [(0, 1807, 2307), (3, 250, 750), (4, 4250, 4750)]:
        mean = np.arange(start, end).mean()
        expected[row, 0] = [mean, 2 * mean + 7]
    np.testing.assert_allclose(group["target"][:], expected)

    attrs = group["target"].attrs
    assert attrs["target_alignment"] == "bp_centered"
    assert attrs["sequence_length"] == 2114
    assert attrs["target_length"] == attrs["bin_size"] == 500
    annotation = resolve(signal_config["out_zarr"], "human", "sequences")
    coords = annotation.read()
    provenance = annotation.dataset().attrs[PROVENANCE_ATTR]
    assert provenance["target_alignment"] == "bp_centered"
    assert provenance["shift_pad"] == shift_pad
    # Nominal target coordinates, including overhangs, are independent of storage flanks.
    starts = coords["start"] - coords["left_pad"] + 807
    np.testing.assert_array_equal(starts, [1807, -150, 4650, 250, 4250, -150])
    np.testing.assert_array_equal(coords["left_pad"], [0, 957, 0, 557, 0, 957])
    np.testing.assert_array_equal(coords["right_pad"], [0, 0, 957, 0, 557, 957])
    np.testing.assert_array_equal(coords["wide_left_pad"], [0, 957 + shift_pad, 0, 557 + shift_pad, 0, 957 + shift_pad])
    np.testing.assert_array_equal(
        coords["wide_right_pad"], [0, 0, 957 + shift_pad, 0, 557 + shift_pad, 957 + shift_pad]
    )
    invalid = coords["tgt_n_left_invalid"] + coords["tgt_n_right_invalid"]
    np.testing.assert_array_equal(invalid, [0, 1, 1, 0, 0, 1])
    assert (group["seq"][1, : 957 + shift_pad] == PADDING_INDEX).all()
    assert (group["seq"][2, -(957 + shift_pad) :] == PADDING_INDEX).all()
    assert (group["seq"][5, : 957 + shift_pad] == N_INDEX).all()


@pytest.mark.parametrize("shift", [-3, 0, 3])
@pytest.mark.parametrize("onehot", [False, True])
@pytest.mark.parametrize("rc", [False, True])
def test_shifted_boundary_content_masks(signal_config, monkeypatch, shift, onehot, rc):
    """Crop and RC must preserve geometric fill masks, including flank-only padding and real N."""
    Path(signal_config["species"]["human"]["fasta"]).write_text(
        ">chr1\n" + "N" * 5000 + "\n>short\n" + "N" * 200 + "\n"
    )
    bed = Path(signal_config["species"]["human"]["bed"])
    bed.write_text(bed.read_text() + "chr1\t0\t2114\nchr1\t2886\t5000\n")
    signal_config.update(shift_pad=3, store_seq_onehot=onehot)
    build_from_cfg(signal_config)
    cropper = StochasticShift(max_shift=3)
    monkeypatch.setattr(cropper, "_sample_shift", lambda: shift)
    dataset = SingleSpecieDataset(
        zarr_root=signal_config["out_zarr"],
        species="human",
        split="train",
        split_config={"method": "chromosome", "train_chroms": ["chr1", "short"]},
        augmentations=[cropper, ReverseComplement(p=float(rc))],
    )
    coords = resolve(signal_config["out_zarr"], "human", "sequences").read()
    np.testing.assert_array_equal(coords["wide_left_pad"].iloc[-2:], [3, 0])
    np.testing.assert_array_equal(coords["wide_right_pad"].iloc[-2:], [0, 3])
    for i, row in coords.iterrows():
        sample = dataset[i]
        torch.testing.assert_close(sample["target_coordinates"], torch.tensor([2114, 807, 1307, 500]))
        positions = torch.arange(2114) + int(row["start"] - row["left_pad"]) + shift
        expected_mask = (positions >= 0) & (positions < (200 if row["chromosome"] == "short" else 5000))
        stored = torch.as_tensor(dataset.sequences[i])
        expected_seq = stored[3 + shift : 3 + shift + 2114]
        if rc:
            expected_mask = expected_mask.flip(0)
            expected_seq = reverse_complement(expected_seq)
        torch.testing.assert_close(sample["content_mask"], expected_mask)
        torch.testing.assert_close(sample["seq"], expected_seq.to(sample["seq"].dtype))
        assert sample["shift"] == shift
        invalid = bool(row["tgt_n_left_invalid"] + row["tgt_n_right_invalid"])
        torch.testing.assert_close(sample["target_mask"], torch.tensor([not invalid]))


@pytest.mark.parametrize(("target_length", "accepted"), [(500, True), (501, False)])
def test_reverse_complement_checks_bp_centred_symmetry(signal_config, target_length, accepted):
    """RC needs equal bp margins: 500 of 2114 leaves 807/807, 501 leaves 806/807."""
    signal_config.update(target_length=target_length, bin_size=target_length)
    build_from_cfg(signal_config)

    def open_dataset():
        return SingleSpecieDataset(
            zarr_root=signal_config["out_zarr"],
            species="human",
            split="train",
            split_config={"method": "chromosome", "train_chroms": ["chr1", "short"]},
            augmentations=[ReverseComplement(p=1.0)],
        )

    if accepted:
        open_dataset()
    else:
        with pytest.raises(ValueError, match="asymmetric central target span"):
            open_dataset()


def test_shift_pad_does_not_move_targets(signal_config, tmp_path):
    stores = []
    for pad in [0, 3]:
        cfg = {**signal_config, "shift_pad": pad, "out_zarr": str(tmp_path / f"pad_{pad}.zarr")}
        build_from_cfg(cfg)
        stores.append(zarr.open_group(cfg["out_zarr"], mode="r")["human"])
    np.testing.assert_array_equal(stores[0]["target"][:], stores[1]["target"][:])
    np.testing.assert_array_equal(stores[0]["seq"][:], stores[1]["seq"][:, 3:-3])


@pytest.mark.parametrize("alignment,offset", [("bin_grid", 512), ("bp_centered", 576)])
def test_profile_signal_uses_selected_grid(signal_config, alignment, offset):
    signal_config.update(sequence_length=2048, target_length=896, bin_size=128, target_alignment=alignment)
    build_from_cfg(signal_config)
    group = zarr.open_group(signal_config["out_zarr"], mode="r")["human"]
    # Original BED midpoint is 2057; nominal 2048-bp window starts at 1033.
    means = 1033 + offset + np.arange(7) * 128 + 63.5
    np.testing.assert_allclose(group["target"][0], np.stack([means, 2 * means + 7], axis=-1))
    assert group["target"].attrs["target_alignment"] == alignment


def test_scalar_store_trains_with_model_bin_size_one(signal_config):
    signal_config["shift_pad"] = 3
    build_from_cfg(signal_config)
    dataset = SingleSpecieDataset(
        zarr_root=signal_config["out_zarr"],
        species="human",
        split="train",
        split_config={"method": "chromosome", "train_chroms": ["chr1", "short"], "val_chroms": [], "test_chroms": []},
    )
    batch = next(iter(DataLoader(dataset, batch_size=6)))
    assert batch["seq"].shape == (6, 2114)
    torch.testing.assert_close(batch["target_coordinates"], torch.tensor([[2114, 807, 1307, 500]]).expand(6, -1))
    model = DilatedCNN(
        input_length=2114,
        num_classes=2,
        target_names=["track_0", "track_1"],
        output_bins=1,
        first_conv_filters=2,
        first_conv_filter_size=3,
        first_conv_pool=None,
        first_conv_activation=None,
        first_conv_normalization=None,
        first_conv_dropout=None,
        n_dil_layers=1,
        num_filters=2,
        filter_size=3,
        activation=None,
        normalization=None,
        dropout=None,
        output_activation=None,
        dense_bias=True,
    )
    assert model.bin_size == 1  # not the stored experimental aggregation width (500)
    loss, output, target, mask = process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    assert output.shape == target.shape == mask.shape == (6, 1, 2)
    torch.testing.assert_close(target, batch["target"])
    torch.testing.assert_close(mask[:, 0, 0], torch.tensor([True, False, False, True, True, False]))
    torch.testing.assert_close(loss, torch.nn.functional.mse_loss(output[mask], target[mask]))
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


class ProfileStub(torch.nn.Module):
    """A declared profile grid with position-varying predictions and no downloads."""

    constraints = ModelConstraints("profile", bin_size=128)
    bin_size = 128

    def __init__(self, output_bins=7, multi=False, auto=False):
        super().__init__()
        self.output_bins = output_bins
        self.multi = multi
        self.auto_set_target_length = auto
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.loss_calls = 0

    def forward(self, seq, target=None):
        if target is not None and self.auto_set_target_length:
            self.output_bins = target.size(1)
        start, end = center_crop_bins_to_bp(seq.size(1), self.bin_size, self.output_bins)
        positions = torch.arange(start, end, self.bin_size, device=seq.device)
        predictions = (positions[None, :, None] + torch.arange(2, device=seq.device)) * self.scale
        predictions = predictions.expand(seq.size(0), -1, -1)
        if target is not None:
            self.loss_calls += 1
            return torch.nn.functional.mse_loss(predictions, target)
        return {"human": predictions, "mouse": predictions} if self.multi else predictions


def profile_batch(signal_config, tmp_path, stored_bins, alignment="bin_grid"):
    cfg = {
        **signal_config,
        "out_zarr": str(tmp_path / f"{stored_bins}_{alignment}.zarr"),
        "sequence_length": 2048,
        "target_length": stored_bins * 128,
        "bin_size": 128,
        "target_alignment": alignment,
    }
    build_from_cfg(cfg)
    dataset = SingleSpecieDataset(
        cfg["out_zarr"],
        "train",
        "human",
        {"method": "chromosome", "train_chroms": ["chr1", "short"]},
    )
    return next(iter(DataLoader(dataset, batch_size=6)))


@pytest.mark.parametrize("output_bins", [7, 4])
@pytest.mark.parametrize("multi", [False, True])
def test_full_and_precropped_stores_select_identical_supervision(signal_config, tmp_path, output_bins, multi):
    full = profile_batch(signal_config, tmp_path, 16)
    cropped = profile_batch(signal_config, tmp_path, 7)
    model = ProfileStub(output_bins, multi=multi)
    loss_fn = torch.nn.MSELoss()
    results = []
    for batch in (full, cropped):
        if multi:
            result = process_multi_batch(
                {"human": batch, "mouse": batch}, model, loss_fn, torch.device("cpu"), ["human", "mouse"]
            )
            for values in result:
                torch.testing.assert_close(values["human"], values["mouse"])
            result = tuple(values["human"] for values in result)
        else:
            result = process_single_batch(batch, model, loss_fn, torch.device("cpu"))
            # The run's preflight check sees the same cropped targets and mask as the loss.
            preflight_target, preflight_mask = _effective_targets(batch, model)
            torch.testing.assert_close(preflight_target, result[2])
            torch.testing.assert_close(preflight_mask, result[3])
        results.append(result)
    for actual, expected in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected)
    start, end = center_crop_bins_to_bp(2048, 128, output_bins)
    torch.testing.assert_close(results[0][2], full["target"][:, start // 128 : end // 128])
    torch.testing.assert_close(results[0][3][:, :, 0], full["target_mask"][:, start // 128 : end // 128])
    assert results[0][3].any() and not results[0][3].all()
    results[0][0].backward()
    assert torch.isfinite(model.scale.grad)


@pytest.mark.parametrize("path", ["single", "multi", "preflight", "finetune_fixed", "finetune_auto"])
def test_matching_shapes_with_shifted_bin_origins_are_rejected(signal_config, tmp_path, path):
    batch = profile_batch(signal_config, tmp_path, 7, "bp_centered")
    torch.testing.assert_close(batch["target_coordinates"][0], torch.tensor([2048, 576, 1472, 128]))
    model = ProfileStub(multi=path == "multi", auto=path == "finetune_auto")
    with pytest.raises(ValueError, match=r"bin origins.*\[512, 1408\)"):
        if path == "multi":
            process_multi_batch({"human": batch}, model, torch.nn.MSELoss(), torch.device("cpu"), ["human"])
        elif path == "preflight":
            _effective_targets(batch, model)
        elif path.startswith("finetune"):
            process_finetune_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
        else:
            process_single_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    assert model.loss_calls == 0


@pytest.mark.parametrize("output_bins", [7, 4])
def test_finetuning_aligns_targets_and_masks_before_adapter_loss(signal_config, tmp_path, output_bins):
    batches = [profile_batch(signal_config, tmp_path, bins) for bins in (16, 7)]
    results = [
        process_finetune_batch(batch, ProfileStub(output_bins), torch.nn.MSELoss(), torch.device("cpu"))
        for batch in batches
    ]
    for actual, expected in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected)
    start, end = center_crop_bins_to_bp(2048, 128, output_bins)
    torch.testing.assert_close(results[0][2], batches[0]["target"][:, start // 128 : end // 128])
    torch.testing.assert_close(results[0][3][:, :, 0], batches[0]["target_mask"][:, start // 128 : end // 128])


def test_multispecies_loader_carries_coordinates_to_loss(signal_config):
    cfg = {
        **signal_config,
        "sequence_length": 2048,
        "target_length": 896,
        "bin_size": 128,
        "target_alignment": "bin_grid",
        "species": dict.fromkeys(("human", "mouse"), signal_config["species"]["human"]),
    }
    build_from_cfg(cfg)
    dataset = MultiSpecieRandomDataset(
        cfg["out_zarr"],
        "train",
        ["human", "mouse"],
        {"method": "chromosome", "train_chroms": ["chr1", "short"]},
    )
    batch = next(iter(DataLoader(dataset, batch_size=6)))
    for species in ("human", "mouse"):
        torch.testing.assert_close(
            batch[species]["target_coordinates"], torch.tensor([[2048, 512, 1408, 128]]).expand(6, -1)
        )
    losses, _, targets, masks = process_multi_batch(
        batch, ProfileStub(multi=True), torch.nn.MSELoss(), torch.device("cpu"), ["human", "mouse"]
    )
    for species in losses:
        assert torch.isfinite(losses[species])
        torch.testing.assert_close(targets[species], batch[species]["target"])
        torch.testing.assert_close(masks[species][:, :, 0], batch[species]["target_mask"])


def test_finetune_auto_crop_accepts_aligned_measurement(signal_config, tmp_path):
    batch = profile_batch(signal_config, tmp_path, 7)
    model = ProfileStub(output_bins=4, auto=True)
    loss, output, target, mask = process_finetune_batch(batch, model, torch.nn.MSELoss(), torch.device("cpu"))
    assert model.loss_calls == 1 and model.output_bins == 7
    torch.testing.assert_close(target, batch["target"])
    torch.testing.assert_close(mask[:, :, 0], batch["target_mask"])
    torch.testing.assert_close(loss, torch.nn.functional.mse_loss(output, target))
    loss.backward()
    assert torch.isfinite(model.scale.grad)
