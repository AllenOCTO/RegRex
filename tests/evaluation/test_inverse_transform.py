"""Tests for reporting evaluation metrics in raw coverage space."""

from unittest.mock import MagicMock, patch

import lightning as L
import numpy as np
import pandas as pd
import pytest
import torch
import zarr
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from regrex.data.loading.zarr_dataset import MultiSpecieRandomDataset
from regrex.data.storage.annotation_access import publish_frame
from regrex.data.storage.dataset_store import stamp_schema_version
from regrex.data.targets.target_transforms import BorzoiSquashedScale, SoftClipParams
from regrex.evaluation.evaluator import run_evaluation
from regrex.evaluation.manifest import EvalEntry, EvaluationManifest
from regrex.evaluation.prediction_cache import PredBundle
from regrex.evaluation.predictor import inverse_transform_bundle, resolve_inverse_transform
from regrex.utils.sequence_encoding import NUM_BASES

SHARED_PARAMS = {"sum_stat": "mean", "clip_soft": 32, "scale": 2.0, "clip": 128}


def make_params(track_names=("a", "b")) -> SoftClipParams:
    return SoftClipParams.from_targets_df(
        pd.DataFrame([{**SHARED_PARAMS, "identifier": track} for track in track_names])
    )


def make_bundle(n=3, bins=4, tracks=2) -> PredBundle:
    rng = np.random.default_rng(0)
    preds = rng.uniform(0.0, 80.0, size=(n, bins, tracks)).astype(np.float32)
    targets = rng.uniform(0.0, 80.0, size=(n, bins, tracks)).astype(np.float32)
    mask = np.ones((n, bins, tracks), dtype=np.float32)
    mask[0, 0] = 0.0  # one masked bin, to check collapsing respects it
    return PredBundle(
        preds=preds,
        targets=targets,
        mask=mask,
        preds_collapsed=(preds * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1),
        targets_collapsed=(targets * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1),
        split="test",
        target_names=[chr(ord("a") + i) for i in range(tracks)],
        species=None,
    )


class _Dataset(Dataset):
    def __init__(self, params: SoftClipParams | None) -> None:
        self.celltype_names = ["a", "b"]
        self._params = params

    def target_transform_params(self) -> SoftClipParams | None:
        return self._params

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"seq": torch.zeros(4, dtype=torch.long), "target": torch.zeros(1, 2)}


class _MultiSpeciesDataset(Dataset):
    """Mirrors MultiSpecieRandomDataset: per-species datasets under ``datasets``, no params API."""

    def __init__(self, per_species: dict[str, _Dataset]) -> None:
        self.datasets = per_species

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {"seq": torch.zeros(4, dtype=torch.long), "target": torch.zeros(1, 2)}


class _DataModule(L.LightningDataModule):
    def __init__(self, params: SoftClipParams | None) -> None:
        super().__init__()
        self.test_dataset = _Dataset(params)

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=1)


class _MultiSpeciesDataModule(L.LightningDataModule):
    def __init__(self, per_species: dict[str, SoftClipParams | None]) -> None:
        super().__init__()
        self.test_dataset = _MultiSpeciesDataset({sp: _Dataset(p) for sp, p in per_species.items()})

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=1)


class TestInverseTransformBundle:
    def test_preds_and_targets_are_inverted(self):
        bundle = make_bundle()
        transform = BorzoiSquashedScale(make_params())

        out = inverse_transform_bundle(bundle, transform)

        # Valid bins are inverted; invalid bins are neutralized before inversion, so only valid
        # bins are compared against the direct inverse (they carry every value a metric sees).
        valid = bundle.mask.astype(bool)
        np.testing.assert_allclose(
            out.preds[valid], transform.inverse(torch.from_numpy(bundle.preds)).numpy()[valid], rtol=1e-6
        )
        np.testing.assert_allclose(
            out.targets[valid], transform.inverse(torch.from_numpy(bundle.targets)).numpy()[valid], rtol=1e-6
        )

    def test_mask_is_unchanged(self):
        bundle = make_bundle()
        out = inverse_transform_bundle(bundle, BorzoiSquashedScale(make_params()))
        np.testing.assert_array_equal(out.mask, bundle.mask)

    def test_collapsed_is_recomputed_not_inverted(self):
        """The transform is non-linear: mean of un-squashed bins != un-squashed mean."""
        bundle = make_bundle()
        transform = BorzoiSquashedScale(make_params())

        out = inverse_transform_bundle(bundle, transform)

        expected = (out.preds * out.mask).sum(axis=1) / out.mask.sum(axis=1).clip(min=1)
        np.testing.assert_allclose(out.preds_collapsed, expected, rtol=1e-6)
        naive = transform.inverse(torch.from_numpy(bundle.preds_collapsed).unsqueeze(1)).squeeze(1).numpy()
        assert not np.allclose(out.preds_collapsed, naive)

    def test_input_bundle_is_not_mutated(self):
        bundle = make_bundle()
        before = bundle.preds.copy()
        inverse_transform_bundle(bundle, BorzoiSquashedScale(make_params()))
        np.testing.assert_array_equal(bundle.preds, before)

    def test_masked_out_of_domain_values_are_neutralized(self):
        # A negative in a padded/invalid bin is outside the transform's domain but cannot affect
        # any metric, so inversion must neutralize it rather than fail, and the collapse must
        # ignore that bin. sum_sqrt is used so a surviving negative would raise the domain guard.
        params = SoftClipParams.from_targets_df(
            pd.DataFrame(
                [
                    {"sum_stat": "sum_sqrt", "clip_soft": 32, "scale": 2.0, "clip": 128, "identifier": t}
                    for t in ("a", "b")
                ]
            )
        )
        bundle = make_bundle()  # only bin [0, 0] is masked
        bundle.preds[0, 0, 0] = -5.0
        bundle.targets[0, 0, 0] = -7.0

        out = inverse_transform_bundle(bundle, BorzoiSquashedScale(params))

        assert np.isfinite(out.preds_collapsed).all()
        assert np.isfinite(out.targets_collapsed).all()

    def test_negative_in_valid_bin_still_raises(self):
        # A genuinely out-of-domain prediction in a valid bin is a real error and must surface.
        bundle = make_bundle()
        bundle.preds[1, 0, 0] = -5.0  # a valid bin (only sample 0 bin 0 is masked)
        with pytest.raises(ValueError, match="negative"):
            inverse_transform_bundle(bundle, BorzoiSquashedScale(make_params()))

    def test_round_trip_recovers_coverage_below_hard_clip(self):
        """Forward -> inverse is exact below the hard clip, so a coverage-space metric computed
        after ``inverse_transform_bundle`` matches the same metric on the original coverage arrays.

        ``SHARED_PARAMS`` (clip_soft=32, clip=128, scale=2.0, mean power=1.0) maps uniform(0, 80)
        coverage to at most ~78 in model space -- well under the hard clip -- so nothing is lost.
        """
        transform = BorzoiSquashedScale(make_params())
        rng = np.random.default_rng(1)
        coverage_preds = rng.uniform(0.0, 80.0, size=(3, 4, 2)).astype(np.float32)
        coverage_targets = rng.uniform(0.0, 80.0, size=(3, 4, 2)).astype(np.float32)
        mask = np.ones((3, 4, 2), dtype=np.float32)

        # Store the bundle in model space, the direction predictions are actually emitted in.
        model_preds = transform.forward(torch.from_numpy(coverage_preds)).numpy()
        model_targets = transform.forward(torch.from_numpy(coverage_targets)).numpy()
        bundle = PredBundle(
            preds=model_preds,
            targets=model_targets,
            mask=mask,
            preds_collapsed=model_preds.mean(axis=1),
            targets_collapsed=model_targets.mean(axis=1),
        )

        out = inverse_transform_bundle(bundle, transform)

        # Un-squashing amplifies float32 rounding as it stretches values, so allow a small rtol.
        torch.testing.assert_close(torch.from_numpy(out.preds), torch.from_numpy(coverage_preds), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            torch.from_numpy(out.targets), torch.from_numpy(coverage_targets), rtol=1e-4, atol=1e-4
        )

        mae_after_inverse = np.abs(out.preds - out.targets).mean()
        mae_in_coverage = np.abs(coverage_preds - coverage_targets).mean()
        torch.testing.assert_close(torch.tensor(mae_after_inverse), torch.tensor(mae_in_coverage), rtol=1e-4, atol=1e-4)


class TestResolveUntransform:
    def test_none_returns_none(self):
        assert resolve_inverse_transform(None, _DataModule(make_params()), "test", ["a", "b"]) is None

    def test_auto_reads_params_from_the_dataset(self):
        transform = resolve_inverse_transform("auto", _DataModule(make_params()), "test", ["a", "b"])

        assert transform.params.track_names == ("a", "b")
        torch.testing.assert_close(transform.params.clip_soft, torch.full((2,), 32.0, dtype=torch.float64))

    def test_auto_orders_params_by_prediction_track_order(self):
        transform = resolve_inverse_transform("auto", _DataModule(make_params(("b", "a"))), "test", ["a", "b"])
        assert transform.params.track_names == ("a", "b")

    def test_auto_raises_when_the_dataset_records_no_params(self):
        with pytest.raises(ValueError, match="inverse_transform='auto' needs the target-space parameters"):
            resolve_inverse_transform("auto", _DataModule(None), "test", ["a", "b"])

    def test_explicit_spec_does_not_consult_the_dataset(self):
        spec = {"name": "borzoi_squashed_scale", "params": SHARED_PARAMS}

        transform = resolve_inverse_transform(spec, _DataModule(None), "test", ["a", "b"])

        assert transform.params.track_names == ("a", "b")


@pytest.fixture
def multi_species_zarr(tmp_path):
    """Two-species zarr where only `human` records target-space params."""
    zarr_root = tmp_path / "multi.zarr"
    root = zarr.open_group(str(zarr_root), mode="w")
    stamp_schema_version(root)

    n, length, bins, n_tracks = 4, 32, 2, 2
    for species in ("human", "mouse"):
        grp = root.create_group(species)
        grp.create_array("seq", data=np.random.randint(0, NUM_BASES, size=(n, length), dtype=np.uint8))
        target = grp.create_array("target", data=np.abs(np.random.randn(n, bins, n_tracks)).astype(np.float32))
        if species == "human":
            for key, value in BorzoiSquashedScale(make_params()).zarr_attrs().items():
                target.attrs[key] = value
        ids = [f"chr1_{i}" for i in range(n)]
        grp.create_array("id", data=np.array(ids))
        coords = pd.DataFrame(
            {
                "id": ids,
                "chromosome": ["chr1"] * n,
                "start": np.arange(n) * length,
                "end": (np.arange(n) + 1) * length,
                "left_pad": np.zeros(n, dtype=int),
                "right_pad": np.zeros(n, dtype=int),
            }
        )
        publish_frame(
            str(zarr_root),
            species,
            "sequences",
            coords,
            description="Test sequence annotation.",
            variables={"left_pad": "Test variable left_pad.", "right_pad": "Test variable right_pad."},
            produced_by="test fixture",
        )
        publish_frame(
            str(zarr_root),
            species,
            "tracks",
            pd.DataFrame({"track_id": ["a", "b"]}),
            description="Test tracks annotation.",
            produced_by="test fixture",
        )

    return zarr_root, {"method": "chromosome", "train_chroms": ["chr1"], "val_chroms": [], "test_chroms": ["chr1"]}


class _RealMultiSpeciesDataModule(L.LightningDataModule):
    """Wraps the real MultiSpecieRandomDataset, not a stand-in for it."""

    def __init__(self, zarr_root, split_config) -> None:
        super().__init__()
        self.test_dataset = MultiSpecieRandomDataset(
            zarr_root=zarr_root, split="test", species_list=["human", "mouse"], split_config=split_config
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(self.test_dataset, batch_size=1)


class TestMultiSpeciesAutoRealWrapper:
    """The stub below mirrors the wrapper's contract; this pins it against the real class."""

    def test_auto_reads_params_through_the_real_wrapper(self, multi_species_zarr):
        datamodule = _RealMultiSpeciesDataModule(*multi_species_zarr)

        transform = resolve_inverse_transform("auto", datamodule, "test", ["a", "b"], species="human")

        assert transform.params.track_names == ("a", "b")
        torch.testing.assert_close(transform.params.clip_soft, make_params().clip_soft)

    def test_real_wrapper_itself_exposes_no_params_api(self, multi_species_zarr):
        """Why the species hop is needed: the wrapper has no target_transform_params()."""
        datamodule = _RealMultiSpeciesDataModule(*multi_species_zarr)

        assert not hasattr(datamodule.test_dataset, "target_transform_params")
        assert set(datamodule.test_dataset.datasets) == {"human", "mouse"}

    def test_species_without_recorded_params_raises(self, multi_species_zarr):
        datamodule = _RealMultiSpeciesDataModule(*multi_species_zarr)

        with pytest.raises(ValueError, match="needs the target-space parameters"):
            resolve_inverse_transform("auto", datamodule, "test", ["a", "b"], species="mouse")


class TestMultiSpeciesAuto:
    """`auto` must reach the per-species dataset a multi-species datamodule wraps."""

    def test_auto_reads_the_selected_species_dataset(self):
        datamodule = _MultiSpeciesDataModule({"human": make_params(), "mouse": None})

        transform = resolve_inverse_transform("auto", datamodule, "test", ["a", "b"], species="human")

        assert transform.params.track_names == ("a", "b")

    def test_auto_without_a_species_raises_rather_than_reporting_missing_params(self):
        datamodule = _MultiSpeciesDataModule({"human": make_params()})

        with pytest.raises(ValueError, match="needs one species"):
            resolve_inverse_transform("auto", datamodule, "test", ["a", "b"])

    def test_auto_with_an_unknown_species_raises(self):
        datamodule = _MultiSpeciesDataModule({"human": make_params()})

        with pytest.raises(ValueError, match="not in the dataset"):
            resolve_inverse_transform("auto", datamodule, "test", ["a", "b"], species="rat")

    def test_selected_species_without_params_still_raises(self):
        datamodule = _MultiSpeciesDataModule({"human": make_params(), "mouse": None})

        with pytest.raises(ValueError, match="needs the target-space parameters"):
            resolve_inverse_transform("auto", datamodule, "test", ["a", "b"], species="mouse")


class TestNegativePredictionFailure:
    """A model emitting negatives aborts the run; the message must say which entry and why."""

    @patch("regrex.evaluation.evaluator.load_model")
    @patch("regrex.evaluation.evaluator._resolve_data_config")
    @patch("regrex.evaluation.evaluator.predict_and_cache")
    def test_error_names_the_entry_split_and_reason(
        self,
        mock_predict: MagicMock,
        mock_resolve_cfg: MagicMock,
        mock_load_model: MagicMock,
        tmp_path,
    ) -> None:
        ckpt = tmp_path / "model.ckpt"
        ckpt.touch()
        model = MagicMock()
        model.eval = MagicMock(return_value=model)
        model.to = MagicMock(return_value=model)
        model.target_names = ["a", "b"]
        mock_load_model.return_value = model
        mock_resolve_cfg.return_value = OmegaConf.create({"_target_": "unittest.mock.MagicMock"})

        bundle = make_bundle()
        bundle.preds[1, 0, 0] = -0.25  # a valid bin (sample 0 bin 0 is masked); a real out-of-domain prediction
        mock_predict.return_value = {"test": bundle}

        manifest = EvaluationManifest.from_config(
            {
                "manifest": {
                    "entries": [
                        {
                            "name": "my_entry",
                            "model": str(ckpt),
                            "dataset": "demo/single_species",
                            "splits": ["test"],
                            "metrics": ["mae"],
                            "inverse_transform": {"name": "borzoi_squashed_scale", "params": SHARED_PARAMS},
                        }
                    ]
                }
            }
        )
        cfg = OmegaConf.create(
            {
                "seed": 42,
                "device": "cpu",
                "cache_dir": str(tmp_path / "cache"),
                "output_dir": str(tmp_path / "output"),
                "use_cache": False,
            }
        )

        with patch("regrex.evaluation.evaluator.instantiate", return_value=MagicMock()):
            with pytest.raises(ValueError) as excinfo:
                run_evaluation(manifest, cfg)

        message = str(excinfo.value)
        assert "my_entry" in message and "test" in message  # which entry, which split
        assert "negative values" in message  # why it failed
        assert "-0.25" in message  # the offending value


class TestManifestField:
    def test_defaults_to_none(self):
        assert EvalEntry(name="e", model="m", dataset="d").inverse_transform is None

    @pytest.mark.parametrize(
        "value",
        ["auto", {"name": "borzoi_squashed_scale", "params": SHARED_PARAMS}],
    )
    def test_accepted_values(self, value):
        cfg = {"manifest": {"entries": [{"model": "/tmp/a.ckpt", "dataset": "d", "inverse_transform": value}]}}
        assert EvaluationManifest.from_config(cfg).entries[0].inverse_transform == value

    @pytest.mark.parametrize("value", ["raw", "true", 1, ["auto"]])
    def test_rejected_values(self, value):
        cfg = {"manifest": {"entries": [{"model": "/tmp/a.ckpt", "dataset": "d", "inverse_transform": value}]}}
        with pytest.raises(ValueError, match="inverse_transform"):
            EvaluationManifest.from_config(cfg)
