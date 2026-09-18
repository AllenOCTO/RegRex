"""Tests for ``VariantEffectExperiment`` (config-driven variant-effect runs).

Covers the Phase 2 acceptance criteria from ``experiment_design_plan.md``:

* Equivalence between ``RegRexModel.predict_variant`` (facade) and
  ``VariantEffectExperiment.run()`` (experiment) for the same model, data, and seed.
* Config round-trip: ``save_config()`` -> reload -> same ``experiment_id``.
* ``preview()`` never instantiates a model or loads variant files.
* CLI-parity: the experiment's config-driven (``run_variant_effects``) delegation path
  produces the same artifacts as calling ``run_variant_effects`` directly.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from pytest_mock import MockerFixture

from regrex.data.variant_data import VariantData
from regrex.experiments.variant_effects import VariantEffectExperiment
from regrex.inference_tasks.variant_effects import VariantEffectResult, predict_variants, run_variant_effects
from regrex.model_facade import RegRexModel
from regrex.utils.sequence_encoding import NUM_BASES
from tests.interpretation.conftest import LinearScalarModel
from tests.models.test_prediction import _MultiSpeciesModel

SEQ_LEN = 32
NUM_TRACKS = 3


def _make_cfg(**overrides) -> OmegaConf:
    cfg = OmegaConf.create(
        {
            "seed": 0,
            "species": None,
            "device": "cpu",
            "plot": {"dpi": 100},
            "variant_effects": {
                "vcf_file": None,
                "gwas_file": "unused.tsv",
                "fasta_file": "unused.fa",
                "target_idx": None,
                "batch_size": 4,
                "max_variants": None,
                "output_file": "variant_effects.tsv",
                "plot_top_n": 0,
            },
        }
    )
    for key, value in overrides.items():
        OmegaConf.update(cfg, key, value)
    return cfg


@pytest.fixture()
def model() -> LinearScalarModel:
    m = LinearScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
    m.eval()
    return m


@pytest.fixture()
def single_variant() -> VariantData:
    torch.manual_seed(0)
    wt = torch.randint(0, NUM_BASES, (1, SEQ_LEN), dtype=torch.int64)
    alt = wt.clone()
    alt[:, SEQ_LEN // 2] = (wt[:, SEQ_LEN // 2] + 1) % NUM_BASES
    meta = pd.DataFrame({"chrom": ["1"], "pos": [100], "ref": ["A"], "alt": ["C"]})
    return VariantData(wt_sequences=wt, alt_sequences=alt, metadata_df=meta, input_length=SEQ_LEN)


class TestFromInputs:
    def test_builds_config_and_preview_without_io(self, model, single_variant, tmp_path: Path) -> None:
        output = tmp_path / "variant_results"
        model.train()
        experiment = VariantEffectExperiment.from_inputs(
            model=model,
            variants=single_variant,
            output=output,
            target_indices=(2, 0),
            batch_size=3,
            seed=123,
        )

        assert OmegaConf.to_container(experiment.config, resolve=True) == {
            "name": "variant_effects",
            "seed": 123,
            "species": None,
            "device": "cpu",
            "hydra": {"run": {"dir": str(output)}},
            "variant_effects": {"target_idx": [2, 0], "batch_size": 3},
        }
        preview = experiment.preview()
        assert preview.output_dir == output
        assert preview.estimated_work == {"n_models": 1, "n_variants": 1, "n_target_tracks": 2}
        assert {item.name for item in preview.non_serializable} == {"model", "variants"}
        assert not preview.is_headless_safe
        assert not output.exists()
        assert model.training
        assert next(model.parameters()).device.type == "cpu"

    @pytest.mark.parametrize("target_indices", [None, 0, (2, 0)])
    def test_runs_and_reloads_with_injected_inputs(
        self, model, single_variant, tmp_path: Path, target_indices: int | Sequence[int] | None
    ) -> None:
        experiment = VariantEffectExperiment.from_inputs(
            model=model, variants=single_variant, output=str(tmp_path), target_indices=target_indices
        )
        assert experiment.config.variant_effects.batch_size == 32
        result = experiment.run()
        expected = predict_variants(model, single_variant, target_indices=experiment.config.variant_effects.target_idx)
        pd.testing.assert_frame_equal(result.table, expected.table)
        assert result.target_indices == expected.target_indices
        assert result.target_names == expected.target_names
        assert {path.name for path in tmp_path.iterdir()} == {"provenance.json"}
        provenance = json.loads((tmp_path / "provenance.json").read_text())
        assert provenance["experiment_id"] == experiment.experiment_id

        saved_path = experiment.save_config(tmp_path / "config.yaml")
        reloaded = VariantEffectExperiment(OmegaConf.load(saved_path), model=model, variants=single_variant)
        assert reloaded.output_dir == tmp_path
        assert reloaded.experiment_id == experiment.experiment_id
        pd.testing.assert_frame_equal(reloaded.run().table, result.table)

    def test_passes_species_and_device(self, single_variant, tmp_path: Path) -> None:
        model = _MultiSpeciesModel().eval()
        experiment = VariantEffectExperiment.from_inputs(
            model=model,
            variants=single_variant,
            output=tmp_path,
            species="mouse",
            device=torch.device("cpu"),
            batch_size=1,
        )
        result = experiment.run()
        expected = predict_variants(model, single_variant, species="mouse", batch_size=1)
        pd.testing.assert_frame_equal(result.table, expected.table)
        assert result.species == "mouse"
        assert result.target_names == expected.target_names
        assert experiment.config.device == "cpu"

    @pytest.mark.parametrize("batch_size", [0, -1, True, 1.5])
    def test_rejects_invalid_batch_size(self, model, single_variant, tmp_path: Path, batch_size) -> None:
        with pytest.raises(ValueError, match="batch_size must be a positive integer"):
            VariantEffectExperiment.from_inputs(
                model=model, variants=single_variant, output=tmp_path, batch_size=batch_size
            )


class TestFacadeExperimentEquivalence:
    """Mandatory equivalence: facade single-variant result == Experiment result."""

    def test_predict_variant_matches_experiment_run(self, model, single_variant, tmp_path):
        facade_result = RegRexModel(model).predict_variant(single_variant)

        cfg = _make_cfg(**{"variant_effects.batch_size": 1})
        experiment = VariantEffectExperiment(config=cfg, model=model, variants=single_variant, output_dir=tmp_path)
        experiment_result = experiment.run()

        assert facade_result.target_names == experiment_result.target_names
        assert facade_result.target_indices == experiment_result.target_indices
        delta_cols = [f"delta_{name}" for name in facade_result.target_names]
        torch.testing.assert_close(
            torch.tensor(facade_result.table[delta_cols].to_numpy()),
            torch.tensor(experiment_result.table[delta_cols].to_numpy()),
        )
        assert (tmp_path / "provenance.json").exists()

    def test_seed_is_applied_before_model_instantiation(self, model, single_variant, tmp_path, monkeypatch):
        events: list[str] = []
        original_manual_seed = torch.manual_seed

        def _manual_seed(seed):
            events.append("seed")
            return original_manual_seed(seed)

        def _instantiate(_config):
            events.append("instantiate")
            return model

        monkeypatch.setattr(torch, "manual_seed", _manual_seed)
        monkeypatch.setattr("hydra.utils.instantiate", _instantiate)
        cfg = _make_cfg(model={"_target_": "tests.DummyModel"})

        VariantEffectExperiment(
            config=cfg,
            variants=single_variant,
            output_dir=tmp_path,
        ).run()

        assert events[:2] == ["seed", "instantiate"]


class TestConfigRoundTrip:
    def test_from_config_run_writes_readable_provenance(self, model, single_variant, tmp_path: Path) -> None:
        experiment = VariantEffectExperiment.from_config(
            {
                "device": "cpu",
                "seed": 123,
                "variant_effects.fasta_file": str(tmp_path / "unused.fa"),
                "variant_effects.batch_size": 1,
            },
            model=model,
            variants=single_variant,
            output_dir=tmp_path,
            extra_overrides=["species=null"],
        )
        assert OmegaConf.is_missing(experiment.config.hydra.job, "num")
        expected = RegRexModel(model).predict_variant(single_variant)

        result = experiment.run()

        pd.testing.assert_frame_equal(result.table, expected.table)
        provenance = json.loads((tmp_path / "provenance.json").read_text())
        assert provenance["experiment_id"] == experiment.experiment_id
        assert provenance["seed"] == 123
        assert provenance["device"] == "cpu"
        assert provenance["config"]["variant_effects"]["batch_size"] == 1
        assert provenance["config"]["hydra"]["job"]["num"] == "???"
        assert provenance["config"]["hydra"]["sweep"]["subdir"] == "${hydra.job.num}"
        assert OmegaConf.is_missing(experiment.config.hydra.job, "num")

    def test_save_and_reload_preserves_experiment_id(self, tmp_path):
        cfg = _make_cfg()
        experiment = VariantEffectExperiment(config=cfg, output_dir=tmp_path)
        saved_path = experiment.save_config(tmp_path / "config" / "resolved.yaml")

        reloaded_cfg = OmegaConf.load(saved_path)
        reloaded = VariantEffectExperiment(config=reloaded_cfg, output_dir=tmp_path)

        assert reloaded.experiment_id == experiment.experiment_id

    def test_operational_only_change_keeps_same_id(self, tmp_path):
        cfg = _make_cfg()
        base_id = VariantEffectExperiment(config=cfg, output_dir=tmp_path).experiment_id

        cfg_variant = _make_cfg(**{"plot.dpi": 999})
        other_id = VariantEffectExperiment(config=cfg_variant, output_dir=tmp_path).experiment_id
        assert base_id == other_id

        cfg_variant_seed = _make_cfg(seed=1)
        seed_changed_id = VariantEffectExperiment(config=cfg_variant_seed, output_dir=tmp_path).experiment_id
        assert seed_changed_id != base_id


class TestPreviewDoesNotLoad:
    def test_preview_does_not_instantiate_model_or_load_variant_files(self, tmp_path, monkeypatch):
        def _boom(*args, **kwargs):
            raise AssertionError("preview() must not instantiate a model or load variant data")

        monkeypatch.setattr("hydra.utils.instantiate", _boom)
        monkeypatch.setattr(VariantData, "from_tsv", staticmethod(_boom))
        monkeypatch.setattr(VariantData, "from_vcf", staticmethod(_boom))

        cfg = _make_cfg(**{"variant_effects.target_idx": [0, 1]})
        preview = VariantEffectExperiment(config=cfg, output_dir=tmp_path).preview()

        assert preview.output_dir == tmp_path
        assert preview.estimated_work["n_target_tracks"] == 2
        assert preview.non_serializable == ()

    def test_preview_reports_injected_live_objects(self, model, single_variant, tmp_path):
        cfg = _make_cfg()
        preview = VariantEffectExperiment(
            config=cfg, model=model, variants=single_variant, output_dir=tmp_path
        ).preview()

        names = {finding.name for finding in preview.non_serializable}
        assert names == {"model", "variants"}
        assert preview.estimated_work["n_variants"] == 1


class TestDevicePlacement:
    @pytest.mark.parametrize("inject_model", [True, False])
    @pytest.mark.parametrize("inject_variants", [True, False])
    def test_places_model_before_runner_delegation(
        self,
        model,
        single_variant,
        tmp_path: Path,
        mocker: MockerFixture,
        inject_model: bool,
        inject_variants: bool,
    ) -> None:
        expected = RegRexModel(model).predict_variant(single_variant)
        placement = mocker.patch.object(model, "to", return_value=model)
        instantiate = mocker.patch("hydra.utils.instantiate", return_value=model)
        cfg = _make_cfg(device="cuda", model={"_target_": "tests.DummyModel"})

        def run_with_placed_model(resolved_model, *args, **kwargs) -> VariantEffectResult:
            assert resolved_model is model
            placement.assert_called_once_with("cuda")
            return expected

        runner_name = "predict_variants" if inject_variants else "run_variant_effects"
        runner = mocker.patch(f"regrex.experiments.variant_effects.{runner_name}", side_effect=run_with_placed_model)
        experiment = VariantEffectExperiment(
            config=cfg,
            model=model if inject_model else None,
            variants=single_variant if inject_variants else None,
            output_dir=tmp_path,
        )

        assert experiment.run() is expected
        runner.assert_called_once()
        assert runner.call_args.args[1] is (single_variant if inject_variants else cfg)
        if inject_model:
            instantiate.assert_not_called()
        else:
            instantiate.assert_called_once_with(cfg.model)


class TestCliParity:
    """The config-driven (no injected variants) run() path must match ``run_variant_effects``."""

    def _write_variant_files(self, tmp_path: Path) -> tuple[Path, Path]:
        fasta_path = tmp_path / "test.fa"
        with open(fasta_path, "w") as fh:
            fh.write(">1\n")
            fh.write(("ACGT" * 50) + "\n")

        gwas_path = tmp_path / "gwas.tsv"
        pd.DataFrame(
            {"CHR_ID": ["1"], "CHR_POS": [30], "STRONGEST SNP-RISK ALLELE": ["rs1-C"], "SNPS": ["rs1"]}
        ).to_csv(gwas_path, sep="\t", index=False)
        return fasta_path, gwas_path

    def test_experiment_run_matches_direct_runner_call(self, model, tmp_path):
        fasta_path, gwas_path = self._write_variant_files(tmp_path)
        cfg = _make_cfg(
            **{
                "variant_effects.gwas_file": str(gwas_path),
                "variant_effects.fasta_file": str(fasta_path),
                "variant_effects.target_idx": 0,
            }
        )

        direct_dir = tmp_path / "direct"
        direct_dir.mkdir()
        direct_result = run_variant_effects(model, cfg, direct_dir)

        experiment_dir = tmp_path / "experiment"
        experiment = VariantEffectExperiment(config=cfg, model=model, output_dir=experiment_dir)
        experiment_result = experiment.run()

        pd.testing.assert_frame_equal(
            direct_result.table.reset_index(drop=True), experiment_result.table.reset_index(drop=True)
        )
        direct_artifact = (direct_dir / "variant_effects.tsv").read_text()
        experiment_artifact = (experiment_dir / "variant_effects.tsv").read_text()
        assert direct_artifact == experiment_artifact
        assert (experiment_dir / "provenance.json").exists()

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA for a real device transition")
    @pytest.mark.parametrize(("source_device", "target_device"), [("cpu", "cuda"), ("cuda", "cpu")])
    @pytest.mark.parametrize("inject_variants", [True, False])
    def test_configured_device_is_used_for_both_variant_sources(
        self,
        model,
        single_variant,
        tmp_path: Path,
        source_device: str,
        target_device: str,
        inject_variants: bool,
    ) -> None:
        fasta_path, gwas_path = self._write_variant_files(tmp_path)
        cfg = _make_cfg(
            **{
                "device": target_device,
                "variant_effects.gwas_file": str(gwas_path),
                "variant_effects.fasta_file": str(fasta_path),
                "variant_effects.target_idx": 0,
            }
        )
        model.to(source_device)
        output_dir = tmp_path / "experiment"

        result = VariantEffectExperiment(
            config=cfg,
            model=model,
            variants=single_variant if inject_variants else None,
            output_dir=output_dir,
        ).run()

        assert len(result.table) == 1
        assert next(model.parameters()).device.type == target_device
        provenance = json.loads((output_dir / "provenance.json").read_text())
        assert torch.device(provenance["device"]).type == target_device
