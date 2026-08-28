"""Tests for ``VariantEffectExperiment`` (config-driven variant-effect runs).

Covers the Phase 2 acceptance criteria from ``experiment_design_plan.md``:

* Equivalence between ``RegRexModel.predict_variant`` (facade) and
  ``VariantEffectExperiment.run()`` (experiment) for the same model, data, and seed.
* Config round-trip: ``save_config()`` -> reload -> same ``experiment_id``.
* ``preview()`` never instantiates a model or loads variant files.
* CLI-parity: the experiment's config-driven (``run_variant_effects``) delegation path
  produces the same artifacts as calling ``run_variant_effects`` directly.
"""

from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.variant_data import VariantData
from regrex.experiments.variant_effects import VariantEffectExperiment
from regrex.inference_tasks.variant_effects import run_variant_effects
from regrex.model_facade import RegRexModel
from regrex.utils.sequence_encoding import NUM_BASES
from tests.interpretation.conftest import LinearScalarModel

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
