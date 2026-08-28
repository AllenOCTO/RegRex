"""Equivalence and regression tests for the variant-effects compute-core/runner split.

Verifies:
* ``predict_variants`` (pure compute core) and ``run_variant_effects`` (artifact
  runner) produce numerically identical delta/target values for the same
  inputs.
* ``predict_variants`` has no filesystem/plotting side effects.
* Target ordering, species resolution, and empty-input shape semantics are
  preserved.
"""

from pathlib import Path

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from regrex.data.variant_data import VariantData
from regrex.inference_tasks.variant_effects import (
    VariantEffectResult,
    predict_variants,
    run_variant_effects,
)
from regrex.models.base import BaseModel
from regrex.utils.sequence_encoding import NUM_BASES, indices_to_onehot
from tests.interpretation.conftest import LinearScalarModel

SEQ_LEN = 32
NUM_TRACKS = 3


class DictHeadModel(BaseModel):
    """Minimal multi-species model: dict target_names, per-species linear heads."""

    def __init__(self, seq_len: int = SEQ_LEN, tracks: dict[str, int] | None = None):
        super().__init__()
        tracks = tracks or {"human": 2, "mouse": 1}
        self._seq_len = seq_len
        self._target_names = {sp: [f"{sp}_track_{i}" for i in range(n)] for sp, n in tracks.items()}
        self.heads = torch.nn.ModuleDict(
            {sp: torch.nn.Linear(seq_len * NUM_BASES, n, bias=False) for sp, n in tracks.items()}
        )
        for head in self.heads.values():
            torch.nn.init.ones_(head.weight)

    def _onehot(self, x: torch.Tensor) -> torch.Tensor:
        return indices_to_onehot(x) if x.dtype in (torch.int64, torch.int32) else x

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        onehot = self._onehot(x)
        flat = onehot.reshape(onehot.shape[0], -1)
        return {sp: head(flat).unsqueeze(1) for sp, head in self.heads.items()}

    def forward_onehot(self, x: torch.Tensor, species: str | None = None) -> torch.Tensor:
        flat = x.reshape(x.shape[0], -1)
        return self.heads[species](flat).unsqueeze(1)

    @property
    def target_names(self) -> dict[str, list[str]]:
        return self._target_names

    @property
    def input_length(self) -> int:
        return self._seq_len

    @property
    def bin_size(self) -> int:
        return 1

    @property
    def output_bins(self) -> int:
        return 1


@pytest.fixture()
def model() -> LinearScalarModel:
    m = LinearScalarModel(seq_len=SEQ_LEN, num_tracks=NUM_TRACKS)
    m.eval()
    return m


@pytest.fixture()
def variant_data() -> VariantData:
    torch.manual_seed(0)
    n = 6
    wt = torch.randint(0, NUM_BASES, (n, SEQ_LEN), dtype=torch.int64)
    alt = wt.clone()
    alt[:, SEQ_LEN // 2] = (wt[:, SEQ_LEN // 2] + 1) % NUM_BASES
    meta = pd.DataFrame(
        {
            "chrom": ["1"] * n,
            "pos": list(range(100, 100 + n)),
            "ref": ["A"] * n,
            "alt": ["C"] * n,
        }
    )
    return VariantData(wt_sequences=wt, alt_sequences=alt, metadata_df=meta, input_length=SEQ_LEN)


def _make_cfg(tmp_path: Path, **overrides) -> OmegaConf:
    cfg = OmegaConf.create(
        {
            "species": None,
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
    for k, v in overrides.items():
        OmegaConf.update(cfg, k, v)
    return cfg


class TestPredictVariantsPure:
    def test_no_filesystem_or_plot_side_effects(self, model, variant_data, tmp_path, monkeypatch):
        import matplotlib.pyplot as plt

        savefig_calls = []
        monkeypatch.setattr(plt.Figure, "savefig", lambda self, *a, **k: savefig_calls.append(a))

        before = set(tmp_path.iterdir())
        result = predict_variants(model, variant_data, batch_size=2, device="cpu")
        after = set(tmp_path.iterdir())

        assert before == after, "predict_variants must not write to the filesystem"
        assert savefig_calls == [], "predict_variants must not produce plots"
        assert isinstance(result, VariantEffectResult)

    def test_target_ordering_preserved(self, model, variant_data):
        result = predict_variants(model, variant_data, target_indices=[2, 0], device="cpu")
        assert result.target_indices == [2, 0]
        assert result.target_names == [model.target_names[2], model.target_names[0]]
        assert list(result.table.columns).count(f"delta_{model.target_names[2]}") == 1
        assert list(result.table.columns).count(f"delta_{model.target_names[0]}") == 1

    def test_default_targets_use_all_in_model_order(self, model, variant_data):
        result = predict_variants(model, variant_data, device="cpu")
        assert result.target_indices == list(range(NUM_TRACKS))
        assert result.target_names == list(model.target_names)

    def test_empty_variants_returns_empty_typed_result(self, model):
        empty = VariantData(
            wt_sequences=torch.zeros((0, SEQ_LEN), dtype=torch.int64),
            alt_sequences=torch.zeros((0, SEQ_LEN), dtype=torch.int64),
            metadata_df=pd.DataFrame(columns=["chrom", "pos", "ref", "alt"]),
            input_length=SEQ_LEN,
        )
        result = predict_variants(model, empty, device="cpu")
        assert result.table.empty
        assert result.target_indices == list(range(NUM_TRACKS))
        assert result.target_names == list(model.target_names)
        assert list(result.table.columns) == [
            "chrom",
            "pos",
            "ref",
            "alt",
            "target_idx",
            "target_name",
            *(f"delta_{name}" for name in model.target_names),
        ]

    def test_multi_species_requires_species(self, variant_data):
        m = DictHeadModel(seq_len=SEQ_LEN)
        with pytest.raises(ValueError, match="species"):
            predict_variants(m, variant_data, device="cpu")

    def test_multi_species_resolves_species_head(self, variant_data):
        m = DictHeadModel(seq_len=SEQ_LEN)
        result = predict_variants(m, variant_data, device="cpu", species="mouse")
        assert result.species == "mouse"
        assert result.target_names == m.target_names["mouse"]

    def test_batch_size_does_not_change_results(self, model, variant_data):
        full = predict_variants(model, variant_data, batch_size=len(variant_data), device="cpu")
        single = predict_variants(model, variant_data, batch_size=1, device="cpu")
        pd.testing.assert_frame_equal(
            full.table.sort_values("pos").reset_index(drop=True),
            single.table.sort_values("pos").reset_index(drop=True),
        )

    @pytest.mark.parametrize("target_indices", [[-1], [NUM_TRACKS]])
    def test_invalid_target_indices_raise_value_error(self, model, variant_data, target_indices):
        with pytest.raises(ValueError, match="valid range"):
            predict_variants(model, variant_data, target_indices=target_indices, device="cpu")

    def test_duplicate_target_indices_raise_value_error(self, model, variant_data):
        with pytest.raises(ValueError, match="must be unique"):
            predict_variants(model, variant_data, target_indices=[0, 0], device="cpu")

    def test_non_positive_batch_size_raises_value_error(self, model, variant_data):
        with pytest.raises(ValueError, match="batch_size must be positive"):
            predict_variants(model, variant_data, batch_size=0, device="cpu")

    def test_explicit_device_moves_model(self, model, variant_data, monkeypatch):
        original_to = model.to
        devices: list[str] = []

        def _move(device):
            devices.append(str(device))
            return original_to(device)

        monkeypatch.setattr(model, "to", _move)

        predict_variants(model, variant_data, device="cpu")

        assert devices == ["cpu"]


class TestRunnerEquivalence:
    """Runner output must match the pure compute core's values exactly."""

    def _write_variant_files(self, tmp_path: Path) -> tuple[Path, Path]:
        chrom_seq = "ACGT" * 50
        fasta_path = tmp_path / "test.fa"
        with open(fasta_path, "w") as fh:
            fh.write(">1\n")
            fh.write(chrom_seq + "\n")

        gwas_path = tmp_path / "gwas.tsv"
        pd.DataFrame(
            {
                "CHR_ID": ["1"],
                "CHR_POS": [30],
                "STRONGEST SNP-RISK ALLELE": ["rs1-C"],
                "SNPS": ["rs1"],
            }
        ).to_csv(gwas_path, sep="\t", index=False)
        return fasta_path, gwas_path

    def test_runner_matches_compute_core(self, model, tmp_path):
        fasta_path, gwas_path = self._write_variant_files(tmp_path)
        cfg = _make_cfg(
            tmp_path,
            **{
                "variant_effects.gwas_file": str(gwas_path),
                "variant_effects.fasta_file": str(fasta_path),
                "variant_effects.target_idx": 0,
            },
        )

        result = run_variant_effects(model, cfg, tmp_path)

        assert isinstance(result, VariantEffectResult)
        saved = pd.read_csv(tmp_path / "variant_effects.tsv", sep="\t")
        expected = result.table.reset_index(drop=True).copy()
        expected["chrom"] = expected["chrom"].astype(str)
        saved["chrom"] = saved["chrom"].astype(str)
        pd.testing.assert_frame_equal(expected, saved.reset_index(drop=True), check_dtype=False)

        # Directly load the same variant via VariantData and confirm predict_variants
        # (called independently, bypassing the runner) gives identical delta values.
        variant_data = VariantData.from_tsv(
            tsv_path=gwas_path,
            fasta_path=fasta_path,
            input_length=model.input_length,
            chr_col="CHR_ID",
            pos_col="CHR_POS",
            allele_col="STRONGEST SNP-RISK ALLELE",
        )
        direct = predict_variants(model, variant_data, target_indices=[0], device="cpu")
        delta_col = f"delta_{model.target_names[0]}"
        torch.testing.assert_close(
            torch.tensor(result.table[delta_col].to_numpy()),
            torch.tensor(direct.table[delta_col].to_numpy()),
        )

    def test_runner_returns_typed_empty_result_when_no_variants(self, model, tmp_path):
        fasta_path, gwas_path = self._write_variant_files(tmp_path)
        # Position far outside the tiny fixture chromosome -> no valid variants.
        pd.DataFrame(
            {
                "CHR_ID": ["1"],
                "CHR_POS": [10_000],
                "STRONGEST SNP-RISK ALLELE": ["rs1-C"],
                "SNPS": ["rs1"],
            }
        ).to_csv(gwas_path, sep="\t", index=False)
        cfg = _make_cfg(
            tmp_path,
            **{
                "variant_effects.gwas_file": str(gwas_path),
                "variant_effects.fasta_file": str(fasta_path),
                "variant_effects.target_idx": 0,
            },
        )

        result = run_variant_effects(model, cfg, tmp_path)

        assert isinstance(result, VariantEffectResult)
        assert result.table.empty
        assert not (tmp_path / "variant_effects.tsv").exists()

    def test_runner_species_error_before_file_io(self, tmp_path):
        """Invalid species must raise before the runner attempts any variant-file I/O."""
        m = DictHeadModel(seq_len=SEQ_LEN)
        cfg = _make_cfg(
            tmp_path,
            **{
                "variant_effects.gwas_file": str(tmp_path / "does_not_exist.tsv"),
                "variant_effects.fasta_file": str(tmp_path / "does_not_exist.fa"),
            },
            species="unknown_species",
        )
        with pytest.raises(ValueError, match="species|Species"):
            run_variant_effects(m, cfg, tmp_path)
