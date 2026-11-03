"""Real oracle-input and optimization witnesses for generation fill streams."""

import random
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
import torch

from regrex.data.inputs.sequences import YamlSequenceProvider
from regrex.generating._record import read_run_record
from regrex.generating.generator import DesignOracle, SequenceGenerator
from regrex.generating.objectives import MeanOnStrength, WeightedCompositeObjective
from regrex.models.base import BaseModel
from regrex.utils.fill_strategies import FillConfig
from regrex.utils.sequence_encoding import indices_to_onehot, seq_to_indices


class WindowOracle(BaseModel):
    """Position-sensitive CPU oracle, observing the actual differentiable input."""

    input_length = 64
    bin_size = 1
    output_bins = 64
    target_names = ["signal"]

    def __init__(self):
        super().__init__()
        self.register_buffer("base_weights", torch.tensor([1.0, 2.0, 4.0, 8.0]))
        self.register_buffer("positions", torch.arange(1, 65, dtype=torch.float32) / 64)
        self._observed: list[torch.Tensor] = []

    def forward(self, x, species=None):
        return self.forward_onehot(indices_to_onehot(x), species=species)

    def forward_onehot(self, x, species=None):
        self._observed.append(x.detach().clone())
        return ((x * self.base_weights).sum(-1) * self.positions).unsqueeze(-1)


def _sequence(strategy):
    # Tangermeme rejects the four-base insert for insufficient shuffle diversity.
    return "AACAGATA" if strategy == "dinucleotide_shuffle" else "ACAA"


def _insert(strategy):
    return indices_to_onehot(torch.as_tensor(seq_to_indices(_sequence(strategy))).unsqueeze(0))


@pytest.fixture
def fill_config(request, tmp_path):
    strategy = request.param
    kwargs = {}
    if strategy == "quiet_locus":
        genome = tmp_path / "background.fa"
        bases = np.random.RandomState(91).choice(list("ACGT"), size=2048)
        genome.write_text(">chr1\n" + "".join(bases) + "\n")
        kwargs = {"genome": str(genome), "chrom": "chr1", "start": 0, "end": 2048}
    return FillConfig(strategy=strategy, include_fill_in_signal=True, strategy_kwargs=kwargs)


def _background(window, strategy):
    insert = _insert(strategy)
    start = (64 - insert.shape[1]) // 2
    end = start + insert.shape[1]
    torch.testing.assert_close(window[:, start:end], insert.expand(len(window), -1, -1))
    return torch.cat([window[:, :start], window[:, end:]], dim=1)


@pytest.mark.parametrize("fill_config", ["random", "dinucleotide_shuffle", "quiet_locus"], indirect=True)
@pytest.mark.parametrize("explicit_seed", [False, True])
@pytest.mark.parametrize("resample", [False, True])
def test_seeded_run_fill_sequence_repeats_without_freezing_resampling(tmp_path, fill_config, explicit_seed, resample):
    models = [WindowOracle(), WindowOracle()]
    configs = [
        {
            "target_names": ["signal"],
            "sparsity_mode": "ignore",
            "fill": replace(fill_config, seed=1729 + i if explicit_seed else None, resample_each_call=resample),
        }
        for i in range(2)
    ]
    engine = SequenceGenerator(
        models=models,
        sequence_provider=YamlSequenceProvider([_sequence(fill_config.strategy)]),
        target_configs=configs,
        generation_objective=WeightedCompositeObjective([MeanOnStrength()]),
        method_params={
            "device": "cpu",
            "max_iter": 3,
            "batch_size": 2,
            "n_samples": 2,
            "input_mask": list(range(len(_sequence(fill_config.strategy)))),
            "input_loss": torch.nn.L1Loss(reduction="sum"),
            "output_loss": torch.nn.MSELoss(),
            "l": 0,
            "verbose": False,
        },
        seed=42,
        output_path=str(tmp_path / "first"),
    )
    runs, windows, records = [], [], []
    for repetition in range(2):
        for model in models:
            model._observed.clear()
        engine.output_path = tmp_path / str(repetition)
        random.seed(100 + repetition)
        np.random.seed(200 + repetition)
        torch.manual_seed(300 + repetition)
        python_state, numpy_state, torch_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
        runs.append(engine.generate())
        assert random.getstate() == python_state
        current_numpy = np.random.get_state()
        assert current_numpy[0] == numpy_state[0]
        np.testing.assert_array_equal(current_numpy[1], numpy_state[1])
        assert current_numpy[2:] == numpy_state[2:]
        torch.testing.assert_close(torch.get_rng_state(), torch_state)
        windows.append([[x.clone() for x in model._observed] for model in models])
        records.append(read_run_record(engine.output_path))
        assert records[-1].candidates.sequence.tolist() == [_sequence(fill_config.strategy)] * 2
        assert records[-1].candidates.edit_count.tolist() == [0, 0]
    pd.testing.assert_frame_equal(records[0].candidates, records[1].candidates)
    torch.testing.assert_close(runs[0]["designed_predictions"], runs[1]["designed_predictions"])
    seeds = [oracle["settings"]["fill"]["seed"] for oracle in records[0].config["generation"]["oracles"]]
    assert seeds[0] != seeds[1]
    if explicit_seed:
        assert seeds == [1729, 1730]
    for first, second in zip(windows[0], windows[1], strict=True):
        assert len(first) >= 4
        for a, b in zip(first, second, strict=True):
            torch.testing.assert_close(a, b)
            background = _background(a, fill_config.strategy)
            if not resample:
                torch.testing.assert_close(
                    background, _background(first[0], fill_config.strategy).expand(len(a), -1, -1)
                )
        # Equal batch sizes and identical frozen inserts must still advance draws.
        equal_sized = [_background(x, fill_config.strategy) for x in first if x.shape == first[0].shape]
        assert len(equal_sized) >= 2
        if resample:
            assert any(not torch.equal(equal_sized[0], later) for later in equal_sized[1:])


@pytest.mark.parametrize("fill_config", ["random", "dinucleotide_shuffle", "quiet_locus"], indirect=True)
@pytest.mark.parametrize("seed", [1729, None])
def test_oracle_stream_does_not_depend_on_other_oracle_calls(fill_config, seed):
    torch.manual_seed(42)
    config = replace(fill_config, seed=seed, resample_each_call=True)
    a, b, replay = [DesignOracle(WindowOracle(), fill=config) for _ in range(3)]
    x = _insert(fill_config.strategy).permute(0, 2, 1).expand(2, -1, -1)
    for _ in range(4):
        b(x)
        for _ in range(3):
            a(x)
        replay(x)
    for observed, expected in zip(b.model._observed, replay.model._observed, strict=True):
        torch.testing.assert_close(observed, expected)
        _background(observed, fill_config.strategy)
    assert any(not torch.equal(b.model._observed[0], later) for later in b.model._observed[1:])


def test_dinucleotide_four_base_insert_reports_insufficient_diversity():
    oracle = DesignOracle(WindowOracle(), fill=FillConfig(strategy="dinucleotide_shuffle", seed=1729))
    with pytest.raises(ValueError, match="lack of diversity"):
        oracle(_insert("random").permute(0, 2, 1))


@pytest.mark.parametrize("fill_config", ["quiet_locus"], indirect=True)
def test_quiet_locus_without_offset_range_keeps_declared_background(fill_config):
    kwargs = {key: value for key, value in fill_config.strategy_kwargs.items() if key != "end"}
    oracle = DesignOracle(
        WindowOracle(), fill=replace(fill_config, seed=1729, resample_each_call=True, strategy_kwargs=kwargs)
    )
    for _ in range(4):
        oracle(_insert("quiet_locus").permute(0, 2, 1))
    for window in oracle.model._observed:
        torch.testing.assert_close(window, oracle.model._observed[0])
        _background(window, "quiet_locus")
