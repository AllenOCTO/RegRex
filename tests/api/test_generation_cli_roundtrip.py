"""A run designed by the CLI, read back through the Python API.

This is the boundary neither side's unit tests cover: the CLI composes its run
with Hydra and the Python API composes its own, and for a while each recorded
what only it could read. A record from one path has to describe its run to the
other, or a reader silently reports the wrong settings for a real design.
"""

import subprocess
import sys
from pathlib import Path

import pytest
import torch
import yaml

from regrex import GenerationResult
from regrex.models.dilated_cnn import create_dilated_cnn
from regrex.utils.fill_strategies import FillConfig

ROOT = Path(__file__).resolve().parents[2]
_LENGTH = 64
_TRACKS = ["cellA", "cellB", "cellC"]

_MODEL_YAML = """
_target_: regrex.models.dilated_cnn.create_dilated_cnn
target_names: [cellA, cellB, cellC]
input_length: 64
output_bins: 1
first_conv_filters: 8
first_conv_filter_size: 5
first_conv_activation: {_target_: torch.nn.GELU}
first_conv_normalization: null
first_conv_pool: null
first_conv_dropout: null
n_dil_layers: 1
num_filters: 8
filter_size: 3
activation: {_target_: torch.nn.ReLU}
normalization: null
dropout: null
dense_bias: true
output_activation: {_target_: torch.nn.Softplus}
"""

_GENERATOR_YAML = """
defaults:
  - /loss@method_params.input_loss: l1
  - /loss@method_params.output_loss: poisson
  - _self_
method: ledidi
_target_: regrex.generating.generator.SequenceGenerator
target_configs:
  track_targets: {cellA: 4.0}
  sparsity_mode: "zero"
  fuzzy_match: false
  species: null
  reduce: "mean"
  padding_mode: "random"
  fill: ${fill}
max_iter: 10
method_params:
  input_loss: ???
  output_loss: ???
  n_repeats: 1
  n_samples: 4
  tau: 1.0
  l: 0
  batch_size: 2
  early_stopping_iter: 5
  min_improvement: 1e-4
  lr: 0.5
  report_iter: 10
  input_mask: null
  initial_weights: null
  eps: 1e-4
  verbose: false
  return_history: true
  trajectory_interval: null
hard_edit_budget_fraction: null
logging_config: {}
log_all_predictions: false
record_fill_context: true
output_path: ${hydra:runtime.output_dir}/generated_sequences
"""


def _oracle():
    """The same architecture the CLI config builds, for re-predicting its designs."""
    return create_dilated_cnn(
        _TRACKS,
        input_length=_LENGTH,
        output_bins=1,
        first_conv_filters=8,
        first_conv_filter_size=5,
        first_conv_activation={"_target_": "torch.nn.GELU"},
        first_conv_normalization=None,
        first_conv_pool=None,
        first_conv_dropout=None,
        n_dil_layers=1,
        num_filters=8,
        filter_size=3,
        activation={"_target_": "torch.nn.ReLU"},
        normalization=None,
        dropout=None,
        dense_bias=True,
        output_activation={"_target_": "torch.nn.Softplus"},
    )


def _design_through_the_cli(root: Path, config: dict, *, overrides: list[str] | None = None) -> GenerationResult:
    """Run one real ``regrex/generate.py`` process on *config*, and reopen its record."""
    conf = root / "conf"
    (conf / "model").mkdir(parents=True)
    (conf / "generator").mkdir(parents=True)
    (conf / "model" / "tiny_cnn.yaml").write_text(_MODEL_YAML)
    (conf / "generator" / "tiny.yaml").write_text(yaml.safe_dump(config))

    completed = subprocess.run(
        [
            sys.executable,
            "regrex/generate.py",
            f"--config-dir={conf}",
            "model=tiny_cnn",
            "generator=tiny",
            *(overrides or []),
            f"data.length={_LENGTH}",
            "fill=n",
            "seed=0",
            "name=cli_roundtrip",
            f"hydra.run.dir={root / 'run'}",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(root),
            "WANDB_MODE": "disabled",
            "MPLBACKEND": "Agg",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        },
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(f"regrex/generate.py failed:\n{completed.stdout[-3000:]}\n{completed.stderr[-3000:]}")

    records = list(root.rglob("generation.yaml"))
    assert records, f"the CLI run wrote no record under {root}"
    return GenerationResult.open(records[0].parent)


@pytest.fixture(
    scope="module", params=[(method, sparsity) for method in ("ledidi", "gradabeam") for sparsity in ("zero", "ignore")]
)
def cli_run(tmp_path_factory, request) -> GenerationResult:
    """Design once through a real ``regrex/generate.py`` process, and reopen it."""
    root = tmp_path_factory.mktemp("cli")
    method, sparsity = request.param
    config = yaml.safe_load(_GENERATOR_YAML.replace('"zero"', f'"{sparsity}"').replace("cellA: 4.0", "cellC: 4.0"))
    objective_override: list[str] = []
    if method == "gradabeam":
        config.pop("defaults")
        config["method"] = method
        config["max_edits"] = 4
        config["device"] = "cpu"
        config["max_iter"] = 2
        config["method_params"] = {
            "beam_size": 4,
            "n_samples": 4,
            "max_rollout_len": 2,
            "n_rollouts_per_root": 1,
        }
        if sparsity == "zero":
            objective_override = ["generation_objective@generator.generation_objective=composite_specificity"]
        else:
            config["generation_objective"] = {
                "_target_": "regrex.generating.objectives.WeightedCompositeObjective",
                "components": [{"_target_": "regrex.generating.objectives.MeanOnStrength"}],
            }
    return _design_through_the_cli(root, config, overrides=objective_override)


@pytest.mark.integration
@pytest.mark.slow
def test_a_cli_run_reports_the_tracks_it_designed_for(cli_run):
    """``on_target`` used to come back empty for every CLI run."""
    assert cli_run.on_target == []
    assert cli_run.off_target is None
    assert cli_run.config["generation"]["track_targets"] == [{"cellC": 4.0}]


@pytest.mark.integration
@pytest.mark.slow
def test_a_cli_run_reports_the_fill_it_resolved(cli_run):
    """``fill=n`` is a preset name on the command line and a configuration in the run."""
    fill = cli_run._recorded_fill(0)

    assert isinstance(fill, FillConfig)
    assert fill.strategy.lower() in {"n", "pad_token"}


@pytest.mark.integration
@pytest.mark.slow
def test_a_cli_run_reports_how_it_queried_its_oracle(cli_run):
    settings = cli_run._oracle_settings(0)

    assert settings["reduce"] == "mean"
    assert settings["padding_mode"] == "random"
    assert isinstance(settings["fill"], FillConfig)


@pytest.mark.integration
@pytest.mark.slow
def test_a_cli_run_records_the_oracle_that_answered(cli_run):
    """The contract a reader has to agree with before re-predicting anything."""
    (oracle,) = cli_run._recorded_oracles()

    assert oracle["tracks"] == _TRACKS
    assert oracle["input_length"] == _LENGTH
    assert isinstance(oracle["weights"], str) and oracle["weights"]


@pytest.mark.integration
@pytest.mark.slow
def test_a_cli_run_reopens_with_its_candidates_and_artifacts(cli_run):
    assert len(cli_run) >= 1
    selected = cli_run._recorded_oracles()[0]["settings"]["target_tracks"]
    assert cli_run.track_names == [_TRACKS[index] for index in selected]
    assert "candidates" in cli_run.artifacts
    assert cli_run.fill_context() is not None


@pytest.mark.integration
@pytest.mark.slow
def test_a_cli_run_refuses_an_oracle_it_did_not_use(cli_run):
    """A differently shaped model answers a different question, and is told so."""
    other = create_dilated_cnn(
        _TRACKS,
        input_length=_LENGTH * 2,
        output_bins=1,
        first_conv_filters=8,
        first_conv_filter_size=5,
        first_conv_activation={"_target_": "torch.nn.GELU"},
        first_conv_normalization=None,
        first_conv_pool=None,
        first_conv_dropout=None,
        n_dil_layers=1,
        num_filters=8,
        filter_size=3,
        activation={"_target_": "torch.nn.ReLU"},
        normalization=None,
        dropout=None,
        dense_bias=True,
        output_activation={"_target_": "torch.nn.Softplus"},
    )

    with pytest.raises(ValueError, match="not an oracle of run"):
        cli_run.predict(other)


@pytest.mark.integration
@pytest.mark.slow
def test_a_cli_run_re_predicts_through_the_python_api(cli_run):
    """The settings have to be usable, not merely present.

    The CLI's oracle is built under the run's seed, so rebuilding it the same way
    reproduces its weights; re-predicting then has to agree with what the run
    recorded, under the fill the record carries.
    """
    import numpy as np

    from regrex.models._model_state import state_fingerprint

    torch.manual_seed(0)
    oracle = _oracle()

    (recorded,) = cli_run._recorded_oracles()
    assert state_fingerprint(oracle) == recorded["weights"], "the CLI's oracle did not rebuild from its seed"

    predicted = cli_run.predict(oracle)

    assert list(predicted.columns) == list(cli_run.predictions.columns)
    assert np.allclose(predicted.to_numpy(), cli_run.predictions.to_numpy(), atol=1e-6)


# --------------------------------------------------------------------------- #
# The other direction: a Python-composed design, replayed by the CLI
# --------------------------------------------------------------------------- #

_DESIGN_LENGTH = 32


def _checkpoint(path: Path, *, target_names: list[str] | None = None) -> Path:
    """A real checkpoint, so the exported job loads the oracle's own weights back."""
    from regrex.models.lightning_module import BaseLightningModule

    torch.manual_seed(0)
    module = BaseLightningModule(
        mode="single-species",
        species="human",
        target_names=_TRACKS if target_names is None else target_names,
        model_config={
            "_target_": "regrex.models.dilated_cnn.create_dilated_cnn",
            "input_length": _LENGTH,
            "output_bins": 1,
            "first_conv_filters": 8,
            "first_conv_filter_size": 5,
            "first_conv_activation": {"_target_": "torch.nn.GELU"},
            "first_conv_normalization": None,
            "first_conv_pool": None,
            "first_conv_dropout": None,
            "n_dil_layers": 1,
            "num_filters": 8,
            "filter_size": 3,
            "activation": {"_target_": "torch.nn.ReLU"},
            "normalization": None,
            "dropout": None,
            "dense_bias": True,
            "output_activation": {"_target_": "torch.nn.Softplus"},
        },
        optimizer_config={"_target_": "torch.optim.Adam", "_partial_": True},
        scheduler_config={},
        loss_fn_config={"_target_": "torch.nn.MSELoss"},
        learning_rate=1e-3,
        train_metrics_config=[],
        val_metrics_config=[],
    )
    torch.save({"hyper_parameters": dict(module.hparams), "state_dict": module.state_dict()}, path)
    return path


def _exported(tmp_path: Path, *, seed=0, padded=False, method="ledidi", off_target="all"):
    """A short design composed in Python, written out as a CLI job."""
    import regrex
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.experiments import Generation

    oracle = regrex.Model.from_checkpoint(_checkpoint(tmp_path / "oracle.ckpt"))
    design = Generation(
        model=oracle,
        # Half the oracle's window: the design is placed under the run's fill, which
        # is the case a full-window design never exercises.
        sequences=SequenceData.from_integer_encoded(
            torch.tensor([([-1] * 14 + [0, 1, 2, 3] + [-1] * 14) if padded else [0, 1, 2, 3] * (_DESIGN_LENGTH // 4)]),
            input_length=_DESIGN_LENGTH,
            bin_size=1,
        ),
        on_target=["cellA"],
        off_target=off_target,
        objective="composite_specificity",
        fill="n",
        n_candidates=2,
        seed=seed,
        output_dir=tmp_path / "python",
        record_fill_context=True,
        method=method,
        max_iter=3,
        device="cpu",
        overrides=(
            [
                "generator.method_params.batch_size=2",
                "generator.method_params.lr=0.5",
                "loss@generator.method_params.input_loss=l1",
                "loss@generator.method_params.output_loss=poisson",
            ]
            if method == "ledidi"
            else [
                "generator.method_params.beam_size=4",
                "generator.method_params.max_rollout_len=2",
                "generator.method_params.n_rollouts_per_root=1",
            ]
        ),
    )
    return design, design.to_yaml(tmp_path / "job" / "replay.yaml")


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "seed,padded,off_target",
    [
        (0, False, "all"),
        (17, True, "all"),
        pytest.param(7, False, ["cellB"], id="subset"),
    ],
)
@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
def test_an_exported_design_replays_in_a_fresh_cli_process(tmp_path, seed, padded, method, off_target):
    """The gate this stack was asked for: Python composes it, the CLI runs it.

    The exported file used to hold only the settings ``from_yaml`` reads, so handing
    it to the CLI failed with ``Key 'generator' is not in struct`` — the two halves
    of the API could not hand a run to each other.
    """
    design, exported = _exported(tmp_path, seed=seed, padded=padded, method=method, off_target=off_target)

    completed = subprocess.run(
        [sys.executable, "regrex/generate.py", f"--config-dir={exported.parent}", f"--config-name={exported.stem}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "WANDB_MODE": "disabled",
            "MPLBACKEND": "Agg",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        },
        check=False,
    )
    if completed.returncode != 0:
        pytest.fail(f"the exported job did not run:\n{completed.stdout[-3000:]}\n{completed.stderr[-3000:]}")

    replayed = GenerationResult.open(
        next(iter(sorted((tmp_path / "python" / "replay").rglob("generation.yaml")))).parent
    )
    designed = design.run()

    for result in (replayed, designed):
        assert result.config["generation"]["max_iter"] == 3
        assert result.config["generation"]["device"] == "cpu"
    assert replayed.on_target == designed.on_target
    assert replayed.off_target == designed.off_target
    if isinstance(off_target, list):
        assert list(replayed.predictions.columns) == ["cellA", "cellB"]
    assert replayed.sequences == designed.sequences
    import numpy as np

    for column in designed.candidates.select_dtypes(include="number").columns:
        np.testing.assert_allclose(replayed.candidates[column], designed.candidates[column], rtol=1e-5, atol=1e-6)
    for key, context in designed.fill_context().items():
        np.testing.assert_array_equal(replayed.fill_context()[key], context)
    assert len(replayed) == len(designed)
    assert all(len(sequence) == _DESIGN_LENGTH for sequence in replayed.sequences)
    # Same oracle weights, not merely the same architecture.
    assert replayed._recorded_oracles()[0]["weights"] == designed._recorded_oracles()[0]["weights"]

    from regrex.experiments import Generation

    replay = Generation.from_yaml(
        replayed.run_dir / "generation.yaml", model=design._models[0], sequences=design._sequences
    )
    assert replay.preview().max_iter == design.preview().max_iter == 3
    assert replay.preview().device == design.preview().device == "cpu"
    assert replay.preview().generation.resolved_objective == design.preview().generation.resolved_objective


@pytest.mark.parametrize("method", ["ledidi", "gradabeam"])
@pytest.mark.parametrize("completed", [False, True], ids=["job", "record"])
@pytest.mark.parametrize(
    ("on_target", "local_targets", "on_positions"),
    [
        (["B", "A", "C"], [["A", "C"], ["B", "A"]], [[0, 1], [0, 1]]),
        (["C", "A", "B"], [["C", "A"], ["A", "B"]], [[1, 0], [1, 0]]),
    ],
    ids=["interleaved", "reversed"],
)
def test_overlapping_target_orders_roundtrip(tmp_path, method, completed, on_target, local_targets, on_positions):
    """A global declaration can interleave targets absent from individual models."""
    import numpy as np
    import pandas as pd

    from regrex import Model
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.experiments import Generation
    from regrex.generating._composition import resolve_objective
    from regrex.utils.sequence_encoding import seq_to_one_hot_torch

    models = [
        Model.from_checkpoint(_checkpoint(tmp_path / f"oracle-{i}.ckpt", target_names=tracks))
        for i, tracks in enumerate((["A", "C", "off"], ["B", "A", "off"]))
    ]
    for model in models:
        model.module.eval()
    reference = "ACGT" * (_LENGTH // 4)
    sequences = SequenceData([reference], input_length=_LENGTH)
    params = {"batch_size": 2}
    params.update(
        {"verbose": False} if method == "ledidi" else {"beam_size": 2, "max_rollout_len": 1, "n_rollouts_per_root": 1}
    )
    design = Generation(
        model=models,
        sequences=sequences,
        on_target=on_target,
        off_target=["off"],
        objective="composite_specificity",
        method=method,
        device="cpu",
        max_iter=2,
        method_params=params,
        seed=17,
        n_candidates=2,
        output_dir=tmp_path / "python",
    )
    exported = design.to_yaml(tmp_path / "job" / "replay.yaml")
    original = design.run()
    source = original.run_dir / "generation.yaml" if completed else exported
    # This was the failing call: the flattened union A,C,B rejected local B,A.
    replay = Generation.from_yaml(source, model=models, sequences=sequences, output_dir=tmp_path / "replay")
    replayed = replay.run()

    def check_result(result):
        assert result.sequences == original.sequences
        assert list(result.predictions.columns) == [
            "model_1/A",
            "model_1/C",
            "model_1/off",
            "model_2/B",
            "model_2/A",
            "model_2/off",
        ]
        for index, oracle in enumerate(result.config["generation"]["oracles"]):
            query = oracle["settings"]
            assert query["target_names"] == local_targets[index]
            assert query["track_indices"] == on_positions[index]
            assert query["target_tracks"] == [0, 1, 2]
            assert query["on_target_prediction_indices"] == on_positions[index]
            assert query["off_target"] == ["off"]
        encoded = torch.stack([seq_to_one_hot_torch(seq).T for seq in result.sequences])
        baseline = seq_to_one_hot_torch(reference).T.unsqueeze(0)
        with torch.no_grad():
            predictions = torch.cat([model.module.forward_onehot(encoded)[:, 0] for model in models], dim=1)
            baseline_predictions = torch.cat([model.module.forward_onehot(baseline)[:, 0] for model in models], dim=1)
        torch.testing.assert_close(torch.tensor(result.predictions.to_numpy(), dtype=torch.float32), predictions)
        objective = resolve_objective("composite_specificity")
        objective.prepare(baseline_predictions, [0, 1, 3, 4])
        torch.testing.assert_close(
            torch.tensor(result.candidates["objective_loss"].to_numpy(), dtype=torch.float32),
            objective.per_sequence_loss(predictions),
        )
        pd.testing.assert_frame_equal(result.loss_history, original.loss_history, rtol=1e-5, atol=1e-6)
        for column in original.candidates.select_dtypes(include="number").columns:
            np.testing.assert_allclose(result.candidates[column], original.candidates[column], rtol=1e-5, atol=1e-6)

    check_result(original)
    check_result(replayed)
    if completed:
        cli_dir = tmp_path / "cli"
        command = subprocess.run(
            [
                sys.executable,
                "regrex/generate.py",
                f"--config-dir={exported.parent}",
                f"--config-name={exported.stem}",
                f"hydra.run.dir={cli_dir}",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(tmp_path),
                "WANDB_MODE": "disabled",
                "MPLBACKEND": "Agg",
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            },
        )
        assert command.returncode == 0, command.stdout[-3000:] + command.stderr[-3000:]
        cli_record = next(cli_dir.rglob("generation.yaml"))
        check_result(GenerationResult.open(cli_record.parent))
        check_result(
            Generation.from_yaml(
                cli_record,
                model=models,
                sequences=sequences,
                output_dir=tmp_path / "cli-replay",
            ).run()
        )


@pytest.mark.integration
@pytest.mark.slow
def test_an_exported_job_reopens_in_python_as_the_run_it_describes(tmp_path):
    """One file, both directions: what the CLI runs is what from_yaml composes."""
    import regrex
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.experiments import Generation

    design, exported = _exported(tmp_path)
    oracle = regrex.Model.from_checkpoint(tmp_path / "oracle.ckpt")

    reopened = Generation.from_yaml(
        exported,
        model=oracle,
        sequences=SequenceData.from_integer_encoded(
            torch.tensor([[0, 1, 2, 3] * (_DESIGN_LENGTH // 4)]), input_length=_DESIGN_LENGTH, bin_size=1
        ),
        output_dir=tmp_path / "reopened",
    )

    preview = reopened.preview()["generation"]
    assert preview["on_target"] == ["cellA"]
    assert preview["off_target"] == "all"


@pytest.mark.integration
@pytest.mark.slow
def test_a_borrowed_oracle_is_refused_rather_than_exported(tmp_path):
    """A live module's weights are not in the file, and a rebuilt architecture is another oracle."""
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.experiments import Generation

    torch.manual_seed(0)
    design = Generation(
        model=_oracle(),
        sequences=SequenceData.from_integer_encoded(
            torch.tensor([[0, 1, 2, 3] * (_LENGTH // 4)]), input_length=_LENGTH, bin_size=1
        ),
        on_target=["cellA"],
        off_target="all",
        objective="composite_specificity",
        n_candidates=2,
        seed=0,
        output_dir=tmp_path / "live",
        max_iter=3,
        method_params={"batch_size": 2, "lr": 0.5, "input_loss": "l1", "output_loss": "poisson"},
    )

    with pytest.raises(ValueError, match="borrows a live module"):
        design.to_yaml(tmp_path / "refused.yaml")


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize("index", [1, -1])
def test_export_preserves_original_source_selection(tmp_path, index):
    import numpy as np
    import yaml
    from hydra.utils import instantiate

    import regrex
    from regrex.data.inputs.sequence_data import SequenceData
    from regrex.experiments import Generation
    from regrex.utils.sequence_encoding import indices_to_seq

    checkpoint_model = regrex.Model.from_checkpoint(_checkpoint(tmp_path / "oracle.ckpt"))
    encoded = torch.tensor([[0] * 32, [1] * 32, [-1] * 32])
    encoded[:, 10:14] = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 0], [3, 2, 1, 0]])
    masks = torch.zeros_like(encoded, dtype=torch.bool)
    masks[:, 10:14] = True
    sequences = SequenceData.from_integer_encoded(encoded, content_mask=masks, input_length=32, bin_size=1)
    selected = index % len(sequences)
    design = Generation(
        model=checkpoint_model,
        sequences=sequences,
        sequence_index=index,
        on_target=["cellA"],
        off_target="all",
        objective="composite_specificity",
        fill=FillConfig(strategy="random", placement="right"),
        record_fill_context=True,
        design_window=(10, 13),
        max_edit_fraction=1 / 32,
        n_candidates=2,
        seed=17,
        output_dir=tmp_path / "selected",
        max_iter=3,
        method_params={"batch_size": 2, "lr": 0.5, "input_loss": "l1", "output_loss": "poisson"},
    )
    exported = design.to_yaml(tmp_path / "job" / "selected.yaml")
    job = yaml.safe_load(exported.read_text())
    provider = instantiate(job["data"])
    assert provider.index == 0
    assert provider.source_selection["index"] == selected
    torch.testing.assert_close(provider.get_sequences(), sequences.one_hot[selected : selected + 1].permute(0, 2, 1))
    torch.testing.assert_close(provider.get_content_mask(), masks[selected : selected + 1])
    baseline = design.run()
    expected_original = indices_to_seq(encoded[selected].numpy())

    def assert_run(result):
        assert result.original == expected_original
        assert result.sequences == baseline.sequences
        np.testing.assert_allclose(result.predictions, baseline.predictions, rtol=1e-5, atol=1e-6)
        for candidate in result.sequences:
            assert candidate[:10] == expected_original[:10]
            assert candidate[14:] == expected_original[14:]
            assert sum(a != b for a, b in zip(candidate, expected_original, strict=True)) <= 1
        container = result.to_sequence_data(model=checkpoint_model)
        expected_mask = torch.zeros_like(container.content_mask)
        expected_mask[:, 42:46] = True
        torch.testing.assert_close(container.content_mask, expected_mask)
        checkpoint_model.module.eval()
        with torch.no_grad():
            actual = checkpoint_model.module.forward_onehot(
                container.one_hot, content_mask=container.content_mask
            ).squeeze(1)
        np.testing.assert_allclose(actual.numpy(), result.predictions, atol=1e-6)

    def cli(path, label):
        out = tmp_path / label
        completed = subprocess.run(
            [
                sys.executable,
                "regrex/generate.py",
                f"--config-dir={path.parent}",
                f"--config-name={path.stem}",
                f"hydra.run.dir={out}",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            env={
                "PATH": "/usr/bin:/bin",
                "HOME": str(tmp_path),
                "WANDB_MODE": "disabled",
                "MPLBACKEND": "Agg",
                "CUDA_VISIBLE_DEVICES": "",
                "OMP_NUM_THREADS": "2",
                "MKL_NUM_THREADS": "2",
            },
        )
        assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
        result = GenerationResult.open(out)
        assert_run(result)
        assert result.config["generation"]["input"]["index"] == 0
        assert result.config["generation"]["input"]["source_selection"]["index"] == selected
        return result

    assert_run(baseline)
    bound_row = Generation.from_yaml(
        exported, model=checkpoint_model, sequences=sequences[selected], output_dir=tmp_path / "bound-row"
    )
    assert bound_row._index == 0
    assert_run(bound_row.run())
    cli_result = cli(exported, "cli-job")
    for label, path in (
        ("job", exported),
        ("python-record", baseline.run_dir / "generation.yaml"),
        ("cli-record", cli_result.run_dir / "generation.yaml"),
    ):
        replay = Generation.from_yaml(
            path, model=checkpoint_model, sequences=sequences, output_dir=tmp_path / f"python-{label}"
        )
        assert replay._index == selected
        assert replay._method_params["input_mask"] == design._method_params["input_mask"]
        assert replay._config["hard_edit_budget_fraction"] == design._config["hard_edit_budget_fraction"]
        replayed_python = replay.run()
        assert_run(replayed_python)
        if label == "cli-record":
            # Keep the declarative recipe through another completed Python record.
            replay = Generation.from_yaml(
                replayed_python.run_dir / "generation.yaml",
                model=checkpoint_model,
                sequences=sequences,
                output_dir=tmp_path / "nested-python",
            )
            assert_run(replay.run())
        if label != "job":
            cli(replay.to_yaml(tmp_path / f"job-{label}" / "replay.yaml"), f"cli-{label}")


@pytest.mark.integration
@pytest.mark.slow
@pytest.mark.parametrize(
    "method,component",
    [
        ("ledidi", "initialization_sequence_provider"),
        ("ledidi", "initialization_sequence_provider_preset"),
        ("gradabeam", "initialization_sequence_provider"),
        ("gradabeam", "initialization_sequence_provider_preset"),
        ("ledidi", "loss_balance"),
        ("ledidi", "loss_balance_preset"),
    ],
)
def test_cli_only_components_execute_but_python_replay_refuses_them(tmp_path, method, component):
    from copy import deepcopy

    import hydra
    import yaml
    from omegaconf import OmegaConf

    from regrex.experiments import Generation

    design, exported = _exported(tmp_path, seed=17, method=method)
    document = yaml.safe_load(exported.read_text())
    field = component.removesuffix("_preset")
    if field == "initialization_sequence_provider":
        provider = deepcopy(document["data"])
        provider.pop("source_selection", None)
        provider["seq_data"]["integer_encoded"]["data"][0][16] = 3
        initial = hydra.utils.instantiate(OmegaConf.create(provider))
        assert not torch.equal(initial.get_sequences(1), design._sequences.one_hot.permute(0, 2, 1))
        if component.endswith("_preset"):
            extra = tmp_path / "conf"
            group = extra / "data"
            group.mkdir(parents=True)
            (group / "staged.yaml").write_text(yaml.safe_dump(provider))
            document["hydra"]["searchpath"].append(f"file://{extra}")
            document["defaults"].insert(0, {"data@generator.initialization_sequence_provider": "staged"})
        else:
            document["generator"][field] = provider
    elif component == "loss_balance_preset":
        document["defaults"].insert(0, {"loss_balance@generator.loss_balance": "normalized"})
    else:
        document["generator"][field] = {
            "_target_": "regrex.generating.loss_composition.NormalizedLossComposition",
            "output_weight": 0.9,
            "edit_budget_fraction": 0.1,
        }
    output_dir = tmp_path / "cli-result"
    document["generator"]["output_path"] = str(output_dir)
    exported.write_text(yaml.safe_dump(document))
    completed = subprocess.run(
        [sys.executable, "regrex/generate.py", f"--config-dir={exported.parent}", f"--config-name={exported.stem}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={
            "PATH": "/usr/bin:/bin",
            "HOME": str(tmp_path),
            "WANDB_MODE": "disabled",
            "MPLBACKEND": "Agg",
            "CUDA_VISIBLE_DEVICES": "",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        },
        check=False,
    )
    assert completed.returncode == 0, completed.stdout[-3000:] + completed.stderr[-3000:]
    result = GenerationResult.open(output_dir)
    assert len(result) == 2
    settings = result.config["generation"]
    if field == "initialization_sequence_provider":
        assert settings["input"]["separate_initialization"] is True
    else:
        assert settings["loss_balance"]["output_weight"] == (0.5 if component == "loss_balance_preset" else 0.9)
    recorded = output_dir / "generation.yaml"
    older = yaml.safe_load(recorded.read_text())
    older["config"]["generation"]["input"].pop("separate_initialization")
    legacy = tmp_path / "without-initialization-flag.yaml"
    legacy.write_text(yaml.safe_dump(older))
    for path in (exported, recorded, legacy):
        with pytest.raises(ValueError, match=field + ".*CLI"):
            Generation.from_yaml(path, model=design._models[0], sequences=design._sequences)


@pytest.mark.integration
@pytest.mark.slow
def test_a_cli_ledidi_run_designs_inside_a_strict_edit_budget(tmp_path):
    """Issue #630: the campaign that failed was a capped Ledidi run, composed by the CLI.

    The cap has to reach the optimizer from a Hydra job the same way it reaches it
    from Python, and the record has to describe the constrained design it produced.
    """
    config = yaml.safe_load(_GENERATOR_YAML.replace("cellA: 4.0", "cellC: 4.0"))
    config["max_edits"] = 2
    config["device"] = "cpu"
    config["max_iter"] = 20

    capped = _design_through_the_cli(tmp_path, config)

    assert capped.original is not None
    edits = [
        sum(1 for before, after in zip(capped.original, sequence, strict=True) if before != after)
        for sequence in capped.sequences
    ]
    assert len(capped) == 4
    assert all(count <= 2 for count in edits), edits
    assert capped.candidates["edit_count"].tolist() == edits
    assert capped.candidates["edit_allowance"].eq(2).all()
    assert capped.config["generation"]["max_edits"] == 2
    assert capped.config["generation"]["method"] == "ledidi"
