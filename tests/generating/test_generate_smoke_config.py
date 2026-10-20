"""The shipped ``generator=ledidi_smoke`` example, run for real on CPU.

This is the executable form of the documented end-to-end check: a real DilatedCNN,
real Ledidi optimization and the real artifact layout, with no checkpoint, download
or GPU. It is kept small (128 bp, a two-layer oracle, few iterations) so it stays a
fast test rather than a benchmark.
"""

from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from hydra.core.hydra_config import HydraConfig
from omegaconf import open_dict

from regrex.generate import main
from regrex.utils.generation_output_utils import parse_design_fasta

CONF = Path(__file__).resolve().parents[2] / "conf"
_DESIGN_LENGTH = 128
_EDITABLE = range(32, 96)  # conf/generator/ledidi_smoke.yaml freezes both flanks
_EDIT_ALLOWANCE = 64  # hard_edit_budget_fraction 0.5 of 128


def _run(tmp_path: Path, overrides: list[str]) -> Path:
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        cfg = compose(
            config_name="config_generate",
            overrides=[
                "generator=ledidi_smoke",
                "generation_objective@generator.generation_objective=composite_specificity",
                "data=generate/random",
                f"data.length={_DESIGN_LENGTH}",
                "generator.ledidi_params.max_iter=20",
                "generator.ledidi_params.verbose=false",
                *overrides,
            ],
            return_hydra_config=True,
        )
    with open_dict(cfg):
        cfg.hydra.runtime.output_dir = str(tmp_path)
        cfg.logger = None
    HydraConfig.instance().set_config(cfg)
    try:
        main.__wrapped__(cfg)
    finally:
        HydraConfig.instance().cfg = None
    return tmp_path / "generated_sequences"


def _read_sequence(path: Path) -> str:
    return next(line.strip() for line in path.read_text().splitlines() if line and not line.startswith("#"))


@pytest.fixture(scope="module")
def smoke_output(tmp_path_factory) -> Path:
    return _run(tmp_path_factory.mktemp("smoke"), overrides=[])


def test_writes_the_documented_artifacts(smoke_output: Path):
    assert (smoke_output / "original_sequence.txt").exists()
    assert (smoke_output / "sequences.fasta").exists()
    designed = sorted(smoke_output.glob("designed_sequence_*.txt"))
    assert [p.name for p in designed] == [f"designed_sequence_rank{i}.txt" for i in range(1, 9)]


def test_designs_are_valid_sequences_of_the_right_length(smoke_output: Path):
    for path in smoke_output.glob("designed_sequence_*.txt"):
        sequence = _read_sequence(path)
        assert len(sequence) == _DESIGN_LENGTH
        assert set(sequence) <= set("ACGT"), f"{path.name} is not a plain DNA sequence"


def test_constraints_hold_for_every_candidate(smoke_output: Path):
    original = _read_sequence(smoke_output / "original_sequence.txt")

    for path in smoke_output.glob("designed_sequence_*.txt"):
        designed = _read_sequence(path)
        edited = [i for i, (a, b) in enumerate(zip(original, designed, strict=True)) if a != b]
        assert all(i in _EDITABLE for i in edited), f"{path.name} edited a frozen flank position"
        assert len(edited) <= _EDIT_ALLOWANCE, f"{path.name} exceeded the hard edit budget"


def test_optimization_moves_the_objective_tracks(smoke_output: Path):
    """A random oracle gives a small gain, but it must be a gain in the right direction."""
    frame = parse_design_fasta(str(smoke_output / "sequences.fasta"), expand_all_predictions=True)

    assert set(frame["candidate_order"]) == {"rank"}
    assert len(frame) == 8

    header = (smoke_output / "original_sequence.txt").read_text().splitlines()[0]
    original = [float(value) for value in header.split("[", 1)[1].split("]", 1)[0].split()]
    on_target, off_target = original[0], original[2]  # cellA is the only target; cellC is off

    best = frame.iloc[0]
    assert best["pred_0"] > on_target, "the objective did not raise the on-target track"
    assert best["pred_2"] < off_target, "the objective did not quieten the off-target track"


def test_same_seed_reproduces_the_same_designs(tmp_path_factory):
    """Ledidi's sampling is seeded from cfg.seed, so a rerun is byte-identical."""
    first = _run(tmp_path_factory.mktemp("seeded_a"), overrides=["seed=5"])
    second = _run(tmp_path_factory.mktemp("seeded_b"), overrides=["seed=5"])

    assert (first / "sequences.fasta").read_text() == (second / "sequences.fasta").read_text()


def test_loss_balance_reaches_the_designer_as_a_live_object(tmp_path_factory):
    """Regression: a dataclass assigned into a DictConfig became a config node again."""
    output = _run(
        tmp_path_factory.mktemp("balanced"),
        overrides=[
            "loss_balance@generator.loss_balance=normalized",
            "generator.loss_balance.output_weight=0.9",
            "generator.loss_balance.edit_budget_fraction=0.5",
        ],
    )

    assert (output / "sequences.fasta").exists()
