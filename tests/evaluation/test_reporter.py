"""Tests for Stage 1 reporting of species/head identity and reporting space."""

import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from regrex.evaluation.reporter import log_to_wandb, write_summary


def _results_frame(species: list[str | None]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "model": "m",
                "dataset": "toy",
                "split": "test",
                "species": name,
                "metric": "mae",
                "mean": float(index),
                "median": float(index),
                "std": 0.0,
                "n_tracks": 2,
                "target_names": [f"{name}_0", f"{name}_1"],
            }
            for index, name in enumerate(species)
        ]
    )


class _FakeRun:
    def __init__(self) -> None:
        self.summary: dict[str, object] = {}

    def log(self, payload: dict) -> None:
        pass

    def finish(self) -> None:
        pass


@pytest.fixture()
def fake_wandb(monkeypatch: pytest.MonkeyPatch) -> _FakeRun:
    run = _FakeRun()
    monkeypatch.setitem(
        sys.modules,
        "wandb",
        SimpleNamespace(init=lambda **_: run, Table=lambda **_: object()),
    )
    return run


def test_summary_round_trips_target_names(tmp_path: Path) -> None:
    parquet_path = write_summary(_results_frame(["hg38", "mm10"]), tmp_path)

    round_tripped = pd.read_parquet(parquet_path)
    assert list(round_tripped["species"]) == ["hg38", "mm10"]
    assert list(round_tripped["target_names"].iloc[1]) == ["mm10_0", "mm10_1"]
    csv_rows = pd.read_csv(tmp_path / "summary.csv")
    assert csv_rows["target_names"].iloc[0] == "hg38_0;hg38_1"


def test_wandb_keys_separate_species_heads(fake_wandb: _FakeRun) -> None:
    log_to_wandb(_results_frame(["hg38", "mm10"]))

    assert set(fake_wandb.summary) == {"eval__mae__m__test__hg38", "eval__mae__m__test__mm10"}


def test_wandb_key_omits_absent_species(fake_wandb: _FakeRun) -> None:
    log_to_wandb(_results_frame([None]))

    assert set(fake_wandb.summary) == {"eval__mae__m__test"}


def test_wandb_key_separates_reporting_spaces(fake_wandb: _FakeRun) -> None:
    # The same entry scored in model and coverage space must not collide on one summary key.
    frame = _results_frame([None, None])
    frame["reporting_space"] = ["model", "coverage"]
    log_to_wandb(frame)

    assert set(fake_wandb.summary) == {"eval__mae__m__test__model", "eval__mae__m__test__coverage"}
