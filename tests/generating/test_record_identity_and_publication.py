"""Regression witnesses for durable record identity and publication boundaries."""

from functools import partial

import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from regrex.generate import _replayable_config
from regrex.generating._record import (
    canonical_config,
    discover_runs,
    read_run_record,
    run_id_for,
    structure_fingerprint,
    write_run_record,
)


def _write(path, run_id="first", history=True):
    return write_run_record(
        path,
        config={"name": run_id},
        run_id=run_id,
        candidates=pd.DataFrame({"run_id": [run_id], "sequence": ["NA"]}),
        loss_history=pd.DataFrame({"total_loss": [1.0]}) if history else None,
    )


def test_credentials_are_requirements_not_persisted_values(tmp_path, monkeypatch):
    monkeypatch.setenv("REGREX_TEST_AUTH", "synthetic-first")
    cfg = OmegaConf.create({"model": {"hf_token": "${oc.env:REGREX_TEST_AUTH}", "name": "oracle"}})
    first = _replayable_config(cfg)
    monkeypatch.setenv("REGREX_TEST_AUTH", "synthetic-second")
    second = _replayable_config(cfg)
    assert first == second
    assert first["model"]["hf_token"] == "???"
    assert run_id_for({"api_key": "synthetic-first"}) == run_id_for({"api_key": "synthetic-second"})
    _write(tmp_path)
    write_run_record(tmp_path, config=cfg, run_id="auth", candidates=pd.DataFrame({"run_id": ["auth"]}))
    assert "synthetic-" not in (tmp_path / "generation.yaml").read_text()


def test_functions_and_bound_parameters_affect_identity():
    mse = torch.nn.functional.mse_loss
    l1 = torch.nn.functional.l1_loss
    assert run_id_for({"loss": mse}) != run_id_for({"loss": l1})
    assert run_id_for({"loss": partial(mse, reduction="sum")}) != run_id_for({"loss": partial(mse, reduction="mean")})
    assert canonical_config({"loss": mse}) == canonical_config({"loss": mse})


def test_unidentifiable_closure_is_rejected():
    with pytest.raises(ValueError, match="callable"):
        canonical_config({"loss": lambda x: x})


def test_alphagenome_prediction_space_affects_structure(monkeypatch):
    import regrex.models.alphagenome as ag

    monkeypatch.setattr(ag, "AlphaGenome", lambda **kwargs: torch.nn.Identity())
    model = ag.AlphaGenomeWrapper(prediction_space="model")
    experimental = ag.AlphaGenomeWrapper(prediction_space="experimental")
    assert structure_fingerprint(model) != structure_fingerprint(experimental)
    before = structure_fingerprint(model)
    model._runtime_cache = {"batch": 12}
    assert structure_fingerprint(model) == before


def test_parent_with_multiple_records_is_ambiguous(tmp_path):
    _write(tmp_path / "a")
    _write(tmp_path / "b")
    with pytest.raises(ValueError, match="multiple|ambiguous"):
        read_run_record(tmp_path)
    assert len(discover_runs(tmp_path)) == 2


def test_failed_overwrite_never_reads_mixed_record(tmp_path, monkeypatch):
    _write(tmp_path)
    original = pd.DataFrame.to_csv

    def interrupted(frame, *args, **kwargs):
        original(frame, *args, **kwargs)
        raise OSError("synthetic interrupted publication")

    monkeypatch.setattr(pd.DataFrame, "to_csv", interrupted)
    with pytest.raises(OSError, match="interrupted"):
        _write(tmp_path, "second", history=False)
    try:
        record = read_run_record(tmp_path)
    except ValueError:
        return  # An incomplete replacement must be rejected.
    assert record.run_id == "first"  # Or the previous complete record survives.
    assert record.candidates["run_id"].tolist() == ["first"]


def test_modified_artifact_is_rejected(tmp_path):
    _write(tmp_path)
    (tmp_path / "loss_history.csv").write_text("total_loss\n999\n")
    with pytest.raises(ValueError, match="incomplete|changed|checksum"):
        read_run_record(tmp_path)


def test_interruption_during_replacement_blocks_read_and_discovery(tmp_path, monkeypatch):
    from pathlib import Path

    _write(tmp_path)
    replace = Path.replace

    def interrupt_after_config(source, target):
        result = replace(source, target)
        if Path(target).name == "generation.yaml":
            with pytest.raises(ValueError, match="incomplete"):
                read_run_record(tmp_path)
            raise OSError("synthetic interruption after replacement")
        return result

    monkeypatch.setattr(Path, "replace", interrupt_after_config)
    with pytest.raises(OSError, match="interruption"):
        _write(tmp_path, "second")
    with pytest.raises(ValueError, match="incomplete"):
        read_run_record(tmp_path)
    assert discover_runs(tmp_path) == []


def test_existing_records_without_commit_remain_readable(tmp_path):
    _write(tmp_path)
    (tmp_path / "record_commit.json").unlink()
    assert read_run_record(tmp_path).run_id == "first"


@pytest.mark.parametrize("candidate_run_id", ["second", ""])
def test_legacy_mismatched_candidate_identity_is_rejected(tmp_path, candidate_run_id):
    _write(tmp_path)
    (tmp_path / "record_commit.json").unlink()
    (tmp_path / "candidates.csv").write_text(f"run_id,sequence\n{candidate_run_id},NA\n")
    with pytest.raises(ValueError, match="inconsistent"):
        read_run_record(tmp_path)


def test_replacement_without_history_drops_old_history(tmp_path):
    _write(tmp_path)
    _write(tmp_path, "second", history=False)
    record = read_run_record(tmp_path)
    assert record.run_id == "second"
    assert record.loss_history is None


def test_dataclass_credentials_are_redacted_without_changing_scientific_fields():
    from dataclasses import dataclass

    @dataclass
    class DownloadConfig:
        hf_token: str
        revision: str

    recorded = canonical_config({"download": DownloadConfig("synthetic-auth", "v1")})
    assert recorded["download"]["hf_token"] == "???"
    assert recorded["download"]["revision"] == "v1"
    assert OmegaConf.is_missing(OmegaConf.create(recorded)["download"], "hf_token")
