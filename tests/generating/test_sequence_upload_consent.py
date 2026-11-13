"""Sequences reach W&B only with the run's explicit consent (#356).

Each check runs a real CPU design under a real W&B run in disabled mode, so every
reporting branch executes. Only the remote boundary is replaced: ``wandb.log``,
``wandb.Artifact`` and ``wandb.log_artifact`` record what they were handed, and
nothing is sent anywhere. The CLI-process checks at the end run ``regrex.generate``
in a fresh process with the real SDK in offline mode, which writes everything it
would sync to a local directory, so W&B's own capture (command line, console) is
inspected as well.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import wandb
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from regrex.generate import _upload_sequences, main
from regrex.generating._record import read_run_record, run_id_for
from regrex.generating._upload_consent import (
    SEQUENCE_ARTIFACT_NAME,
    WITHHELD_SEQUENCE_VALUE,
    checked_upload_sequences,
    sequence_upload_notice,
    wandb_capture_settings,
    wandb_run_config,
)
from tests.generating.test_record_release_contracts import _engine

CONF = Path(__file__).resolve().parents[2] / "conf"
#: A distinctive 16 bp start, so a leaked sequence is unmistakable in a payload.
START = "ACGTTGCAACGGTCAT"
#: The files the consented artifact carries, keyed as the run reports them in ``save_paths``.
_UPLOADED_KEYS = ("fasta", "record_candidates")


class _RecordingArtifact:
    """Stands in for ``wandb.Artifact``: keeps the files it was given.

    A class, not a function, because W&B itself checks ``isinstance(value, wandb.Artifact)``.
    """

    created: list[_RecordingArtifact] = []

    def __init__(self, name: str, type: str) -> None:
        self.name = name
        self.type = type
        self.files: list[str] = []
        _RecordingArtifact.created.append(self)

    def add_file(self, path: str, *args: Any, **kwargs: Any) -> None:
        self.files.append(path)


@pytest.fixture
def remote(monkeypatch, tmp_path):
    """A real, disabled W&B run whose outgoing payloads are recorded instead of sent."""
    monkeypatch.setenv("WANDB_MODE", "disabled")
    calls = SimpleNamespace(logged=[], artifacts=[], uploaded=[], init_configs=[])
    real_init = wandb.init

    def record_log(data: Any, *args: Any, **kwargs: Any) -> None:
        calls.logged.append(data)

    def record_upload(artifact: Any, *args: Any, **kwargs: Any) -> None:
        calls.uploaded.append(artifact)

    def recording_init(*args: Any, **kwargs: Any):
        calls.init_configs.append(kwargs.get("config"))
        # Forced here as well as through the environment: no test may create a cloud run.
        run = real_init(*args, **{**kwargs, "mode": "disabled", "dir": str(tmp_path)})
        # Starting a run rebinds the module-level calls to it, so record them again.
        wandb.log, wandb.log_artifact = record_log, record_upload
        return run

    monkeypatch.setattr(wandb, "init", recording_init)
    monkeypatch.setattr(_RecordingArtifact, "created", calls.artifacts)
    monkeypatch.setattr(wandb, "Artifact", _RecordingArtifact)
    # Registered before any run starts, so teardown restores W&B's own pre-run calls.
    monkeypatch.setattr(wandb, "log", record_log)
    monkeypatch.setattr(wandb, "log_artifact", record_upload)
    yield calls
    wandb.finish()


@pytest.fixture
def active(remote):
    """The recorded boundary with a run already started, as a Python caller would."""
    remote.run = wandb.init(project="t66-consent")
    return remote


def _strings(value: Any) -> list[str]:
    """Every string a logged payload carries, tables included."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, wandb.Table):
        return _strings(value.columns) + _strings(value.data)
    if isinstance(value, dict):
        return [text for key, item in value.items() for text in _strings(key) + _strings(item)]
    if isinstance(value, list | tuple):
        return [text for item in value for text in _strings(item)]
    return []


def _leaked(payloads: list[Any], sequences: set[str]) -> list[str]:
    return [text for text in _strings(payloads) if any(sequence in text for sequence in sequences)]


def _run_sequences(path: Path) -> set[str]:
    record = read_run_record(path)
    return {START, *record.candidates["sequence"].tolist()}


def _documented_files(save_paths: dict[str, Any]) -> list[str]:
    files: list[str] = []
    for key in _UPLOADED_KEYS:
        value = save_paths.get(key)
        files.extend(value if isinstance(value, list) else [value] if value else [])
    return files


def _design(path: Path, **engine_kwargs: Any) -> dict[str, Any]:
    """A real design that captures a trajectory and enough calls for evolution snapshots."""
    engine = _engine(path, start=START, seed=3, **engine_kwargs)
    engine.max_iter = 12
    engine.method_params["trajectory_interval"] = 4
    return engine.generate()


# --------------------------------------------------------------------------- #
# The reporting boundary of a real design
# --------------------------------------------------------------------------- #


def test_the_payload_scan_finds_a_sequence_in_a_table():
    """Positive control: the scan below would see a sequence logged in a table."""
    table = wandb.Table(columns=["Metric", "Value"], data=[["designed", START]])
    assert _leaked([{"design/summary": table}], {START}) == [START]


def test_a_default_run_uploads_no_sequence_and_still_reports(active, tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="regrex.generating"):
        results = _design(tmp_path / "run")

    assert active.artifacts == [] and active.uploaded == []
    # Ordinary reporting still reached W&B: per-iteration losses, tables, the run summary.
    keys = {key for payload in active.logged for key in payload}
    assert {"generation__total_loss", "generation_realtime__total_loss", "design/summary"} <= keys
    assert active.run.summary["design/design_length"] == len(START)
    # ...and the local files are all written, including the ones consent would upload.
    files = _documented_files(results["save_paths"])
    assert results["save_paths"]["evolution"] and results["save_paths"]["trajectory"]
    assert all(Path(path).is_file() for path in files)
    sequences = _run_sequences(tmp_path / "run")
    assert sequences != {START}, "the design changed nothing, so it could not test a leak"
    assert _leaked(active.logged, sequences) == []
    assert sequence_upload_notice(False) in caplog.text
    assert "Sequence files not uploaded to W&B" in caplog.text


def test_consent_uploads_exactly_the_documented_files(active, tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="regrex.generating"):
        results = _design(tmp_path / "run", upload_sequences=True)

    [artifact] = active.uploaded
    assert active.artifacts == [artifact]
    assert (artifact.name, artifact.type) == (SEQUENCE_ARTIFACT_NAME, "sequences")
    expected = _documented_files(results["save_paths"])
    assert sorted(artifact.files) == sorted(expected)
    assert {Path(path).name for path in artifact.files} == {"sequences.fasta", "candidates.csv"}
    # Per-candidate files, snapshots and the trajectory were written but stay local.
    for key in ("original", "designed", "evolution", "trajectory"):
        value = results["save_paths"][key]
        assert value, f"the design wrote no {key} file, so it cannot show it stays local"
        assert not set(value if isinstance(value, list) else [value]) & set(artifact.files)
    fasta = Path(results["save_paths"]["fasta"]).read_text()
    assert all(sequence in fasta for sequence in _run_sequences(tmp_path / "run"))
    assert sequence_upload_notice(True) in caplog.text


def test_upload_selection_does_not_change_the_design_or_its_identity(active, tmp_path):
    """Consent only decides what leaves the machine: same draw, same ids, same files."""
    records = {}
    for consent in (False, True):
        # A CLI-shaped config, so the consent is inside what the identity digests.
        config = {"seed": 3, "logger": {"project": "p", "name": "n", "upload_sequences": consent}}
        results = _design(tmp_path / str(consent), config=config, upload_sequences=consent)
        records[consent] = (results, read_run_record(tmp_path / str(consent)))

    (without, record_without), (with_, record_with) = records[False], records[True]
    torch.testing.assert_close(without["designed_sequences"], with_["designed_sequences"])
    torch.testing.assert_close(without["designed_predictions"], with_["designed_predictions"])
    assert list(without["candidate_order"]) == list(with_["candidate_order"])
    assert record_without.run_id == record_with.run_id
    assert record_without.candidates["candidate_id"].tolist() == record_with.candidates["candidate_id"].tolist()
    assert record_without.candidates["sequence"].tolist() == record_with.candidates["sequence"].tolist()
    # The consent itself is kept as provenance.
    assert record_with.config["logger"]["upload_sequences"] is True
    assert record_without.config["logger"]["upload_sequences"] is False


def test_consent_without_an_active_run_uploads_nothing_and_says_so(remote, tmp_path, caplog):
    assert wandb.run is None
    with caplog.at_level(logging.WARNING, logger="regrex.generating"):
        _design(tmp_path / "run", upload_sequences=True)
    assert remote.logged == [] and remote.artifacts == [] and remote.uploaded == []
    assert "upload_sequences is true but no W&B run is active" in caplog.text


@pytest.mark.parametrize("value", ["false", "true", 1, 0, None])
def test_consent_must_be_a_real_bool(value, tmp_path):
    with pytest.raises(TypeError, match="upload_sequences must be true or false"):
        _engine(tmp_path, upload_sequences=value)


# --------------------------------------------------------------------------- #
# Run identity
# --------------------------------------------------------------------------- #


def test_consent_is_not_part_of_the_run_identity():
    """Adding the key, or toggling it, keeps the id of every existing configuration."""
    before = run_id_for({"seed": 0, "logger": {"project": "p", "name": "n"}})
    for consent in (False, True):
        assert run_id_for({"seed": 0, "logger": {"project": "p", "name": "n", "upload_sequences": consent}}) == before
    assert run_id_for({"seed": 1, "logger": {"project": "p", "name": "n"}}) != before


# --------------------------------------------------------------------------- #
# The W&B run config
# --------------------------------------------------------------------------- #


def test_inline_sequences_are_withheld_from_the_wandb_config_without_consent():
    config = {
        "seed": 0,
        "data": {"_target_": "regrex.data.inputs.sequences.YamlSequenceProvider", "sequences": [START]},
        "generator": {
            "initialization_sequence_provider": {
                "seq_data": {"integer_encoded": {"_target_": "torch.tensor", "data": [[0, 1, 2, 3]]}},
                "content_mask": {"_target_": "torch.tensor", "data": [[True, True, True, True]]},
            },
            "max_iter": 4,
        },
        "region": {"genome_path": "/data/hg38.fa", "regions": [{"chrom": "chr1", "start": 1, "end": 17}]},
        "absent": {"sequences": None},
    }
    sent = wandb_run_config(config, upload_sequences=False)

    assert sent["data"]["sequences"] == WITHHELD_SEQUENCE_VALUE
    init = sent["generator"]["initialization_sequence_provider"]
    assert init["seq_data"]["integer_encoded"] == WITHHELD_SEQUENCE_VALUE
    # Masks, settings, paths and coordinates say where sequences come from, not what they are.
    assert init["content_mask"] == config["generator"]["initialization_sequence_provider"]["content_mask"]
    assert sent["generator"]["max_iter"] == 4 and sent["region"] == config["region"]
    assert sent["absent"] == {"sequences": None}
    assert START not in str(sent)
    # The caller's config is untouched; consent sends it as composed.
    assert config["data"]["sequences"] == [START]
    assert wandb_run_config(config, upload_sequences=True) == config


@pytest.mark.parametrize(
    ("target", "args"),
    [
        ("regrex.data.inputs.sequences.YamlSequenceProvider", [[START]]),
        ("regrex.data.inputs.sequence_data.SequenceData", [[START], len(START)]),
        ("regrex.data.inputs.sequence_data.SequenceData.from_model", [[START], {"model": "oracle"}]),
        (
            "regrex.data.inputs.sequence_data.SequenceData.from_integer_encoded",
            [{"_target_": "torch.tensor", "_args_": [[[0, 1, 2, 3]]]}, 4],
        ),
        (
            "regrex.data.inputs.sequence_data.SequenceData.from_integer_encoded_with_model",
            [{"_target_": "torch.tensor", "_args_": [[[0, 1, 2, 3]]]}, {"model": "oracle"}],
        ),
    ],
)
def test_positional_sequences_are_withheld_in_nested_configs(target, args):
    config = {
        "providers": [{"_target_": target, "_args_": args}],
        "file": {"_target_": "regrex.data.inputs.sequences.FileSequenceProvider", "_args_": ["/data/start.fa"]},
        "random": {"_target_": "regrex.data.inputs.sequences.RandomSequenceProvider", "_args_": [16, 3]},
    }

    sent = wandb_run_config(config, upload_sequences=False)

    assert sent["providers"][0]["_args_"] == [WITHHELD_SEQUENCE_VALUE, *args[1:]]
    assert sent["providers"][0]["_target_"] == target
    assert sent["file"] == config["file"] and sent["random"] == config["random"]
    assert config["providers"][0]["_args_"] == args
    assert args[0] != WITHHELD_SEQUENCE_VALUE
    assert wandb_run_config(config, upload_sequences=True) == config


@pytest.mark.parametrize("value", ["false", 1, None])
def test_the_wandb_config_needs_a_real_consent(value):
    with pytest.raises(TypeError):
        wandb_run_config({}, upload_sequences=value)
    with pytest.raises(TypeError):
        checked_upload_sequences(value)


# --------------------------------------------------------------------------- #
# Command-line composition and the CLI run
# --------------------------------------------------------------------------- #


def _compose(overrides: list[str]):
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        return compose(config_name="config_generate", overrides=overrides)


def test_the_shipped_config_composes_without_consent():
    assert _compose([]).logger.upload_sequences is False
    assert _upload_sequences(_compose([])) is False
    assert _upload_sequences(_compose(["logger.upload_sequences=true"])) is True


def test_a_malformed_cli_consent_is_refused_before_wandb_starts():
    with pytest.raises(TypeError, match="upload_sequences must be true or false"):
        _upload_sequences(_compose(["logger.upload_sequences=yes"]))


def test_consent_in_the_generator_is_refused_rather_than_overridden():
    with pytest.raises(ValueError, match="logger.upload_sequences"):
        _upload_sequences(_compose(["+generator.upload_sequences=true"]))


@pytest.mark.parametrize(
    "config",
    [
        {"logger": {"project": "p", "name": "n"}, "generator": {}},  # written before the field
        {"logger": None, "generator": {}},  # an exported replay job
        {"generator": {}},
    ],
)
def test_a_config_without_the_field_means_no_consent(config):
    assert _upload_sequences(OmegaConf.create(config)) is False


def _cli_config(tmp_path: Path, *, upload_sequences: bool) -> Any:
    return OmegaConf.create(
        {
            "seed": 3,
            "name": "t66",
            "logger": {"project": "t66-consent", "name": "t66", "upload_sequences": upload_sequences},
            "model": {"_target_": "tests.generating.test_record_release_contracts.TinyOracle"},
            "data": {"_target_": "regrex.data.inputs.sequences.YamlSequenceProvider", "sequences": [START]},
            "generator": {
                "_target_": "regrex.generating.generator.SequenceGenerator",
                "device": "cpu",
                "max_iter": 4,
                "target_configs": {"tracks": [2], "signals": [1.0]},
                "method_params": {"batch_size": 4, "lr": 1.0, "verbose": False},
                "output_path": str(tmp_path / "run"),
            },
        }
    )


@pytest.mark.parametrize("consent", [False, True])
@pytest.mark.parametrize("positional", [False, True])
def test_a_cli_run_sends_sequences_only_with_consent(remote, tmp_path, consent, positional):
    config = _cli_config(tmp_path, upload_sequences=consent)
    if positional:
        config.data["_args_"] = [config.data.pop("sequences")]
    main.__wrapped__(config)

    [sent] = remote.init_configs
    inline = sent["data"]["_args_"][0] if positional else sent["data"]["sequences"]
    assert inline == ([START] if consent else WITHHELD_SEQUENCE_VALUE)
    assert sent["logger"]["upload_sequences"] is consent
    assert [artifact.name for artifact in remote.uploaded] == ([SEQUENCE_ARTIFACT_NAME] if consent else [])
    assert any("design/summary" in payload for payload in remote.logged)
    if not consent:
        assert _leaked(remote.logged, _run_sequences(tmp_path / "run")) == []
    # The local record keeps the full config and the consent as provenance.
    recorded = yaml.safe_load((tmp_path / "run" / "generation.yaml").read_text())
    assert recorded["config"]["data"] == OmegaConf.to_container(config.data)
    assert recorded["config"]["logger"]["upload_sequences"] is consent


def test_without_consent_wandb_captures_no_metadata_or_console():
    assert wandb_capture_settings(True) == {}
    withheld = wandb_capture_settings(False)
    assert withheld == {"x_disable_meta": True, "console": "off"}
    # The installed SDK still accepts these fields; a rename would fail here, not silently.
    settings = wandb.Settings(**withheld)
    assert (settings.x_disable_meta, settings.console) == (True, "off")
    with pytest.raises(TypeError, match="upload_sequences must be true or false"):
        wandb_capture_settings("false")  # type: ignore[arg-type]


#: An invalid start, which the sequence provider quotes in its error.
INVALID = "ACGTTGCAXCGGTCAT"


def _cli_process(
    tmp_path: Path, sequence: str, *, consent: bool, positional: bool = False
) -> tuple[subprocess.CompletedProcess[str], Path]:
    """Run ``python -m regrex.generate`` in a fresh process, with *sequence* as a command-line override.

    W&B runs for real in offline mode: it writes everything it would sync under
    ``WANDB_DIR`` and sends nothing. A fresh process gives it the real argv and
    console, as on the command line, and its own once-per-process W&B setup.
    """
    job = tmp_path / "jobs" / "job.yaml"
    job.parent.mkdir()
    config = OmegaConf.to_container(_cli_config(tmp_path, upload_sequences=False))
    config["data"]["sequences"] = ["N" * len(START)]  # replaced on the command line
    if positional:
        config["data"]["_args_"] = [config["data"].pop("sequences")]
    job.write_text(yaml.safe_dump(config))
    directory = tmp_path / "wandb"
    directory.mkdir()
    # No inherited W&B settings or credentials; run from tmp_path so no .env is read.
    env = {key: value for key, value in os.environ.items() if not key.startswith("WANDB_")}
    pythonpath = os.pathsep.join(filter(None, [str(CONF.parent), env.get("PYTHONPATH")]))
    env |= {
        "WANDB_MODE": "offline",
        "WANDB_DIR": str(directory),
        "WANDB_SILENT": "true",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": pythonpath,
    }
    command = [
        sys.executable,
        "-m",
        "regrex.generate",
        f"--config-dir={job.parent}",
        f"--config-name={job.stem}",
        f"data._args_=[[{sequence}]]" if positional else f"data.sequences=[{sequence}]",
        f"logger.upload_sequences={str(consent).lower()}",
        f"hydra.run.dir={tmp_path / 'hydra'}",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False, cwd=tmp_path, env=env)
    return completed, directory


def _captured(directory: Path, text: str) -> list[str]:
    """Files under the offline W&B directory, including its binary run stream, that hold *text*."""
    return sorted(
        str(path.relative_to(directory))
        for path in directory.rglob("*")
        if path.is_file() and text.encode() in path.read_bytes()
    )


@pytest.mark.parametrize("consent", [False, True])
@pytest.mark.parametrize("positional", [False, True])
def test_a_cli_process_gives_wandb_an_inline_sequence_only_with_consent(tmp_path, consent, positional):
    completed, directory = _cli_process(tmp_path, START, consent=consent, positional=positional)
    assert completed.returncode == 0, completed.stderr[-3000:]
    assert _captured(directory, "design/summary"), "the run reported nothing to W&B"
    if consent:
        # Positive control: W&B's metadata holds the override as typed, not just the config.
        override = f"data._args_=[[{START}]]" if positional else f"data.sequences=[{START}]"
        assert _captured(directory, override)
    else:
        assert _captured(directory, START) == []
        assert _captured(directory, WITHHELD_SEQUENCE_VALUE)


@pytest.mark.parametrize("consent", [False, True])
def test_a_cli_process_gives_wandb_an_error_quoting_invalid_input_only_with_consent(tmp_path, consent):
    completed, directory = _cli_process(tmp_path, INVALID, consent=consent)
    quoted = f"Invalid DNA sequence at index 0: {INVALID}"
    assert completed.returncode != 0
    assert quoted in completed.stdout + completed.stderr
    if consent:
        # Positive control: W&B's console capture holds the error.
        assert _captured(directory, quoted)
    else:
        assert _captured(directory, INVALID) == []
        assert _captured(directory, WITHHELD_SEQUENCE_VALUE), "this run's stream was not written"
