"""``Generation`` uploads sequences to W&B only with this run's consent (#356).

The oracle is a real tiny dilated CNN and the W&B run is real but disabled; only
the remote calls are recorded (see ``tests/generating/test_sequence_upload_consent``).
"""

from __future__ import annotations

import pytest
import yaml
from hydra import compose, initialize_config_dir

from regrex.experiments import Generation
from regrex.generate import _upload_sequences
from regrex.generating._upload_consent import SEQUENCE_ARTIFACT_NAME, WITHHELD_SEQUENCE_VALUE, wandb_run_config
from tests.experiments.test_generation import _generation, oracle, saved_oracle, start  # noqa: F401
from tests.generating.test_sequence_upload_consent import CONF, active, remote  # noqa: F401

#: The method settings ``_generation`` uses, with a learning rate that makes real edits.
_METHOD = {"batch_size": 2, "input_loss": "l1", "output_loss": "poisson", "verbose": False}


def test_a_python_run_uploads_sequences_only_with_consent(active, oracle, start, tmp_path):  # noqa: F811
    budget = {"max_iter": 40, "method_params": {**_METHOD, "lr": 0.5}}
    default = _generation(oracle, start, tmp_path, seed=7, output_dir=tmp_path / "default", **budget)
    assert default.preview().upload_sequences is False
    without = default.run()
    assert active.uploaded == [] and active.artifacts == []
    assert any("design/summary" in payload for payload in active.logged)

    consenting = _generation(
        oracle, start, tmp_path, seed=7, output_dir=tmp_path / "consent", upload_sequences=True, **budget
    )
    assert consenting.preview().upload_sequences is True
    with_ = consenting.run()
    [artifact] = active.uploaded
    assert artifact.name == SEQUENCE_ARTIFACT_NAME
    assert {"original_sequence.txt", "sequences.fasta"} <= {path.rsplit("/", 1)[-1] for path in artifact.files}

    # Consent changes what leaves the machine, not the design or its identity.
    assert without.run_id == with_.run_id
    assert without.candidates["candidate_id"].tolist() == with_.candidates["candidate_id"].tolist()
    assert without.candidates["sequence"].tolist() == with_.candidates["sequence"].tolist()
    assert (without.candidates["sequence"] != "ACGT" * 16).any(), "the design changed nothing"
    assert with_.config["upload_sequences"] is True and without.config["upload_sequences"] is False


@pytest.mark.parametrize("value", ["yes", 1, None])
def test_python_consent_must_be_a_real_bool(oracle, start, tmp_path, value):  # noqa: F811
    with pytest.raises(TypeError, match="upload_sequences must be true or false"):
        _generation(oracle, start, tmp_path, upload_sequences=value)


def test_a_replay_never_inherits_consent(saved_oracle, start, tmp_path):  # noqa: F811
    original = _generation(saved_oracle, start, tmp_path, seed=7, upload_sequences=True)
    job = original.to_yaml(tmp_path / "jobs" / "design.yaml")
    exported = yaml.safe_load(job.read_text())
    assert exported["logger"] is None
    assert "upload_sequences" not in job.read_text()

    assert Generation.from_yaml(job, model=saved_oracle, sequences=start).preview().upload_sequences is False
    restated = Generation.from_yaml(job, model=saved_oracle, sequences=start, upload_sequences=True)
    assert restated.preview().upload_sequences is True

    # A recorded consenting run replays without consent too.
    result = original.run()
    recorded = Generation.from_yaml(result.run_dir / "generation.yaml", model=saved_oracle, sequences=start)
    assert recorded.preview().upload_sequences is False


def test_a_cli_replay_withholds_its_inline_sequence_unless_asked_again(saved_oracle, start, tmp_path):  # noqa: F811
    job = _generation(saved_oracle, start, tmp_path, seed=7).to_yaml(tmp_path / "jobs" / "design.yaml")

    def composed(overrides: list[str]):
        # As `regrex/generate.py --config-dir jobs --config-name design` composes it.
        with initialize_config_dir(config_dir=str(job.parent), version_base=None):
            return compose(config_name=job.stem, overrides=[f"hydra.searchpath=[file://{CONF}]", *overrides])

    assert _upload_sequences(composed([])) is False
    logging_again = composed(["logger={project: p, name: n}"])
    assert _upload_sequences(logging_again) is False
    consenting = composed(["logger={project: p, name: n, upload_sequences: true}"])
    assert _upload_sequences(consenting) is True

    # The replay job carries the start as integer_encoded data: that is what W&B must not get.
    document = yaml.safe_load(job.read_text())
    inline = document["data"]["seq_data"]["integer_encoded"]
    sent = wandb_run_config(document, upload_sequences=False)
    assert sent["data"]["seq_data"]["integer_encoded"] == WITHHELD_SEQUENCE_VALUE
    assert wandb_run_config(document, upload_sequences=True)["data"]["seq_data"]["integer_encoded"] == inline
