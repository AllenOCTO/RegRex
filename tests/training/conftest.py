"""Shared fixtures for training tests."""

import pytest
from lightning.pytorch.loggers import WandbLogger


class _ExperimentSpy:
    def __init__(self) -> None:
        self.logged: list[dict] = []

    def log(self, payload: dict) -> None:
        self.logged.append(payload)


class _WandbLoggerSpy(WandbLogger):
    """``WandbLogger`` whose experiment records payloads instead of starting a W&B run."""

    def __init__(self) -> None:
        super().__init__(offline=True)
        self.spy = _ExperimentSpy()

    @property
    def experiment(self) -> _ExperimentSpy:  # type: ignore[override]
        return self.spy


@pytest.fixture
def wandb_logger_spy() -> _WandbLoggerSpy:
    """A ``WandbLogger`` that records ``experiment.log`` payloads in ``.spy.logged``."""
    return _WandbLoggerSpy()
