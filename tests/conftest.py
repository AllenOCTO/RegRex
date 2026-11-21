"""Repository-wide pytest policy: heavy tests run only with an explicit ``--run-heavy``.

A ``heavy`` test builds a full-width model or downloads pretrained weights, so it needs
far more memory, disk or network than an ordinary runner has. Such tests are collected
normally, so ``-m`` selection still sees them, but without ``--run-heavy`` they are
skipped before any fixture runs. ``-m heavy`` alone therefore selects them without
running them. Resource requirements and commands are in
``docs/contributing/training-acceptance.md``.
"""

from collections.abc import Iterator

import pytest
import torch

pytest_plugins = ["pytester"]  # the policy's own tests run small inner pytest sessions

HEAVY_OPTION = "--run-heavy"
HEAVY_MARKER = "heavy"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        HEAVY_OPTION,
        action="store_true",
        default=False,
        help=f"run tests marked '{HEAVY_MARKER}' (full-width models, pretrained downloads); skipped by default",
    )


def pytest_report_header(config: pytest.Config) -> str:
    if config.getoption(HEAVY_OPTION):
        return f"heavy tests: enabled by {HEAVY_OPTION}"
    return f"heavy tests: skipped (pass {HEAVY_OPTION} to run them)"


def heavy_skip_reason(mark: pytest.Mark, item: pytest.Item) -> str:
    """The skip reason for ``item``'s ``heavy`` mark; the mark must say what resources it needs."""
    resources = mark.args[0] if mark.args else mark.kwargs.get("resources")
    if not isinstance(resources, str) or not resources:
        raise pytest.UsageError(
            f"{item.nodeid}: '@pytest.mark.{HEAVY_MARKER}' needs a resource description, "
            f"for example @pytest.mark.{HEAVY_MARKER}('~38 GB RAM')"
        )
    return f"{HEAVY_MARKER}: {resources}; pass {HEAVY_OPTION} to run"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Skip heavy items before setup unless ``--run-heavy`` was passed; ``-m heavy`` does not opt in."""
    run_heavy = config.getoption(HEAVY_OPTION)
    for item in items:
        mark = item.get_closest_marker(HEAVY_MARKER)
        if mark is None:
            continue
        reason = heavy_skip_reason(mark, item)  # validated even when heavy tests run
        if not run_heavy:
            item.add_marker(pytest.mark.skip(reason=reason))


@pytest.fixture(autouse=True)
def _restore_torch_threads() -> Iterator[None]:
    """Undo a test's change to torch's intra-op thread count.

    numba's parallel kernels (``regrex.utils.sequence_shuffle``) start an OpenMP pool sized to
    the CPU count, which raises ``torch.get_num_threads()`` for the rest of the process. A later
    test that compares in-process training with a fresh subprocess bit for bit then fails.
    """
    threads = torch.get_num_threads()
    yield
    if torch.get_num_threads() != threads:
        torch.set_num_threads(threads)
