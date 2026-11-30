"""Real two-rank Gloo synchronisation of masked metrics when one rank saw only excluded rows.

The reductions under test are TorchMetrics' own: ``dist_reduce_fx="cat"`` list states must stay
shaped ``(0, C)`` on a rank that never saw a supervised row, or the gather fails against the other
rank's ``(B, C)`` entries. Each case launches fresh CPU ranks.
"""

from datetime import timedelta
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from regrex.training.metrics import (
    ConcordanceCorrelationCoefficient,
    MulticlassAUROCMetric,
    MulticlassAveragePrecisionMetric,
    MultilabelAUROCMetric,
    PearsonCorrAcrossBatchPerTarget,
    PearsonCorrPerSequencePerTarget,
)

pytestmark = [
    pytest.mark.slow,
    pytest.mark.skipif(
        not dist.is_available() or not dist.is_gloo_available(), reason="CPU Gloo distributed support is required"
    ),
]
_WORLD_SIZE = 2
_GROUP_TIMEOUT = 60
_CASES = [
    "per_sequence",
    "per_sequence_bf16",  # BF16 autocast: BF16 predictions, FP32 targets
    "across_batch",
    "across_batch_bf16",
    "ccc",
    "multiclass_auroc",
    "multiclass_ap",
    "multilabel_auroc",
]


def _build(case: str) -> torch.nn.Module:
    return {
        "per_sequence": PearsonCorrPerSequencePerTarget,
        "per_sequence_bf16": PearsonCorrPerSequencePerTarget,
        "across_batch_bf16": PearsonCorrAcrossBatchPerTarget,
        "across_batch": PearsonCorrAcrossBatchPerTarget,
        "ccc": ConcordanceCorrelationCoefficient,
        "multiclass_auroc": lambda: MulticlassAUROCMetric(num_classes=3),
        "multiclass_ap": lambda: MulticlassAveragePrecisionMetric(num_classes=3),
        "multilabel_auroc": lambda: MultilabelAUROCMetric(num_classes=3),
    }[case]()


def _supervised_batch(case: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The batch rank 0 sees; every row supervised."""
    g = torch.Generator().manual_seed(7)
    if case.startswith("per_sequence"):
        preds = torch.randn(4, 16, 2, generator=g)
        target = preds + 0.3 * torch.randn(4, 16, 2, generator=g)
    elif case in ("across_batch", "across_batch_bf16", "ccc"):
        preds = torch.randn(6, 1, 3, generator=g)
        target = preds + 0.3 * torch.randn(6, 1, 3, generator=g)
    elif case == "multilabel_auroc":
        preds = torch.randn(6, 1, 3, generator=g)
        target = torch.tensor([[1, 0, 0], [0, 1, 1], [1, 0, 0], [0, 1, 1], [1, 1, 0], [0, 0, 1]]).unsqueeze(1).float()
    else:
        preds = torch.randn(6, 1, 3, generator=g)
        target = torch.nn.functional.one_hot(torch.tensor([0, 1, 2, 0, 1, 2]), 3).unsqueeze(1).float()
    if case.endswith("_bf16"):
        preds = preds.to(torch.bfloat16)
    return preds, target, torch.ones_like(target, dtype=torch.bool)


def _excluded_batch(case: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The batch rank 1 sees; no row supervised, placeholder NaN targets."""
    preds, target, _ = _supervised_batch(case)
    return preds, torch.full_like(target, float("nan")), torch.zeros_like(target, dtype=torch.bool)


def _rank_worker(rank: int, init_file: str, out_dir: str, case: str) -> None:
    dist.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=_WORLD_SIZE,
        timeout=timedelta(seconds=_GROUP_TIMEOUT),
    )
    try:
        metric = _build(case)
        preds, target, mask = _supervised_batch(case) if rank == 0 else _excluded_batch(case)
        metric.update(preds, target, mask)
        value = metric.compute()  # TorchMetrics syncs the states across the group here
        torch.save(value, Path(out_dir) / f"rank{rank}.pt")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("case", _CASES)
def test_rank_with_only_excluded_rows_syncs_and_matches_the_supervised_rank(tmp_path, case):
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    mp.spawn(_rank_worker, args=(str(tmp_path / "init"), str(out_dir), case), nprocs=_WORLD_SIZE, join=True)
    values = [torch.load(out_dir / f"rank{rank}.pt") for rank in range(_WORLD_SIZE)]

    reference = _build(case)
    reference.update(*_supervised_batch(case))
    expected = reference.compute()
    for value in values:  # both ranks hold the synced value, equal to the supervised rows alone
        assert value.shape == expected.shape
        torch.testing.assert_close(torch.nan_to_num(value), torch.nan_to_num(expected))
