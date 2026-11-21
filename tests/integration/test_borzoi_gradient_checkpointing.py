"""Full-size Borzoi on a GPU: gradient checkpointing lowers peak training memory.

One bf16-autocast training step of a scratch Borzoi at the published 524,288 bp input runs
with and without ``use_checkpointing``. Peak CUDA memory and step time of each are recorded
as JUnit properties; checkpointing must lower the peak.
"""

import gc
import time
from collections.abc import Callable

import pytest
import torch

from regrex.models.borzoi import BORZOI_DEFAULT_INPUT_LENGTH, BorzoiWrapper
from regrex.utils.sequence_encoding import NUM_BASES

TRACKS = 4
pytestmark = [
    pytest.mark.slow,
    pytest.mark.heavy(
        "trains full-size Borzoi at 524,288 bp, with and without checkpointing: tens of GB of GPU memory"
    ),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="measures CUDA memory"),
]


def _peak_step(use_checkpointing: bool, tokens: torch.Tensor) -> tuple[int, float]:
    """Peak allocated bytes and seconds of one forward/backward/optimizer step after a warmup step."""
    torch.manual_seed(0)
    model = BorzoiWrapper(output_heads={"human": TRACKS}, use_checkpointing=use_checkpointing).cuda().train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    def step(model: BorzoiWrapper, optimizer: torch.optim.Optimizer) -> None:
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(tokens).float().mean()
        loss.backward()
        optimizer.step()

    step(model, optimizer)  # warmup: cuDNN algorithm selection, optimizer state
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    step(model, optimizer)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    del model, optimizer
    gc.collect()  # checkpointed blocks reference themselves through their forward override
    torch.cuda.empty_cache()
    return peak, seconds


def test_checkpointing_lowers_peak_training_memory(record_property: Callable[[str, object], None]) -> None:
    tokens = torch.randint(0, NUM_BASES, (1, BORZOI_DEFAULT_INPUT_LENGTH), device="cuda")
    plain_peak, plain_seconds = _peak_step(False, tokens)
    ckpt_peak, ckpt_seconds = _peak_step(True, tokens)
    for name, value in {
        "plain_peak_gib": plain_peak / 2**30,
        "checkpointed_peak_gib": ckpt_peak / 2**30,
        "plain_step_s": plain_seconds,
        "checkpointed_step_s": ckpt_seconds,
    }.items():
        record_property(name, round(value, 3))
    assert ckpt_peak < plain_peak, (ckpt_peak, plain_peak)
