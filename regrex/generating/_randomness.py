"""Generation RNG boundaries established before providers, fill, or search run."""

import hashlib
import json
import random
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from typing import Any

import numpy as np
import torch

from regrex.data.inputs.sequences import SequenceProvider
from regrex.generating._record import canonical_config
from regrex.utils.global_state import preserved_global_state
from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


def _seed_streams(seed: int, *, include_cuda: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.random.default_generator.manual_seed(seed)
    if include_cuda:
        torch.cuda.manual_seed_all(seed)


def content_fingerprint(value: Any) -> str:
    """Digest scientific values using the record's canonical serialization."""
    return hashlib.sha256(json.dumps(canonical_config({"value": value}), sort_keys=True).encode()).hexdigest()


@contextmanager
def execution_randomness(seed: int | None, device: torch.device) -> Iterator[dict[str, Any]]:
    """Explicit seeds isolate a run; otherwise inherit and advance the caller's streams."""
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= np.iinfo(np.uint32).max
    ):
        message = "generation seed must be an integer in the NumPy uint32 seed range, or None."
        logger.error(message)
        raise ValueError(message)
    with preserved_global_state(include_cuda=device.type == "cuda") if seed is not None else nullcontext():
        if seed is not None:
            _seed_streams(seed, include_cuda=device.type == "cuda")
        state = {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
        }
        yield {"seed": seed, "initial_state": content_fingerprint(state)}


def stream_seed(randomness: Mapping[str, Any], label: str) -> int:
    """Derive a reproducible named substream without drawing from system entropy."""
    digest = hashlib.sha256(f"{randomness['initial_state']}:{label}".encode()).digest()
    return int.from_bytes(digest[:4], "big")


def provider_sequences(provider: SequenceProvider, randomness: Mapping[str, Any], label: str) -> torch.Tensor:
    """Keep a provider's internal reseeding from changing optimization randomness."""
    with preserved_global_state(include_cuda=False):
        _seed_streams(stream_seed(randomness, label))
        return provider.get_sequences(1)
