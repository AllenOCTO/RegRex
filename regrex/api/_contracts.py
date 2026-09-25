"""Private helpers for the contract-only Python API."""

import logging
from typing import NoReturn


class _Omitted:
    __slots__ = ()

    def __repr__(self) -> str:
        return "<omitted>"


_OMITTED = _Omitted()


def _unsupported(operation: str) -> NoReturn:
    message = f"{operation} is not implemented: the Python API is contract-only scaffolding."
    # setup_logger imports runtime dependencies, so use stdlib logging on this path.
    logging.getLogger(__name__).error(message)
    raise NotImplementedError(message)
