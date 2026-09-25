"""Private helpers for the contract-only Python API."""

from typing import NoReturn


class _Omitted:
    __slots__ = ()

    def __repr__(self) -> str:
        return "<omitted>"


_OMITTED = _Omitted()


def _unsupported(operation: str) -> NoReturn:
    # Importing the public contracts must not load the runtime dependencies.
    from regrex.utils.logger import setup_logger

    message = f"{operation} is not implemented: the Python API is contract-only scaffolding (P01)."
    setup_logger(__name__).error(message)
    raise NotImplementedError(message)
