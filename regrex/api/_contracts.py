"""Private helpers for the contract-only Python API."""

from typing import NoReturn

from regrex.utils.logger import setup_logger

logger = setup_logger(__name__)


class _Omitted:
    __slots__ = ()

    def __repr__(self) -> str:
        return "<omitted>"

    def __bool__(self) -> bool:
        return False

    def __reduce__(self) -> str:
        return "_OMITTED"


_OMITTED = _Omitted()


def _unsupported(operation: str) -> NoReturn:
    message = f"{operation} is not implemented: the Python API is contract-only scaffolding."
    logger.error(message)
    raise NotImplementedError(message)
