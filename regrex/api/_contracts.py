"""Private helpers for the contract-only Python API."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from types import MappingProxyType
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


class _ReadOnlyMapping[K, V](Mapping[K, V]):
    """Shallow snapshot with standard pickle/deepcopy support, including asdict."""

    __slots__ = ("_data",)

    def __init__(self, values: Mapping[K, V]) -> None:
        self._data = MappingProxyType(dict(values))

    def __getitem__(self, key: K) -> V:
        return self._data[key]

    def __iter__(self) -> Iterator[K]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)

    def __reduce__(self) -> tuple[type[_ReadOnlyMapping[K, V]], tuple[dict[K, V]]]:
        return type(self), (dict(self._data),)
