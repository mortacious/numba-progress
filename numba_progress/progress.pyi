from types import TracebackType
from typing import Any, TextIO, TypeVar

import numpy as np
from numba.core.types.abstract import Type
from numpy.typing import NDArray

def is_notebook() -> bool: ...

class ProgressBar:
    hook: NDArray[np.uint64]
    update_interval: float

    def __init__(
        self,
        file: TextIO | None = None,
        update_interval: float = 0.1,
        notebook: bool | None = None,
        dynamic_ncols: bool = True,
        *,
        total: float | None = None,
        **kwargs: Any,
    ) -> None: ...
    def close(self) -> None: ...
    @property
    def n(self) -> np.uint64: ...
    def set(self, n: int | np.integer[Any] = 0) -> None: ...
    def update(self, n: int | np.integer[Any] = 1) -> None: ...
    def __enter__(self: _ProgressBar) -> _ProgressBar: ...
    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None: ...

_ProgressBar = TypeVar("_ProgressBar", bound=ProgressBar)

class ProgressBarTypeImpl(Type):
    def __init__(self) -> None: ...

ProgressBarType: ProgressBarTypeImpl
