from typing import Any, TypeAlias, TypeVar

import numpy as np
from numpy.typing import NDArray

__all__ = ["atomic_add", "atomic_max", "atomic_min", "atomic_sub", "atomic_xchg"]

_Integer = TypeVar("_Integer", bound=np.integer[Any])
_Number = TypeVar("_Number", bound=np.integer[Any] | np.floating[Any])
_Index: TypeAlias = int | np.integer[Any]
_Value: TypeAlias = int | float | np.integer[Any] | np.floating[Any]

def atomic_add(ary: NDArray[_Number], i: _Index | tuple[_Index, ...], v: _Value) -> _Number: ...
def atomic_sub(ary: NDArray[_Number], i: _Index | tuple[_Index, ...], v: _Value) -> _Number: ...
def atomic_max(ary: NDArray[_Integer], i: _Index | tuple[_Index, ...], v: _Value) -> _Integer: ...
def atomic_min(ary: NDArray[_Integer], i: _Index | tuple[_Index, ...], v: _Value) -> _Integer: ...
def atomic_xchg(ary: NDArray[_Number], i: _Index | tuple[_Index, ...], v: _Value) -> _Number: ...
