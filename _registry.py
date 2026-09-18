""" Layer -> draw-function dispatch, so feature modules never share a file """
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from ._spec import Layer


@dataclass
class Drawn:
    """ Result of drawing one layer: artists, plus an optional per-frame update """
    artists : tuple[Any, ...]                  = ()
    update  : Callable[[float], Any] | None    = None   # called with eased t in [0,1]


_TABLE: dict[type, Callable[[Any, Any], Drawn]] = {}


def renders(layer_type: type):
    """ Decorator: register the draw fn for a layer type. Signature is (ax, layer) -> Drawn """
    def deco(fn):
        _TABLE[layer_type] = fn
        return fn
    return deco


def draw_fn(layer: Layer) -> Callable[[Any, Any], Drawn]:
    """ Resolve the draw fn for a layer, walking the MRO so subclasses inherit """
    for t in type(layer).__mro__:
        if t in _TABLE:
            return _TABLE[t]
    raise TypeError(
        f"no renderer registered for {type(layer).__name__}; "
        f"the module defining it must call @renders({type(layer).__name__})"
    )


def registered() -> tuple[str, ...]:
    """ Names of every registered layer type, for diagnostics """
    return tuple(sorted(t.__name__ for t in _TABLE))
