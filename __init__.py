""" fplot — a fluent, immutable plotting builder for general and mathematical figures """
from __future__ import annotations

from typing import Any, Callable, Iterable, overload

from ._basic import Arrow, Heatmap, Hist, Line, Rule, Scatter, Text, Vector
from ._builder import Plot
from ._colors import PALETTE as palette
from ._equation import Equation
from ._level import Constraint, Contour, Feasible
from ._surface import Surface
from ._figure import Figure
# NOTE: not in __all__ -- `from fplot import *` would otherwise shadow the builtin help().
from ._help import help
from ._registry import Drawn, renders
from ._spec import Anim, Axes, Layer, Spec, Theme

__version__ = "0.1.0"


@overload
def plot(x: None = None, y: None = None) -> Plot: ...
@overload
def plot(x: Callable[..., Any], y: Any, **kw) -> Plot: ...
@overload
def plot(x: str | Iterable[str], **kw) -> Plot: ...
@overload
def plot(x: Any, y: Any = None, **kw) -> Plot: ...

def plot(x=None, y=None, **kw) -> Plot:
    r""" Start a chain: empty, a line through data, a function over a domain, or LaTeX

    plot()                         an empty canvas, for math layers
    plot(x, y) / plot(y)           a line through data
    plot(f, domain)                a function: f(x) over (lo, hi) as a curve, f(x, y)
                                   over ((x0, x1), (y0, y1)) as a heatmap; see Plot.fn
    plot(r"a &= b \\ &= c")         LaTeX, typeset as display math; see Plot.equation
    plot(["a = b", "c = d"])       one row per string
    """
    p = Plot()
    if x is None:
        return p
    if callable(x):
        return p.fn(x, y, **kw)
    if _is_text(x):
        if y is not None:
            raise TypeError("plot(equation) takes no second positional argument; pass delim= etc. by keyword")
        return p.equation(x, **kw)
    return p.line(x, y, **kw)


def _is_text(x: Any) -> bool:
    """ A str, or a non-empty list/tuple of them -- never plottable data """
    if isinstance(x, str):
        return True
    return isinstance(x, (list, tuple)) and len(x) > 0 and all(isinstance(e, str) for e in x)


def figure(*plots: Plot) -> Figure:
    """ Start a grid of subplots: figure(p1, p2) or figure().add(p1).add(p2) """
    f = Figure()
    for p in plots:
        f = f.add(p)
    return f


__all__ = [
    "plot", "Plot", "figure", "Figure", "Spec", "Layer", "Axes", "Theme", "Anim",
    "Line", "Scatter", "Hist", "Text", "Rule", "Heatmap", "Arrow", "Vector",
    "Contour", "Constraint", "Feasible", "Surface", "Equation",
    "palette", "renders", "Drawn", "__version__",
]
