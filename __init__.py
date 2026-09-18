""" fplot — a fluent, immutable plotting builder for general and mathematical figures """
from __future__ import annotations

from ._basic import Arrow, Heatmap, Line, Rule, Scatter, Text, Vector
from ._builder import Plot
from ._registry import Drawn, renders
from ._spec import Anim, Axes, Layer, Spec, Theme

__version__ = "0.1.0"


def plot(x=None, y=None, **kw) -> Plot:
    """ Start a chain. plot() alone gives an empty canvas for math layers """
    p = Plot()
    if x is None:
        return p
    return p.line(x, y, **kw)


__all__ = [
    "plot", "Plot", "Spec", "Layer", "Axes", "Theme", "Anim",
    "Line", "Scatter", "Text", "Rule", "Heatmap", "Arrow", "Vector",
    "renders", "Drawn", "__version__",
]
