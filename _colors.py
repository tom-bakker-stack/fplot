""" Automatic colours: distinct per layer, and visible against the colormap underneath

A constraint, feasible region, arrow or vector given no colour gets one here, at draw
time, when every layer of the plot is known. Each takes the next colour of a fixed
palette -- Okabe-Ito, the colour-blind-safe qualitative palette of Wong, "Points of
view: Color blindness", Nature Methods 8, 441 (2011) -- so stacked ones can be told
apart, by every reader. Over a heatmap, a contour map or domain
colouring, the palette is reordered first: colours too close to the colormap (blue
over viridis, vermillion over "Reds") move to the back, with black as the last resort.
"""
from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import numpy as np

from ._spec import Layer

# The Okabe-Ito palette, in its published order; exported as fplot.palette.
PALETTE: dict[str, str] = {
    "orange":     "#E69F00",
    "sky":        "#56B4E9",
    "green":      "#009E73",
    "yellow":     "#F0E442",
    "blue":       "#0072B2",
    "vermillion": "#D55E00",
    "purple":     "#CC79A7",
    "black":      "#000000",
}
_P = PALETTE
# Constraints take these in turn. Green is left out because it is .feasible()'s colour;
# yellow comes last because a thin yellow line all but vanishes on white.
COLORS = (_P["vermillion"], _P["blue"], _P["orange"], _P["purple"], _P["sky"], _P["yellow"])
FEASIBLE_COLOR = _P["green"]
# Arrows and vectors start from blue, and avoid the constraints' colours where they can,
# so an arrow never passes for a boundary.
ARROW_COLORS = (_P["blue"], _P["vermillion"], _P["orange"], _P["purple"], _P["sky"], _P["yellow"])
# Minimum CIELAB distance (Delta E 76) from every colour of the colormap underneath. ~30
# is where a 1.5pt line stops blending in: on viridis it rejects blue (14) and green (5)
# and keeps vermillion (69) and orange (35).
MIN_CONTRAST = 30.0
# Keywords by which an arrow's colour is already given.
_ARROW_COLOR_KW = frozenset({"color", "c", "fc", "ec", "facecolor", "edgecolor"})


def _lab(rgb: Any) -> np.ndarray:
    """ sRGB in [0, 1] (..., 3 or 4) -> CIELAB (..., 3), D65 white """
    c = np.asarray(rgb, dtype=float)[..., :3]
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = c @ M.T / np.array([0.95047, 1.0, 1.08883])
    d = 6.0 / 29.0
    f = np.where(xyz > d**3, np.cbrt(xyz), xyz / (3 * d * d) + 4.0 / 29.0)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]),
                     200 * (f[..., 1] - f[..., 2])], axis=-1)


def backdrop(layers: Sequence[Layer]) -> np.ndarray:
    """ The colours the plot's colormapped layers paint, as CIELAB rows (empty if none) """
    import matplotlib
    from matplotlib.colors import to_rgba_array
    from ._basic import Heatmap
    from ._level import Contour
    from .complexplane import DomainColor

    def cmap(c: Any) -> np.ndarray:
        cm = matplotlib.colormaps[c] if isinstance(c, str) else c
        return cm(np.linspace(0.0, 1.0, 64))

    out = []
    for L in layers:
        if isinstance(L, Heatmap):
            out.append(cmap(L.cmap))
        elif isinstance(L, Contour):
            out.append(to_rgba_array(L.colors) if L.colors is not None else cmap(L.cmap))
        elif isinstance(L, DomainColor):
            # Every hue, running to black at zeros and white at poles.
            out += [cmap("hsv"), to_rgba_array(["k", "w"])]
    return _lab(np.concatenate(out)) if out else np.empty((0, 3))


def _ranked(pool: Sequence[str], back: np.ndarray) -> list[str]:
    """ pool in its own order, the colours that blend into back moved behind, worst last """
    from matplotlib.colors import to_rgb
    if back.size == 0:
        return list(pool)
    score = {c: float(np.min(np.linalg.norm(back - _lab(to_rgb(c)), axis=1))) for c in pool}
    good = [c for c in pool if score[c] >= MIN_CONTRAST]
    return good + sorted((c for c in pool if c not in good), key=lambda c: -score[c])


def _auto_arrow(L: Layer) -> bool:
    from ._basic import Arrow
    return isinstance(L, Arrow) and not (_ARROW_COLOR_KW & set(L.kw))


def auto_colors(layers: Sequence[Layer]) -> tuple[Layer, ...]:
    """ The layers with every automatic colour made concrete

    The k-th constraint takes the k-th colour of COLORS, reordered against the
    backdrop; one with its own colour still takes its turn, so the next one doesn't
    repeat it. A feasible region keeps green unless that blends in, then takes the best
    colour no constraint is using. Arrows and vectors do the same from ARROW_COLORS,
    skipping the colours the regions ended up with while any are left.
    """
    from ._basic import Arrow
    from ._level import Constraint, Feasible, _Region
    if not any((isinstance(L, _Region) and L.color is None) or _auto_arrow(L) for L in layers):
        return tuple(layers)
    back = backdrop(layers)
    k = (_P["black"],) if back.size else ()

    pool = _ranked(COLORS + k, back)
    out, n = [], 0
    for L in layers:
        if isinstance(L, Constraint):
            if L.color is None:
                L = replace(L, color=pool[n % len(pool)])
            n += 1
        out.append(L)

    used = {L.color for L in out if isinstance(L, Constraint)}
    free = [c for c in _ranked((FEASIBLE_COLOR,) + COLORS, back) if c not in used]
    out = [replace(L, color=(free or [FEASIBLE_COLOR])[0])
           if isinstance(L, Feasible) and L.color is None else L for L in out]

    used = {L.color for L in out if isinstance(L, _Region)}
    ranked = _ranked(ARROW_COLORS + k, back)
    pool = [c for c in ranked if c not in used] or ranked
    n = 0
    for i, L in enumerate(out):
        if isinstance(L, Arrow):
            if _auto_arrow(L):
                out[i] = replace(L, kw={**L.kw, "color": pool[n % len(pool)]})
            n += 1
    return tuple(out)
