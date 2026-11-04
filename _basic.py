""" General-purpose data layers and their renderers """
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping

import numpy as np

from ._registry import Drawn, renders
from ._spec import Layer

# NOTE: eq=False throughout. The dataclass __eq__ would compare ndarray fields
# elementwise and raise on the ambiguous truth value; identity equality is correct here.


@dataclass(frozen=True, eq=False)
class Line(Layer):
    """ Polyline through (x, y), or (x, y, zs) on 3-D axes """
    x  : np.ndarray        = field(default_factory=lambda: np.empty(0))
    y  : np.ndarray        = field(default_factory=lambda: np.empty(0))
    # The third coordinate is `zs`, not `z`: Layer.z is the zorder, on every layer.
    zs : np.ndarray | None = None
    kw : Mapping[str, Any] = field(default_factory=dict)

    def projection(self) -> str:
        return "2d" if self.zs is None else "3d"


@dataclass(frozen=True, eq=False)
class Scatter(Layer):
    """ Point cloud at (x, y), or (x, y, zs) on 3-D axes """
    x  : np.ndarray        = field(default_factory=lambda: np.empty(0))
    y  : np.ndarray        = field(default_factory=lambda: np.empty(0))
    # The third coordinate is `zs`, not `z`: Layer.z is the zorder, on every layer.
    zs : np.ndarray | None = None
    kw : Mapping[str, Any] = field(default_factory=dict)

    def projection(self) -> str:
        return "2d" if self.zs is None else "3d"


@dataclass(frozen=True, eq=False)
class Hist(Layer):
    """ Binned frequency of one sample """
    values      : np.ndarray                  = field(default_factory=lambda: np.empty(0))
    bins        : int | str | np.ndarray      = 10   # count, numpy strategy name, or explicit edges
    range       : tuple[float, float] | None  = None
    weights     : np.ndarray | None           = None
    density     : bool                        = False
    cumulative  : bool                        = False
    orientation : str                         = "vertical"
    histtype    : str                         = "bar"
    kw          : Mapping[str, Any]           = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Text(Layer):
    """ Annotation anchored in data coordinates; zs places it in 3-D """
    x  : float             = 0.0
    y  : float             = 0.0
    s  : str               = ""
    zs : float | None      = None
    kw : Mapping[str, Any] = field(default_factory=dict)

    def projection(self) -> str:
        return "2d" if self.zs is None else "3d"


@dataclass(frozen=True, eq=False)
class Rule(Layer):
    """ Full-span horizontal or vertical reference line """
    value : float            = 0.0
    axis  : str              = "x"   # "x" -> vertical rule, "y" -> horizontal rule
    kw    : Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Heatmap(Layer):
    """ Scalar field on a regular grid: unit cells, an extent, or your own x and y """
    values     : np.ndarray        = field(default_factory=lambda: np.empty((0, 0)))
    x          : np.ndarray | None = None   # cell-centre x-coordinates, len(values.shape[1])
    y          : np.ndarray | None = None   # cell-centre y-coordinates, len(values.shape[0])
    extent     : tuple[float, float, float, float] | None = None   # left, right, bottom, top
    cmap       : str               = "viridis"
    vmin       : float | None      = None
    vmax       : float | None      = None
    origin     : str               = "lower"   # y-up, the mathematical default; "upper" = matrix style
    colorbar   : bool              = True
    cbar_label : str | None        = None
    annotate   : str | None        = None     # format spec, e.g. ".2f", writing each cell
    kw         : Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Arrow(Layer):
    """ Arrow from the tail (x0, y0) to the tip (x, y) """
    x0    : float              = 0.0
    y0    : float              = 0.0
    x     : float              = 0.0
    y     : float              = 0.0
    label : str | None         = None
    grow  : bool               = False   # animate the tip out along the shaft
    head  : float              = 14.0
    width : float              = 1.8
    kw    : Mapping[str, Any]  = field(default_factory=dict)

    def label_xy(self) -> tuple[float, float]:
        """ Where the label sits: the midpoint of the shaft """
        return 0.5 * (self.x0 + self.x), 0.5 * (self.y0 + self.y)

    def label_side(self) -> tuple[float, float] | None:
        """ Unit normal to the shaft that the label is pushed along, or None to sit on the anchor

        The upper side (the right one for a vertical shaft), so the shaft never crosses
        the text.
        """
        dx, dy = self.x - self.x0, self.y - self.y0
        n = float(np.hypot(dx, dy))
        if n == 0.0:
            return None
        nx, ny = -dy / n, dx / n
        if ny < 0 or (ny == 0 and nx < 0):
            nx, ny = -nx, -ny
        return float(nx), float(ny)


@dataclass(frozen=True, eq=False)
class Vector(Arrow):
    """ An arrow whose tail is pinned to the origin """
    # The inheritance is load-bearing twice over: the registry walks the MRO, so Vector
    # needs no renderer of its own, and isinstance(v, Arrow) holds. What it overrides is
    # the tail (fixed at 0) and where the label goes -- naming a vector reads at its tip,
    # not halfway down the shaft.
    x0 : float = 0.0
    y0 : float = 0.0

    def __post_init__(self) -> None:
        if self.x0 or self.y0:
            raise ValueError(
                f"a Vector is anchored at the origin, but got a tail at "
                f"({self.x0}, {self.y0}) -- use Arrow for a free tail"
            )

    def label_xy(self) -> tuple[float, float]:
        """ Just past the tip, so the label reads as naming the vector """
        return self.x * 1.08, self.y * 1.08

    def label_side(self) -> None:
        """ Past the tip already clears the shaft """
        return None


def kwz(L: Layer, *, dz: int = 0, **defaults: Any) -> dict[str, Any]:
    """ Merge defaults, zorder and user kw into one dict, letting user kw win """
    # NOTE: zorder MUST go through the merge. Passing it as an explicit keyword next to
    # **L.kw raises TypeError the moment a caller supplies zorder= themselves, and every
    # layer forwards arbitrary kw to matplotlib, so that is an ordinary thing to do.
    return {**defaults, "zorder": L.z + dz, **dict(getattr(L, "kw", {}))}


@renders(Line)
def _draw_line(ax, L: Line) -> Drawn:
    xyz = (L.x, L.y) if L.zs is None else (L.x, L.y, L.zs)
    return Drawn(artists=tuple(ax.plot(*xyz, **kwz(L))))


@renders(Scatter)
def _draw_scatter(ax, L: Scatter) -> Drawn:
    if L.zs is None:
        return Drawn(artists=(ax.scatter(L.x, L.y, **kwz(L)),))
    # depthshade fades points by their distance from the camera, which on a path of
    # iterates reads as the later points mattering less; keep every marker its colour.
    return Drawn(artists=(ax.scatter(L.x, L.y, L.zs, **kwz(L, depthshade=False)),))


@renders(Hist)
def _draw_hist(ax, L: Hist) -> Drawn:
    # NOTE: no warp. A histogram is a statistical summary, not a shape in the plane, so
    # pushing its bars through an active .transform() would be meaningless -- same reason
    # Heatmap ignores it.
    _, _, patches = ax.hist(
        L.values,
        **kwz(L, bins=L.bins, range=L.range, weights=L.weights, density=L.density,
              cumulative=L.cumulative, orientation=L.orientation, histtype=L.histtype),
    )
    # histtype="bar" hands back a BarContainer, "step"/"stepfilled" a silent_list of
    # Polygon; both iterate straight to the artists the animation layer wants.
    return Drawn(artists=tuple(patches))


@renders(Text)
def _draw_text(ax, L: Text) -> Drawn:
    xyz = (L.x, L.y) if L.zs is None else (L.x, L.y, L.zs)
    return Drawn(artists=(ax.text(*xyz, L.s, **kwz(L)),))


@renders(Rule)
def _draw_rule(ax, L: Rule) -> Drawn:
    fn = ax.axvline if L.axis == "x" else ax.axhline
    return Drawn(artists=(fn(L.value, **kwz(L)),))


def _cell_centers(L: Heatmap) -> tuple[np.ndarray, np.ndarray]:
    """ Data coordinates of each cell centre, honouring x/y, extent and origin """
    if L.x is not None:
        # The layer stores coordinates already normalised to ascending order, so the
        # stored values ARE the cell centres, no matter what order the caller gave them.
        return L.x, L.y
    ny, nx = L.values.shape
    if L.extent is None:
        # imshow's default extent centres cell (i,j) on (j,i) for either origin.
        return np.arange(nx, dtype=float), np.arange(ny, dtype=float)
    x0, x1, y0, y1 = L.extent
    xs = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    # origin="upper" puts row 0 at the TOP of the extent, so walk y downwards.
    a, b = (y1, y0) if L.origin == "upper" else (y0, y1)
    ys = a + (np.arange(ny) + 0.5) * (b - a) / ny
    return xs, ys


def _edges(c: np.ndarray) -> np.ndarray:
    """ Cell edges from centres: midpoints between neighbours, a half-gap at each end """
    n = c.size
    e = np.empty(n + 1, dtype=float)
    if n == 1:
        e[0], e[1] = c[0] - 0.5, c[0] + 0.5
    else:
        e[1:-1] = 0.5 * (c[1:] + c[:-1])
        e[0]    = c[0] - 0.5 * (c[1] - c[0])
        e[-1]   = c[-1] + 0.5 * (c[-1] - c[-2])
    return e


def _cell_labels(ax, L: Heatmap, im: Any) -> list[Any]:
    """ One text per cell, flipped light-on-dark so it stays legible """
    xs, ys = _cell_centers(L)
    n = np.ma.filled(im.norm(L.values), np.nan)
    out = []
    for i, yi in enumerate(ys):
        for j, xj in enumerate(xs):
            v = L.values[i, j]
            if not np.isfinite(v):
                continue
            shade = "white" if (np.isfinite(n[i, j]) and n[i, j] < 0.5) else "black"
            out.append(ax.text(xj, yi, format(float(v), L.annotate), ha="center",
                               va="center", color=shade, zorder=L.z + 1))
    return out


@renders(Heatmap)
def _draw_heatmap(ax, L: Heatmap) -> Drawn:
    if L.x is not None:
        # User-supplied coordinates: pcolormesh, which also covers non-uniform spacing.
        # pcolormesh leaves the axes orientation alone, so y coordinates that are
        # ascending just render y-up, the way the user gave them.
        im = ax.pcolormesh(_edges(L.x), _edges(L.y), L.values, shading="flat",
                           **kwz(L, cmap=L.cmap, vmin=L.vmin, vmax=L.vmax))
    else:
        # aspect="auto" is deliberate: imshow otherwise forces equal aspect and silently
        # overrides whatever the caller set with .aspect()/.equal().
        im = ax.imshow(L.values, **kwz(L, cmap=L.cmap, vmin=L.vmin, vmax=L.vmax,
                                       extent=L.extent, origin=L.origin, aspect="auto",
                                       interpolation="nearest"))
    out: list[Any] = [im]
    if L.colorbar:
        cb = ax.figure.colorbar(im, ax=ax)
        if L.cbar_label:
            cb.set_label(L.cbar_label)
    if L.annotate:
        out += _cell_labels(ax, L, im)
    return Drawn(artists=tuple(out))


LABEL_GAP = 5.0     # points between an arrow's shaft and its label


@renders(Arrow)
def _draw_arrow(ax, L: Arrow) -> Drawn:
    from matplotlib.patches import FancyArrowPatch   # kept local: the spec stays backend-free

    kw = kwz(L, dz=1, arrowstyle="-|>", mutation_scale=L.head, lw=L.width,
             shrinkA=0.0, shrinkB=0.0, color="C0")
    a = FancyArrowPatch((L.x0, L.y0), (L.x, L.y), **kw)
    ax.add_patch(a)
    out: list[Any] = [a]

    txt = None
    if L.label:
        side = L.label_side()
        if side is None:
            txt = ax.text(*L.label_xy(), L.label, ha="center", va="center",
                          color=kw.get("color", "C0"), zorder=kw["zorder"] + 1)
        else:
            # Pushed LABEL_GAP points off the shaft, aligned on the side facing it, so
            # the text clears the line at any zoom or dpi.
            from matplotlib.transforms import ScaledTranslation
            nx, ny = side
            off = ScaledTranslation(nx * LABEL_GAP / 72.0, ny * LABEL_GAP / 72.0,
                                    ax.figure.dpi_scale_trans)
            txt = ax.text(*L.label_xy(), L.label, transform=ax.transData + off,
                          ha="left" if nx > 0.3 else "right" if nx < -0.3 else "center",
                          va="bottom" if ny > 0.3 else "top" if ny < -0.3 else "center",
                          color=kw.get("color", "C0"), zorder=kw["zorder"] + 1)
        out.append(txt)

    if not L.grow:
        return Drawn(artists=tuple(out))

    dx, dy = L.x - L.x0, L.y - L.y0

    def update(t: float) -> tuple[Any, ...]:
        # A zero-length FancyArrowPatch divides by its own norm, so never reach t=0.
        f = max(float(t), 1e-3)
        tip = (L.x0 + dx * f, L.y0 + dy * f)
        a.set_positions((L.x0, L.y0), tip)
        if txt is not None:
            grown = replace(L, x=tip[0], y=tip[1])
            txt.set_position(grown.label_xy())
        return tuple(out)

    return Drawn(artists=tuple(out), update=update)
