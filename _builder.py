""" The fluent surface: every method clones the spec and returns the clone """
from __future__ import annotations

from dataclasses import replace
from typing import Any, Self

import numpy as np

from ._basic import Arrow, Heatmap, Line, Rule, Scatter, Text, Vector
from ._spec import Anim, Axes, Layer, Spec, arr
from ._text import check_math


class Plot:
    """ Immutable plot builder; hold a partial chain and branch off it freely """

    __slots__ = ("_spec",)

    def __init__(self, spec: Spec | None = None) -> None:
        self._spec = spec if spec is not None else Spec()

    # -- internals ---------------------------------------------------------

    def _with(self, **kw) -> Self:
        return type(self)(replace(self._spec, **kw))

    def _axes(self, **kw) -> Self:
        return self._with(axes=replace(self._spec.axes, **kw))

    def _theme(self, **kw) -> Self:
        return self._with(theme=replace(self._spec.theme, **kw))

    def add(self, layer: Layer) -> Self:
        """ Append any registered layer; the extension point for feature modules """
        if not isinstance(layer, Layer):
            raise TypeError(f"add() expects a Layer, got {type(layer).__name__}")
        return self._with(layers=self._spec.layers + (layer,))

    @property
    def spec(self) -> Spec:
        return self._spec

    # -- data layers -------------------------------------------------------

    def line(self, x, y=None, **kw) -> Self:
        x, y = _xy(x, y)
        return self.add(Line(x=x, y=y, kw=kw))

    def scatter(self, x, y=None, **kw) -> Self:
        x, y = _xy(x, y)
        return self.add(Scatter(x=x, y=y, kw=kw))

    def text(self, x: float, y: float, s: str, **kw) -> Self:
        return self.add(Text(x=float(x), y=float(y), s=check_math(s, where="text()"), kw=kw))

    def vline(self, x: float, **kw) -> Self:
        return self.add(Rule(value=float(x), axis="x", kw=kw))

    def hline(self, y: float, **kw) -> Self:
        return self.add(Rule(value=float(y), axis="y", kw=kw))

    def heatmap(self, values, *, x=None, y=None, extent=None, cmap: str = "viridis",
                vmin: float | None = None, vmax: float | None = None,
                origin: str | None = None, colorbar: bool = True,
                cbar_label: str | None = None, annotate: bool | str = False,
                **kw) -> Self:
        """ Scalar field on a regular grid; x and y place the cells on your own axes """
        V = arr(values)
        if V.ndim != 2:
            raise ValueError(f"heatmap() needs a 2-D array, got shape {V.shape}")
        if V.size == 0:
            raise ValueError("heatmap() needs a non-empty array")
        ny, nx = V.shape
        X = Y = None
        if (x is None) != (y is None):
            raise ValueError("heatmap() needs both x= and y= coordinate vectors, or neither")
        if x is not None:
            if extent is not None:
                raise ValueError(
                    "heatmap() with x= and y= takes your coordinates; extent= is the "
                    "one-rectangle alternative, not both"
                )
            if origin is not None:
                raise ValueError(
                    "heatmap() with x= and y= has no origin=; your axes set the order"
                )
            X, Y = arr(x).reshape(-1), arr(y).reshape(-1)
            if X.size != nx:
                raise ValueError(f"heatmap() x has {X.size} coordinates but the grid has {nx} columns")
            if Y.size != ny:
                raise ValueError(f"heatmap() y has {Y.size} coordinates but the grid has {ny} rows")
            for name, c in (("x", X), ("y", Y)):
                if c.size > 1 and not (np.all(np.diff(c) > 0) or np.all(np.diff(c) < 0)):
                    raise ValueError(f"heatmap() {name} must be strictly monotonic, got {c}")
            # Descending input is normalised here, up front, so the stored layer always
            # carries ascending coordinates and the drawn figure matches the caller's
            # axis either way they supplied it.
            if X.size > 1 and np.diff(X)[0] < 0:
                X, V = X[::-1], V[:, ::-1]
            if Y.size > 1 and np.diff(Y)[0] < 0:
                Y, V = Y[::-1], V[::-1, :]
            origin = "lower"
        else:
            origin = "lower" if origin is None else origin   # fplot's default: y-up
        if origin not in ("upper", "lower"):
            raise ValueError(f"heatmap origin must be 'upper' or 'lower', got {origin!r}")
        if extent is not None:
            extent = tuple(float(v) for v in extent)
            if len(extent) != 4:
                raise ValueError(f"heatmap extent must be (left, right, bottom, top), got {extent}")
        fmt = (".2g" if annotate is True else annotate) or None
        if fmt is not None:
            format(0.0, fmt)                       # fail here, not once per cell at draw time
        return self.add(Heatmap(values=V, x=X, y=Y, extent=extent, cmap=cmap, vmin=vmin, vmax=vmax,
                                origin=origin, colorbar=colorbar,
                                cbar_label=check_math(cbar_label, where="heatmap()"),
                                annotate=fmt, kw=kw))

    def arrow(self, *points, label: str | None = None, grow: bool = False, **kw) -> Self:
        """ Arrow between two points: .arrow(tail, tip) or .arrow(x0, y0, x, y) """
        # NOTE: both endpoints are absolute. matplotlib's ax.arrow takes a DELTA for its
        # second pair; this does not, so a matplotlib habit would silently mislead.
        x0, y0, x, y = _ends(points, where="arrow()")
        return self.add(Arrow(x0=x0, y0=y0, x=x, y=y, grow=grow,
                              label=check_math(label, where="arrow()"), kw=kw))

    def vector(self, x, y=None, *, label: str | None = None, grow: bool = False, **kw) -> Self:
        """ Arrow from the origin: .vector(v) or .vector(x, y); chain .equal() for true angles """
        vx, vy = _vec2(x, y, where="vector()")
        return self.add(Vector(x=vx, y=vy, grow=grow,
                               label=check_math(label, where="vector()"), kw=kw))

    # -- axis settings -----------------------------------------------------

    def title(self, s: str) -> Self:
        return self._axes(title=check_math(s, where="title()"))

    def xlabel(self, s: str) -> Self:
        return self._axes(xlabel=check_math(s, where="xlabel()"))

    def ylabel(self, s: str) -> Self:
        return self._axes(ylabel=check_math(s, where="ylabel()"))

    def labels(self, x: str | None = None, y: str | None = None, title: str | None = None) -> Self:
        p = self
        if x     is not None: p = p.xlabel(x)
        if y     is not None: p = p.ylabel(y)
        if title is not None: p = p.title(title)
        return p

    def xlim(self, lo: float, hi: float) -> Self:
        return self._axes(xlim=(float(lo), float(hi)))

    def ylim(self, lo: float, hi: float) -> Self:
        return self._axes(ylim=(float(lo), float(hi)))

    def grid(self, on: bool = True, **kw) -> Self:
        return self._axes(grid=bool(on), grid_kw=kw)

    def legend(self, on: bool = True) -> Self:
        return self._axes(legend=bool(on))

    def aspect(self, value: str | float = "equal") -> Self:
        return self._axes(aspect=value)

    def equal(self) -> Self:
        """ Equal aspect; mandatory for circles and transformed grids """
        return self.aspect("equal")

    def logx(self) -> Self: return self._axes(xscale="log")
    def logy(self) -> Self: return self._axes(yscale="log")

    def math_axes(self, on: bool = True) -> Self:
        """ Spines through the origin instead of a box """
        return self._axes(spines=not on)

    # -- theme -------------------------------------------------------------

    def size(self, w: float, h: float) -> Self:
        return self._theme(figsize=(float(w), float(h)))

    def dpi(self, value: int) -> Self:
        return self._theme(dpi=int(value))

    def mathfont(self, fontset: str) -> Self:
        allowed = ("cm", "stix", "stixsans", "dejavusans", "dejavuserif")
        if fontset not in allowed:
            raise ValueError(f"mathfont must be one of {allowed}, got {fontset!r}")
        return self._theme(fontset=fontset)

    def usetex(self, on: bool = True) -> Self:
        """ Opt into a real TeX install; downgrades with a warning when absent """
        return self._theme(usetex=bool(on))

    def style(self, name: str) -> Self:
        return self._theme(style=name)

    # -- math layers -------------------------------------------------------
    # NOTE: each of these ends in .equal(). Equal aspect is not cosmetic here -- without
    # it a unit circle renders as an ellipse and a rotation looks like a shear. Chain
    # .aspect(...) after one of these if you genuinely want a non-equal scale.

    def transform(self, A, *, mode: str = "polar", det: bool = True,
                  eigen: bool = False, **kw) -> Self:
        """ Warped grid and basis arrows under the linear map A """
        from . import transform as _tf
        p = self
        for L in _tf.plane(A, mode=mode, show_det=det, show_eigen=eigen, **kw):
            p = p.add(L)
        return p.equal()

    def argand(self, extent: float | None = None, **kw) -> Self:
        """ Argand axes through the origin """
        from . import complexplane as _cx
        return self.add(_cx.argand(extent, **kw)).equal()

    def unit_circle(self, n: int = 0, **kw) -> Self:
        """ Unit circle, with its n-th roots of unity when n >= 1 """
        from . import complexplane as _cx
        return self.add(_cx.unit_circle(n, **kw)).equal()

    def phasor(self, w: complex, **kw) -> Self:
        """ Arrow from the origin to w; pass spin= to make it rotate """
        from . import complexplane as _cx
        return self.add(_cx.phasor(w, **kw)).equal()

    def domain_color(self, f, re: tuple[float, float] = (-2.0, 2.0),
                     im: tuple[float, float] = (-2.0, 2.0),
                     res: int | tuple[int, int] = 400, **kw) -> Self:
        """ OKLAB domain colouring of f over the rectangle re x im """
        from . import complexplane as _cx
        return self.add(_cx.domain_color(f, re, im, res, **kw)).equal()

    # -- animation ---------------------------------------------------------

    def animate(self, frames: int = 60, fps: int = 30, *,
                repeat: bool = True, ease: str = "smooth") -> Self:
        if frames < 2:
            raise ValueError(f"animate() needs frames >= 2, got {frames}")
        if ease not in ("linear", "smooth"):
            raise ValueError(f"ease must be 'linear' or 'smooth', got {ease!r}")
        return self._with(anim=Anim(frames=frames, fps=fps, repeat=repeat, ease=ease))

    # -- terminals ---------------------------------------------------------

    def figure(self):
        """ Realise and return (figure, animation) without displaying """
        from . import _render
        return _render.build(self._spec)

    def show(self) -> None:
        from . import _render
        _render.show(self._spec)

    def save(self, path: str, **kw) -> str:
        from . import _render
        return _render.save(self._spec, path, **kw)

    def _repr_png_(self):
        from . import _render
        if self._spec.anim is not None:
            return None
        return _render.to_png(self._spec)

    def _repr_html_(self):
        from . import _render
        if self._spec.anim is None:
            return None
        return _render.to_html(self._spec)

    def __repr__(self) -> str:
        s = self._spec
        kinds = ", ".join(type(L).__name__ for L in s.layers) or "empty"
        tail = f", anim={s.anim.frames}f" if s.anim else ""
        return f"<fplot.Plot [{kinds}]{tail}>"


def _vec2(x, y, *, where: str) -> tuple[float, float]:
    """ A single 2-D point from either a pair of scalars or one 2-element sequence """
    if y is None:
        v = arr(x).reshape(-1)
        if v.size != 2:
            raise ValueError(f"{where}: expected 2 components, got {v.size}")
        x, y = v[0], v[1]
    x, y = float(x), float(y)
    if not (np.isfinite(x) and np.isfinite(y)):
        raise ValueError(f"{where}: endpoints must be finite, got ({x}, {y})")
    return x, y


def _ends(points, *, where: str) -> tuple[float, float, float, float]:
    """ Tail and tip from either two 2-vectors or four scalars """
    if len(points) == 2:
        (x0, y0), (x, y) = (_vec2(p, None, where=where) for p in points)
        return x0, y0, x, y
    if len(points) == 4:
        x0, y0 = _vec2(points[0], points[1], where=where)
        x, y   = _vec2(points[2], points[3], where=where)
        return x0, y0, x, y
    raise TypeError(
        f"{where}: expected (tail, tip) or (x0, y0, x, y), got {len(points)} positional args"
    )


def _xy(x, y) -> tuple[np.ndarray, np.ndarray]:
    """ Accept (y), (x, y), numpy or jax; index-as-x when y is omitted """
    if y is None:
        y = arr(x)
        return np.arange(len(y), dtype=float), y
    x, y = arr(x), arr(y)
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} and {y.shape}")
    return x, y
