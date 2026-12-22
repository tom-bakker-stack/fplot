""" The fluent surface: every method clones the spec and returns the clone """
from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable, Iterable, Literal, Self, overload

import numpy as np

from . import _sample
from ._basic import Arrow, Heatmap, Hist, Line, Rule, Scatter, Text, Vector
from ._spec import Anim, Axes, Layer, Spec, Ticks, arr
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

    def line(self, x, y=None, z=None, *, res: int | None = None, **kw) -> Self:
        """ Polyline through data, or the graph of a function

        .line(x, y)          through the points
        .line(y)             against the index 0, 1, 2 ...
        .line(x, y, z)       a 3-D curve -- makes the plot 3-D
        .line(f, domain)     y = f(x) over (lo, hi), sampled at res points (default 500)
        """
        if callable(x):
            if z is not None:
                raise ValueError("line(f, domain) draws y = f(x); a 3-D curve takes data, line(x, y, z)")
            x, y = _sample.sample1(x, y, res, where="line()")
        elif res is not None:
            raise ValueError("line(): res= sets how finely a function is sampled; data is already sampled")
        x, y = _xy(x, y)
        zs = _zs(z, x, where="line()")
        x, y = _warp_xy(self._spec.warp, x, y)
        return self.add(Line(x=x, y=y, zs=zs, kw=kw))

    def scatter(self, x, y=None, z=None, **kw) -> Self:
        """ Points at (x, y), or at (x, y, z) on a 3-D plot """
        x, y = _xy(x, y)
        zs = _zs(z, x, where="scatter()")
        x, y = _warp_xy(self._spec.warp, x, y)
        return self.add(Scatter(x=x, y=y, zs=zs, kw=kw))

    # -- functions ---------------------------------------------------------
    # One entry point for "plot this function": the domain decides the picture. A 1-D
    # domain draws the graph y = f(x); a 2-D one draws the field z = f(x, y), as a
    # heatmap unless kind= picks another view. .line(), .heatmap(), .surface() and
    # .contour() all take (f, domain) directly too -- this is just the dispatcher.

    @overload
    def fn(self, f: Callable[[Any], Any], domain: tuple[float, float] | Any, *,
           kind: Literal["line"] | None = None, res: int | None = None, **kw) -> Self: ...
    @overload
    def fn(self, f: Callable[[Any, Any], Any],
           domain: tuple[tuple[float, float], tuple[float, float]] | tuple[Any, Any], *,
           kind: Literal["heatmap", "surface", "contour"] | None = None,
           res: int | tuple[int, int] | None = None, **kw) -> Self: ...

    def fn(self, f, domain, *, kind=None, res=None, **kw) -> Self:
        """ Plot a function over a domain: f(x) as a curve, f(x, y) as a field

        .fn(lambda x: x**2, (-1, 1))                         the graph, via .line()
        .fn(lambda x, y: x*y, ((-1, 1), (-1, 1)))            a heatmap
        .fn(lambda x, y: x*y, ((-1, 1), (-1, 1)), kind="surface")    or "contour"

        On a 2-D domain a one-argument f is read as taking the point v = (x, y), so an
        objective written for an optimiser, lambda v: v @ Q @ v, plots unchanged.
        """
        if not callable(f):
            raise TypeError(f"fn() plots a function; got {type(f).__name__} -- use .line(x, y) for data")
        domain = _sample.once(domain)
        if _sample.dims(domain, where="fn()") == 1:
            if kind not in (None, "line"):
                raise ValueError(f"fn(): a 1-D domain draws a curve; kind={kind!r} needs a 2-D domain")
            return self.line(f, domain, res=res, **kw)
        views = {"heatmap": self.heatmap, "surface": self.surface, "contour": self.contour}
        kind = "heatmap" if kind is None else kind
        if kind not in views:
            raise ValueError(f"fn(): kind must be one of {tuple(views)} for f(x, y), got {kind!r}")
        return views[kind](f, domain, res=res, **kw)

    def hist(self, values, *, bins: int | str | Any = 10,
             range: tuple[float, float] | None = None, weights=None,
             density: bool = False, cumulative: bool = False,
             orientation: str = "vertical", histtype: str = "bar", **kw) -> Self:
        """ Histogram of one sample: bin counts, or a density with density=True

        Overlay two samples by chaining .hist() twice (pass alpha= so both stay
        visible); this takes a single 1-D sample, not matplotlib's column-per-dataset
        2-D form.
        """
        V = arr(values)
        if V.ndim != 1:
            raise ValueError(
                f"hist() takes one 1-D sample, got shape {V.shape} -- matplotlib would "
                f"read a 2-D array as one dataset per column; flatten it with "
                f".reshape(-1), or chain .hist() once per dataset"
            )
        if V.size == 0:
            raise ValueError("hist() needs at least one value")
        bad = int(np.count_nonzero(~np.isfinite(V)))
        if bad:
            # Left alone, an auto-detected bin range over NaN raises "autodetected range
            # of [nan, nan] is not finite" from deep inside numpy, naming nothing useful.
            raise ValueError(
                f"hist() got {bad} non-finite value(s) of {V.size}; filter them first, "
                f"e.g. v[np.isfinite(v)]"
            )
        B = bins
        if isinstance(bins, str):
            strategies = ("auto", "fd", "doane", "scott", "stone", "rice", "sturges", "sqrt")
            if bins not in strategies:
                raise ValueError(f"hist() bins strategy must be one of {strategies}, got {bins!r}")
        elif np.isscalar(bins):
            B = int(bins)
            if B < 1:
                raise ValueError(f"hist() needs bins >= 1, got {B}")
        else:
            B = arr(bins).reshape(-1).astype(float)
            if B.size < 2:
                raise ValueError(f"hist() bin edges need at least 2 entries, got {B.size}")
            if not np.all(np.diff(B) > 0):
                raise ValueError(f"hist() bin edges must be strictly increasing, got {B}")
            if range is not None:
                raise ValueError(
                    "hist() with explicit bin edges already fixes the span; range= is the "
                    "alternative to edges, not an extra constraint"
                )
        if range is not None:
            range = tuple(float(v) for v in range)
            if len(range) != 2:
                raise ValueError(f"hist() range must be (lo, hi), got {range}")
            if not all(np.isfinite(v) for v in range):
                raise ValueError(f"hist() range must be finite, got {range}")
            if range[0] >= range[1]:
                raise ValueError(f"hist() needs range lo < hi, got {range}")
        W = None
        if weights is not None:
            W = arr(weights).reshape(-1)
            if W.shape != V.shape:
                raise ValueError(
                    f"hist() weights must match the sample, got {W.shape} and {V.shape}"
                )
        if orientation not in ("vertical", "horizontal"):
            raise ValueError(
                f"hist() orientation must be 'vertical' or 'horizontal', got {orientation!r}"
            )
        histtypes = ("bar", "barstacked", "step", "stepfilled")
        if histtype not in histtypes:
            raise ValueError(f"hist() histtype must be one of {histtypes}, got {histtype!r}")
        return self.add(Hist(values=V, bins=B, range=range, weights=W,
                             density=bool(density), cumulative=bool(cumulative),
                             orientation=orientation, histtype=histtype, kw=kw))

    def text(self, x: float, y: float, s: str, *, z: float | None = None, **kw) -> Self:
        """ Text anchored at (x, y) in data coordinates; z= places it on a 3-D plot """
        return self.add(Text(x=float(x), y=float(y), s=check_math(s, where="text()"),
                             zs=None if z is None else float(z), kw=kw))

    def equation(self, eq: str | Iterable[str], *, delim: str | None = None,
                 at: tuple[float, float] = (0.5, 0.5), ha: str = "center",
                 va: str = "center", size: float = 18.0, spacing: float = 0.45,
                 color: str | None = None, **kw) -> Self:
        r""" Typeset LaTeX display math; rows on \\ (or newlines), aligned on & like TeX

        .equation(r"e^{i\pi} + 1 = 0")
        .equation(r"f(x) &= (x+1)^2 \\ &= x^2 + 2x + 1")      one block, aligned on =
        .equation(["a = 1", "b = 2"])                           one row per item
        .equation("a = 1; b = 2", delim=";")                    your own row separator

        No $...$ needed; a row that has some is read as text with inline math. Pasted
        \begin{align}...\end{align}, \[ \], $$ and \label/\tag/\nonumber are stripped.
        `at` is the anchor in axes fractions, `ha`/`va` which side of the block sits on
        it -- so .equation(..., at=(0.05, 0.95), ha="left", va="top") annotates a corner
        of a data plot. A plot of nothing but equations draws no axes and, left at the
        default size, shrinks its canvas to fit.
        """
        from . import _equation
        return self.add(_equation.equation(eq, delim=delim, at=at, ha=ha, va=va, size=size,
                                           spacing=spacing, color=color, **kw))

    def vline(self, x: float, **kw) -> Self:
        """ Vertical rule across the whole plot at x """
        return self.add(Rule(value=float(x), axis="x", kw=kw))

    def hline(self, y: float, **kw) -> Self:
        """ Horizontal rule across the whole plot at y """
        return self.add(Rule(value=float(y), axis="y", kw=kw))

    def heatmap(self, values, domain=None, *, x=None, y=None, extent=None,
                res: int | tuple[int, int] | None = None, cmap: str = "viridis",
                vmin: float | None = None, vmax: float | None = None,
                origin: str | None = None, colorbar: bool = True,
                cbar_label: str | None = None, annotate: bool | str = False,
                **kw) -> Self:
        """ Scalar field on a regular grid; x and y place the cells on your own axes

        Or a function: .heatmap(lambda x, y: ..., ((x0, x1), (y0, y1))) samples f at
        the centres of a res x res grid (default 200) whose cells exactly tile the
        rectangle. A domain of coordinate arrays (xs, ys) samples there instead.
        """
        from ._level import _check_cmap
        _check_cmap(cmap, where="heatmap()")     # a typo fails here, not at .show()
        if callable(values):
            if x is not None or y is not None or extent is not None or origin is not None:
                raise ValueError(
                    "heatmap(f, domain) takes its grid from the domain; x=, y=, extent= "
                    "and origin= are for an array of values"
                )
            xs, ys, values = _sample.sample2(values, domain, res, where="heatmap()", centred=True)
            dx, dy = domain
            if _sample._is_interval(dx) and _sample._is_interval(dy):
                # Uniform cells: imshow over exactly the rectangle asked for.
                extent = (*map(float, dx), *map(float, dy))
            else:
                x, y = xs, ys
        elif domain is not None:
            raise ValueError(
                "heatmap(): a domain is for a function; place an array with x=/y= or extent="
            )
        elif res is not None:
            raise ValueError("heatmap(): res= sets how finely a function is sampled; data is already sampled")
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
                if not np.issubdtype(c.dtype, np.number):
                    # Names here are a natural guess, and without this the first np.diff
                    # fails with numpy's "ufunc 'subtract' did not contain a loop",
                    # which points at nothing the caller wrote.
                    raise ValueError(
                        f"heatmap() {name}= takes numeric cell-centre coordinates, got "
                        f"dtype {c.dtype}; to name the rows and columns instead, leave "
                        f"{name}= off and chain .{name}ticks(labels)"
                    )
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
        x0, y0 = _warp_xy(self._spec.warp, x0, y0)
        x, y = _warp_xy(self._spec.warp, x, y)
        return self.add(Arrow(x0=x0, y0=y0, x=x, y=y, grow=grow,
                              label=check_math(label, where="arrow()"), kw=kw))

    def vector(self, x, y=None, *, label: str | None = None, grow: bool = False, **kw) -> Self:
        """ Arrow from the origin: .vector(v) or .vector(x, y); chain .equal() for true angles """
        vx, vy = _vec2(x, y, where="vector()")
        # A vector's tail is pinned to the origin, and a linear map fixes the origin, so
        # only the tip needs pushing through the active .transform().
        vx, vy = _warp_xy(self._spec.warp, vx, vy)
        return self.add(Vector(x=vx, y=vy, grow=grow,
                               label=check_math(label, where="vector()"), kw=kw))

    def surface(self, values, domain=None, *, x=None, y=None,
                res: int | tuple[int, int] | None = None, **kw) -> Self:
        """ 3-D surface z = f(x, y) with its mesh drawn on; makes the plot 3-D

        .surface(f, ((x0, x1), (y0, y1)))      sampled on a res x res grid (default 61)
        .surface(Z)                            heights over index coordinates
        .surface(Z, x=xs, y=ys)                1-D axes, or 2-D X, Y for a curvilinear grid
        """
        from . import _surface
        X, Y, Z = _sample.field2(values, domain, x=x, y=y, res=res, where="surface()",
                                 default_res=_sample.RES_SURFACE)
        return self.add(_surface.surface(X, Y, Z, **kw))

    def contour(self, values, domain=None, *, x=None, y=None,
                res: int | tuple[int, int] | None = None, **kw) -> Self:
        """ Level curves of a field: .contour(f, domain), .contour(Z), .contour(Z, x=, y=) """
        from . import _level
        X, Y, Z = _sample.field2(values, domain, x=x, y=y, res=res, where="contour()")
        return self.add(_level.contour(X, Y, Z, **kw))

    def constraint(self, g, domain, *, res: int | tuple[int, int] | None = None, **kw) -> Self:
        """ A constraint g(x) <= 0 or g(x, y) <= 0: its boundary, with the infeasible side shaded """
        from . import _level
        return self.add(_level.constraint(g, domain, res=res, **kw))

    def feasible(self, gs, domain, *, res: int | tuple[int, int] | None = None, **kw) -> Self:
        """ Shade the region where every constraint in gs holds """
        from . import _level
        return self.add(_level.feasible(gs, domain, res=res, **kw))

    # -- axis settings -----------------------------------------------------

    def title(self, s: str) -> Self:
        """ Axes title; $...$ is typeset as math """
        return self._axes(title=check_math(s, where="title()"))

    def xlabel(self, s: str) -> Self:
        """ x-axis label """
        return self._axes(xlabel=check_math(s, where="xlabel()"))

    def ylabel(self, s: str) -> Self:
        """ y-axis label """
        return self._axes(ylabel=check_math(s, where="ylabel()"))

    def zlabel(self, s: str) -> Self:
        """ z-axis label; 3-D plots only """
        return self._axes(zlabel=check_math(s, where="zlabel()"))

    def labels(self, x: str | None = None, y: str | None = None, title: str | None = None,
               z: str | None = None) -> Self:
        """ Set any of the x, y, z labels and the title in one call """
        p = self
        if x     is not None: p = p.xlabel(x)
        if y     is not None: p = p.ylabel(y)
        if z     is not None: p = p.zlabel(z)
        if title is not None: p = p.title(title)
        return p

    def xticks(self, ticks, labels=None, **kw) -> Self:
        """ Place ticks, and optionally rename them: .xticks([0, 1], ["a", "b"])

        Passing names alone -- `.xticks(["a", "b", "c"])` -- puts them at 0, 1, 2 ...,
        which is where a `.heatmap()`'s cells sit by default, so a matrix gets named
        rows and columns without you working out coordinates.
        """
        return self._axes(xticks=_ticks(ticks, labels, kw, where="xticks()"))

    def yticks(self, ticks, labels=None, **kw) -> Self:
        """ Place ticks, and optionally rename them; see .xticks() """
        return self._axes(yticks=_ticks(ticks, labels, kw, where="yticks()"))

    def xlim(self, lo: float, hi: float) -> Self:
        """ x-axis range """
        return self._axes(xlim=(float(lo), float(hi)))

    def ylim(self, lo: float, hi: float) -> Self:
        """ y-axis range """
        return self._axes(ylim=(float(lo), float(hi)))

    def zlim(self, lo: float, hi: float) -> Self:
        """ z-axis range; 3-D plots only """
        return self._axes(zlim=(float(lo), float(hi)))

    def view(self, elev: float = 30.0, azim: float = -60.0) -> Self:
        """ Camera for a 3-D plot: elevation and azimuth in degrees (matplotlib's defaults) """
        elev, azim = float(elev), float(azim)
        if not (np.isfinite(elev) and np.isfinite(azim)):
            raise ValueError(f"view() needs finite angles, got ({elev}, {azim})")
        return self._axes(view=(elev, azim))

    def grid(self, on: bool = True, **kw) -> Self:
        """ Grid lines; kw styles them (alpha=, ls=, ...) """
        return self._axes(grid=bool(on), grid_kw=kw)

    def legend(self, on: bool = True) -> Self:
        """ Legend of every layer given a label= """
        return self._axes(legend=bool(on))

    def aspect(self, value: str | float = "equal") -> Self:
        """ Aspect ratio: "equal", "auto", or y-units per x-unit """
        return self._axes(aspect=value)

    def equal(self) -> Self:
        """ Equal aspect; mandatory for circles and transformed grids """
        return self.aspect("equal")

    def logx(self) -> Self:
        """ Logarithmic x-axis """
        return self._axes(xscale="log")

    def logy(self) -> Self:
        """ Logarithmic y-axis """
        return self._axes(yscale="log")

    def math_axes(self, on: bool = True) -> Self:
        """ Spines through the origin instead of a box """
        return self._axes(spines=not on)

    # -- theme -------------------------------------------------------------

    def size(self, w: float, h: float) -> Self:
        """ Canvas size in inches """
        return self._theme(figsize=(float(w), float(h)))

    def dpi(self, value: int) -> Self:
        """ Canvas resolution in dots per inch """
        return self._theme(dpi=int(value))

    def mathfont(self, fontset: str) -> Self:
        """ Math font: cm, stix, stixsans, dejavusans or dejavuserif """
        allowed = ("cm", "stix", "stixsans", "dejavusans", "dejavuserif")
        if fontset not in allowed:
            raise ValueError(f"mathfont must be one of {allowed}, got {fontset!r}")
        return self._theme(fontset=fontset)

    def usetex(self, on: bool = True) -> Self:
        """ Opt into a real TeX install; downgrades with a warning when absent """
        return self._theme(usetex=bool(on))

    def style(self, name: str) -> Self:
        """ A matplotlib style sheet, e.g. "seaborn-v0_8" """
        return self._theme(style=name)

    def fit_screen(self, on: bool = True) -> Self:
        """ Whether .show() shrinks an oversized canvas to the display (default on)

        Turn it off to get a window at the literal .size(), even when that is larger
        than the screen and the window manager scales it down. Affects .show() only;
        .save() and .figure() never consult the display.
        """
        return self._theme(fit_screen=bool(on))

    # -- math layers -------------------------------------------------------
    # NOTE: each of these ends in .equal(). Equal aspect is not cosmetic here -- without
    # it a unit circle renders as an ellipse and a rotation looks like a shear. Chain
    # .aspect(...) after one of these if you genuinely want a non-equal scale.

    def transform(self, A, *, mode: str = "polar", det: bool = True,
                  eigen: bool = False, **kw) -> Self:
        """ Warped grid and basis arrows under the linear map A

        Also arms an active warp: vectors, arrows, lines, scatter points and
        complex-plane layers (.unit_circle(), .phasor()) added AFTER this call are
        pushed through A too, instead of ignoring the transform they were plotted under.
        """
        from . import transform as _tf
        A = np.asarray(A, dtype=float)
        p = self._with(warp=A)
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
        return self.add(_cx.unit_circle(n, warp=self._spec.warp, **kw)).equal()

    def phasor(self, w: complex, **kw) -> Self:
        """ Arrow from the origin to w; pass spin= to make it rotate """
        from . import complexplane as _cx
        return self.add(_cx.phasor(w, warp=self._spec.warp, **kw)).equal()

    def domain_color(self, f, re: tuple[float, float] = (-2.0, 2.0),
                     im: tuple[float, float] = (-2.0, 2.0),
                     res: int | tuple[int, int] = 400, **kw) -> Self:
        """ OKLAB domain colouring of f over the rectangle re x im """
        from . import complexplane as _cx
        return self.add(_cx.domain_color(f, re, im, res, **kw)).equal()

    # -- animation ---------------------------------------------------------

    def animate(self, frames: int = 60, fps: int = 30, *,
                repeat: bool = True, ease: str = "smooth") -> Self:
        """ Animate every animatable layer over frames, eased "smooth" or "linear" """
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
        """ Draw and open a window, fitted to the screen """
        from . import _render
        _render.show(self._spec)

    def save(self, path: str, **kw) -> str:
        """ Write to path; .mp4/.gif/.webm animate, anything else is a still """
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


def _ticks(ticks, labels, kw, *, where: str) -> Ticks:
    """ Normalise the two call shapes into a Ticks, validating up front """
    seq = list(ticks)
    if labels is None and seq and all(isinstance(t, str) for t in seq):
        # Names alone: place them at 0, 1, 2 ..., matching a heatmap's default cells.
        seq, labels = list(range(len(seq))), ticks
    pos = arr(seq).reshape(-1).astype(float)
    if not np.all(np.isfinite(pos)):
        raise ValueError(f"{where}: tick positions must be finite, got {seq}")
    names = None
    if labels is not None:
        names = tuple(check_math(str(s), where=where) for s in labels)
        if len(names) != pos.size:
            raise ValueError(
                f"{where}: got {pos.size} positions but {len(names)} labels"
            )
    elif kw:
        # matplotlib rejects styling kwargs when there is nothing to style; say so here
        # rather than letting it raise from inside the draw.
        raise ValueError(f"{where}: {sorted(kw)} styles the labels, so pass labels too")
    return Ticks(pos=tuple(float(v) for v in pos), labels=names, kw=kw)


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


def _warp_xy(warp: np.ndarray | None, x, y):
    """ Push (x, y) through the active .transform() matrix, if any; identity otherwise """
    if warp is None:
        return x, y
    pts = np.stack([np.asarray(x, dtype=float), np.asarray(y, dtype=float)], axis=-1)
    out = pts @ warp.T
    if out.ndim == 1:
        return float(out[0]), float(out[1])
    return out[..., 0], out[..., 1]


def _zs(z, x: np.ndarray, *, where: str) -> np.ndarray | None:
    """ The optional third coordinate, matched against x """
    if z is None:
        return None
    zs = arr(z)
    if zs.shape != x.shape:
        raise ValueError(f"{where}: z must match x and y, got shape {zs.shape} for {x.shape}")
    return zs


def _xy(x, y) -> tuple[np.ndarray, np.ndarray]:
    """ Accept (y), (x, y), any array or iterable; index-as-x when y is omitted """
    if y is None:
        y = arr(x)
        return np.arange(len(y), dtype=float), y
    x, y = arr(x), arr(y)
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} and {y.shape}")
    return x, y
