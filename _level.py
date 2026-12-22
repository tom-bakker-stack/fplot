""" Level sets: contour maps, constraints and feasible regions

Three layers, all reading a sampled scalar field:

Contour     the level curves of a field, as lines or filled bands
Constraint  one constraint g(x) <op> rhs: its boundary g = rhs, with one side shaded
Feasible    the set where every constraint in a list holds, shaded

Constraints and feasible regions work on a 1-D domain too: there the field is g(x) on
an interval, sides become x-intervals, and they are drawn as full-height vertical bands
with the boundary points as vertical rules.

Everything is sampled eagerly, in the factory functions here, so a bad g or a bad
keyword fails at the builder call that introduced it rather than mid-draw. Like a
heatmap, none of these fields is pushed through an active .transform() warp.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from . import _sample
from ._registry import Drawn, renders
from ._spec import Layer
from ._text import check_math

# A constraint boundary is a single contour line, so it can afford a finer grid than a
# heatmap: at 300 per side the marching-squares corners are invisible at figure size.
RES_REGION = 300

# op -> (sign, strict). sign turns g <op> rhs into "v <= 0", with v = sign * (g - rhs),
# so every inequality reads the same way downstream: v > 0 is exactly where it FAILS.
# sign 0 marks equality, which keeps v = g - rhs and is satisfied only on v = 0.
OPS: dict[str, tuple[int, bool]] = {
    "<=": (+1, False), "<": (+1, True),
    ">=": (-1, False), ">": (-1, True),
    "==": (0, False),
}

_SHADES = ("infeasible", "feasible", None)

_DEFAULT = object()     # sentinel: "not given" -- lets "==" reject an explicit shade=, and color= cycle

# NOTE: eq=False throughout, as everywhere in fplot: ndarray fields would make the
# generated __eq__ raise, and Layer's own note explains why the base needs it too.


# --------------------------------------------------------------------- layers

@dataclass(frozen=True, eq=False)
class Contour(Layer):
    """ Level curves of Z over (X, Y), as lines or filled bands """
    x          : np.ndarray            = field(default_factory=lambda: np.empty(0))
    y          : np.ndarray            = field(default_factory=lambda: np.empty(0))
    values     : np.ndarray            = field(default_factory=lambda: np.empty((0, 0)))
    levels     : int | np.ndarray      = 10      # a count (matplotlib picks nice values) or the values
    filled     : bool                  = False
    lines      : bool                  = True    # with filled: thin line contours over the bands
    cmap       : Any                   = "viridis"
    colors     : Any                   = None    # overrides cmap: one colour or one per level
    clabel     : str | None            = None    # format spec for the inline level labels
    colorbar   : bool                  = False
    cbar_label : str | None            = None
    label      : str | None            = None    # legend entry, via a proxy line
    kw         : Mapping[str, Any]     = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class _Region(Layer):
    """ Shared shape of Constraint and Feasible: a signed field v, with v > 0 failing

    x is the sample grid along x; y is None on a 1-D domain, where v is v(x). `fill`
    says which sign to shade: "fail" (v > 0), "hold" (v <= 0) or None.
    """
    x        : np.ndarray          = field(default_factory=lambda: np.empty(0))
    y        : np.ndarray | None   = None
    v        : np.ndarray | None   = None
    fill     : str | None          = None
    boundary : bool                = True
    color    : Any                 = None    # None: picked at draw time by _colors
    alpha    : float               = 0.25
    hatch    : str | None          = None
    label    : str | None          = None
    lw       : float               = 1.5
    ls       : Any                 = "-"
    kw       : Mapping[str, Any]   = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Constraint(_Region):
    """ One constraint g <op> rhs: the boundary g = rhs, with a side shaded """
    op  : str   = "<="
    rhs : float = 0.0


@dataclass(frozen=True, eq=False)
class Feasible(_Region):
    """ Where every constraint holds: v = max of the inequality violations <= 0

    With an equality among the constraints the feasible set is a curve (a set of points
    on a 1-D domain), not an area: `curve` holds g_eq - rhs and is drawn where v <= 0.
    """
    curve : np.ndarray | None = None
    count : int               = 0


# --------------------------------------------------------------------- factories

def contour(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, *, levels: int | Sequence[float] = 10,
            filled: bool = False, lines: bool | None = None, cmap: Any = None,
            colors: Any = None, clabel: bool | str = False, colorbar: bool = False,
            cbar_label: str | None = None, label: str | None = None, z: int = 0,
            **kw: Any) -> Contour:
    """ Build the Contour layer from a normalised field; see _sample.field2 """
    where = "contour()"
    Z = np.asarray(Z, dtype=float)
    if not np.any(np.isfinite(Z)):
        raise ValueError(f"{where}: the field is nan everywhere; there are no levels to draw")
    lv = _levels(levels, filled=filled, where=where)
    if lines is None:
        lines = True       # filled bands read better with their edges drawn on top
    if not filled and not lines:
        raise ValueError(f"{where}: lines=False with filled=False leaves nothing to draw")
    if colors is not None and cmap is not None:
        raise ValueError(f"{where}: give colors= or cmap=, not both -- colors= replaces the colormap")
    if colors is not None:
        _check_colors(colors, where=where)
    elif cmap is not None:
        _check_cmap(cmap, where=where)
    fmt = _clabel_fmt(clabel, where=where)
    if fmt is not None and not lines:
        raise ValueError(f"{where}: clabel= labels the contour lines, but lines=False draws none")
    return Contour(x=np.asarray(X, dtype=float), y=np.asarray(Y, dtype=float), values=Z,
                   levels=lv, filled=bool(filled), lines=bool(lines),
                   cmap="viridis" if (cmap is None and colors is None) else cmap,
                   colors=colors, clabel=fmt, colorbar=bool(colorbar),
                   cbar_label=check_math(cbar_label, where=where),
                   label=check_math(label, where=where), z=int(z), kw=dict(kw))


def constraint(g: Callable, domain: Any, *, op: str = "<=", rhs: float = 0.0,
               res: int | tuple[int, int] | None = None, shade: Any = _DEFAULT,
               color: Any = _DEFAULT, alpha: float = 0.25, hatch: str | None = None,
               label: str | None = None, boundary: bool = True, lw: float = 1.5,
               ls: Any = None, z: int = 0, **kw: Any) -> Constraint:
    """ Build the Constraint layer for g(x) <op> rhs over domain

    shade="infeasible" (the default) shades where the constraint FAILS, so stacking
    several leaves the feasible set as the one clean region. "==" draws the curve only.
    Without color=, each constraint takes the next colour that stands out from any
    colormap in the plot; _colors picks it at draw time, so layer order does not matter.
    """
    where = "constraint()"
    sign, strict = _op(op, where=where)
    rhs = _finite(rhs, "rhs", where=where)
    if shade is _DEFAULT:
        shade = None if sign == 0 else "infeasible"
    elif shade not in _SHADES:
        raise ValueError(f"{where}: shade must be 'infeasible', 'feasible' or None, got {shade!r}")
    elif sign == 0 and shade is not None:
        raise ValueError(
            f"{where}: an equality holds only on the curve g = rhs, so there is no side "
            f"to shade; drop shade= (or use op='<=' / '>=')"
        )
    if not boundary and shade is None:
        raise ValueError(f"{where}: boundary=False with nothing shaded leaves nothing to draw")
    if color is _DEFAULT:
        color = None            # chosen when drawn, against the rest of the plot: _colors
    x, y, gv = _sample_g(g, domain, res, where=where)
    v = gv - rhs if sign == 0 else sign * (gv - rhs)
    fill = {"infeasible": "fail", "feasible": "hold", None: None}[shade]
    style = _style(color, alpha, hatch, lw, ls, strict, label, where=where)
    return Constraint(x=x, y=y, v=v, fill=fill, boundary=bool(boundary), op=op, rhs=rhs,
                      z=int(z), kw=dict(kw), **style)


def feasible(gs: Any, domain: Any, *, res: int | tuple[int, int] | None = None,
             color: Any = _DEFAULT, alpha: float = 0.3, hatch: str | None = None,
             label: str | None = None, boundary: bool = True, lw: float = 1.5,
             ls: Any = None, z: int = 0, **kw: Any) -> Feasible:
    """ Build the Feasible layer: the region where every constraint holds

    gs is one constraint or a sequence of them. Each is a callable g, meaning g <= 0,
    or a tuple (g, op) / (g, op, rhs) for any other direction. At most one may be an
    equality, which turns the feasible set into the part of its curve where the rest hold.
    """
    where = "feasible()"
    specs = _constraints(gs, where=where)
    if color is _DEFAULT:
        color = None            # green unless it blends into a colormap: _colors
    style = _style(color, alpha, hatch, lw, ls, False, label, where=where)
    x = y = V = E = None
    for k, (g, op, rhs) in enumerate(specs):
        sign, _ = OPS[op]
        x, y, gv = _sample_g(g, domain, res, where=f"{where} constraint {k}")
        if sign == 0:
            E = gv - rhs
            continue
        v = sign * (gv - rhs)
        # The intersection of {v_i <= 0} is {max_i v_i <= 0}, and its boundary is that
        # max's zero level -- one contour, with the corners where constraints meet.
        # np.maximum propagates nan on purpose: a point some constraint can't evaluate
        # is not known to be feasible, so it stays unshaded.
        V = v if V is None else np.maximum(V, v)
    # With an equality the feasible set IS the arc of its curve; the inequalities only
    # trim it, so their own boundary would draw lines that are not part of the set.
    return Feasible(x=x, y=y, v=V, curve=E, fill="hold" if E is None else None,
                    boundary=bool(boundary) and E is None, count=len(specs), z=int(z), kw=dict(kw), **style)


# --------------------------------------------------------------------- validation

def _levels(levels: Any, *, filled: bool, where: str) -> int | np.ndarray:
    """ A positive count, or strictly increasing finite values """
    if isinstance(levels, (bool, np.bool_)):
        raise TypeError(f"{where}: levels must be a count or a sequence of values, got {levels!r}")
    if isinstance(levels, (int, np.integer)):
        if levels < 1:
            raise ValueError(f"{where}: levels must be at least 1, got {levels}")
        return int(levels)
    try:
        lv = np.asarray(levels, dtype=float)
    except (TypeError, ValueError):
        raise TypeError(f"{where}: levels must be a count or a sequence of values, got {levels!r}") from None
    if lv.ndim != 1 or lv.size == 0:
        raise ValueError(f"{where}: levels must be a count or a 1-D sequence of values, got {levels!r}")
    if not np.all(np.isfinite(lv)):
        raise ValueError(f"{where}: levels must be finite, got {lv}")
    if lv.size > 1 and not np.all(np.diff(lv) > 0):
        raise ValueError(f"{where}: levels must be strictly increasing, got {lv}")
    if filled and lv.size < 2:
        raise ValueError(f"{where}: filled=True shades the bands BETWEEN levels, so it needs at least 2")
    return lv


def _clabel_fmt(clabel: Any, *, where: str) -> str | None:
    """ True -> a default spec; a string is tried once here, not once per label mid-draw """
    if clabel is False or clabel is None:
        return None
    fmt = ".3g" if clabel is True else clabel
    if not isinstance(fmt, str):
        raise TypeError(f"{where}: clabel must be True/False or a format spec like '.2f', got {clabel!r}")
    try:
        format(0.0, fmt)
    except (ValueError, TypeError) as e:
        raise ValueError(f"{where}: clabel={fmt!r} is not a valid format spec for a number ({e})") from None
    return fmt


def _check_colors(colors: Any, *, where: str) -> None:
    from matplotlib.colors import is_color_like   # kept local: `import fplot` stays matplotlib-free
    seq = [colors] if (isinstance(colors, str) or is_color_like(colors)) else list(colors)
    for c in seq:
        if not is_color_like(c):
            raise ValueError(f"{where}: {c!r} is not a matplotlib colour")


def _check_cmap(cmap: Any, *, where: str) -> None:
    import matplotlib
    from matplotlib.colors import Colormap
    if isinstance(cmap, Colormap):
        return
    if cmap not in matplotlib.colormaps:
        import difflib
        close = difflib.get_close_matches(str(cmap), list(matplotlib.colormaps), n=3)
        hint = f"; did you mean {', '.join(map(repr, close))}?" if close else ""
        raise ValueError(f"{where}: unknown colormap {cmap!r}{hint}")


def _op(op: Any, *, where: str) -> tuple[int, bool]:
    if op not in OPS:
        raise ValueError(f"{where}: op must be one of {tuple(OPS)}, got {op!r}")
    return OPS[op]


def _finite(v: Any, name: str, *, where: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise TypeError(f"{where}: {name} must be a real number, got {v!r}") from None
    if not np.isfinite(f):
        raise ValueError(f"{where}: {name} must be finite, got {f}")
    return f


def _style(color: Any, alpha: Any, hatch: Any, lw: Any, ls: Any, strict: bool,
           label: Any, *, where: str) -> dict[str, Any]:
    """ The validated look shared by Constraint and Feasible """
    from matplotlib.colors import is_color_like
    from matplotlib.rcsetup import validate_hatch
    if color is not None and not is_color_like(color):
        raise ValueError(f"{where}: {color!r} is not a matplotlib colour")
    alpha = _finite(alpha, "alpha", where=where)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"{where}: alpha must be in [0, 1], got {alpha}")
    if hatch is not None:
        try:
            hatch = validate_hatch(hatch)
        except ValueError as e:
            raise ValueError(f"{where}: {e}") from None
    lw = _finite(lw, "lw", where=where)
    if lw < 0:
        raise ValueError(f"{where}: lw must be >= 0, got {lw}")
    # A strict inequality's boundary is not part of the set: dashed, as in the textbooks.
    ls = ("--" if strict else "-") if ls is None else ls
    return dict(color=color, alpha=alpha, hatch=hatch, lw=lw, ls=ls,
                label=check_math(label, where=where))


def _constraints(gs: Any, *, where: str) -> list[tuple[Callable, str, float]]:
    """ Normalise gs to [(g, op, rhs), ...]; a bare callable means g <= 0 """
    def one(c: Any, k: int) -> tuple[Callable, str, float]:
        at = f"{where} constraint {k}"
        if callable(c):
            return c, "<=", 0.0
        if isinstance(c, tuple) and len(c) in (2, 3) and callable(c[0]):
            _op(c[1], where=at)
            rhs = _finite(c[2], "rhs", where=at) if len(c) == 3 else 0.0
            return c[0], c[1], rhs
        raise TypeError(f"{at}: expected a callable g (meaning g <= 0), or (g, op) / (g, op, rhs), got {c!r}")

    # A lone (g, op[, rhs]) is one constraint, not a sequence of two things.
    if callable(gs) or (isinstance(gs, tuple) and 2 <= len(gs) <= 3 and callable(gs[0])
                        and isinstance(gs[1], str)):
        items = [gs]
    else:
        try:
            items = list(gs)
        except TypeError:
            raise TypeError(f"{where}: expected a constraint or a sequence of them, got {gs!r}") from None
    if not items:
        raise ValueError(f"{where}: needs at least one constraint")
    specs = [one(c, k) for k, c in enumerate(items)]
    if sum(op == "==" for _, op, _ in specs) > 1:
        raise ValueError(
            f"{where}: at most one equality constraint -- two curves meet in isolated points, "
            f"not a region; mark those with .scatter() instead"
        )
    return specs


def _sample_g(g: Callable, domain: Any, res: Any, *,
              where: str) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """ (x, y, g) on a 2-D domain, (x, None, g) on a 1-D one """
    domain = _sample.once(domain)
    if _sample.dims(domain, where=where) == 1:
        if res is not None and not np.isscalar(res):
            raise ValueError(f"{where}: a 1-D domain takes one res, got {res!r}")
        x, gv = _sample.sample1(g, domain, res, where=where)
        y = None
    else:
        x, y, gv = _sample.sample2(g, domain, res, where=where, default_res=RES_REGION)
    if not np.any(np.isfinite(gv)):
        raise ValueError(f"{where}: g is nan everywhere on the domain")
    return x, y, gv


# --------------------------------------------------------------------- 1-D geometry

def _roots(x: np.ndarray, v: np.ndarray) -> np.ndarray:
    """ Where v crosses or touches 0, linearly interpolated between samples

    A run of exact zeros (v == 0 on a whole stretch) contributes only its two ends.
    """
    out: list[float] = []
    zero = v == 0
    for k in range(v.size):
        if zero[k] and not (k > 0 and zero[k - 1] and k + 1 < v.size and zero[k + 1]):
            out.append(float(x[k]))
    a, b = v[:-1], v[1:]
    cross = np.flatnonzero(np.isfinite(a) & np.isfinite(b) & (a * b < 0))
    for k in cross:
        out.append(float(x[k] + (x[k + 1] - x[k]) * v[k] / (v[k] - v[k + 1])))
    return np.unique(np.asarray(out, dtype=float))


def _edge(x: np.ndarray, v: np.ndarray, inside: int, outside: int) -> float:
    """ Where a run ends between two neighbouring samples: the root of v, if it has one """
    a, b = v[inside], v[outside]
    if np.isfinite(a) and np.isfinite(b) and a != b and (a > 0) != (b > 0):
        return float(x[inside] + (x[outside] - x[inside]) * a / (a - b))
    # nan beside the run: nothing to interpolate, so stop at the last sample known.
    return float(x[inside])


def _runs(x: np.ndarray, v: np.ndarray, mask: np.ndarray) -> list[tuple[float, float]]:
    """ The x-intervals where mask holds, ends refined to the roots of v """
    m = np.concatenate(([False], mask, [False])).astype(np.int8)
    d = np.diff(m)
    starts, stops = np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1
    out = []
    for i, j in zip(starts, stops):
        lo = x[0] if i == 0 else _edge(x, v, i, i - 1)
        hi = x[-1] if j == x.size - 1 else _edge(x, v, j, j + 1)
        out.append((float(lo), float(hi)))
    return out


def _side(v: np.ndarray, fill: str) -> np.ndarray:
    """ Which samples to shade; nan is in neither side """
    with np.errstate(invalid="ignore"):
        return (v > 0) if fill == "fail" else (v <= 0)


# --------------------------------------------------------------------- rendering

_NO_LEVELS = "No contour levels were found"


@renders(Contour)
def _draw_contour(ax, L: Contour) -> Drawn:
    # NOTE: no warp. Like a heatmap, a field is a picture of values on the plane, not a
    # shape in it; an active .transform() leaves it alone.
    from ._basic import kwz

    colour = {"colors": L.colors} if L.colors is not None else {"cmap": L.cmap}
    lv = L.levels if isinstance(L.levels, int) else np.asarray(L.levels)
    kw = kwz(L, levels=lv, **colour)
    out: list[Any] = []
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_NO_LEVELS)
        if L.filled:
            cs = ax.contourf(L.x, L.y, L.values, **kw)
            out.append(cs)
            lines = None
            if L.lines:
                # Thin dark edges between the bands, at exactly the bands' levels.
                lines = ax.contour(L.x, L.y, L.values, levels=cs.levels, colors="k",
                                   linewidths=0.5, alpha=0.5, zorder=kw["zorder"])
                out.append(lines)
        else:
            cs = lines = ax.contour(L.x, L.y, L.values, **kw)
            out.append(cs)
    if L.clabel is not None and lines is not None and len(lines.levels):
        fmt = L.clabel
        out += ax.clabel(lines, inline=True, fontsize="small", fmt=lambda v: format(v, fmt))
    if L.colorbar:
        cb = ax.figure.colorbar(cs, ax=ax)
        if L.filled and lines is not None:
            cb.add_lines(lines)
        if L.cbar_label:
            cb.set_label(L.cbar_label)
    if L.label:
        out.append(_proxy_line(ax, L.label, _mid_colour(cs), 1.5, "-"))
    return Drawn(artists=tuple(out))


def _mid_colour(cs: Any) -> Any:
    """ A representative colour for the legend: the middle level's """
    for get in (cs.get_edgecolor, cs.get_facecolor):
        c = np.asarray(get())
        if c.ndim == 2 and len(c):
            return tuple(c[len(c) // 2])
    return "C0"


def _proxy_line(ax, label: str, color: Any, lw: float, ls: Any) -> Any:
    """ A legend entry for what legend() can't read (ContourSets, mostly): an empty line """
    from matplotlib.lines import Line2D
    # add_artist, not add_line: the proxy has no data, and must not touch the data limits.
    return ax.add_artist(Line2D([], [], color=color, lw=lw, ls=ls, label=label))


def _proxy_patch(ax, L: _Region, *, edge: bool) -> Any:
    """ A legend swatch matching the fill: same face, hatch and boundary """
    from matplotlib.colors import to_rgba
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path
    p = PathPatch(Path(np.empty((0, 2))), facecolor=to_rgba(L.color, L.alpha),
                  edgecolor=L.color if edge else "none", lw=L.lw if edge else 0.0,
                  ls=L.ls, hatch=L.hatch, label=L.label)
    if L.hatch:
        p.set_hatchcolor(L.color)
    return ax.add_artist(p)


def _frame(ax, L: _Region) -> Any:
    """ Claim the domain in the data limits, even when nothing ends up shaded

    A constraint satisfied everywhere draws nothing; without this a plot of it alone
    would open on matplotlib's empty (0, 1) frame rather than the domain asked for.
    """
    if L.y is None:
        # 1-D: x only, and with the usual margins, like the graph it is overlaid on.
        ax.update_datalim([(L.x[0], 0.0), (L.x[-1], 0.0)], updatex=True, updatey=False)
        ax.autoscale_view(scaley=False)
        return None
    from matplotlib.patches import Rectangle
    x0, x1, y0, y1 = L.x[0], L.x[-1], L.y[0], L.y[-1]
    # An empty rectangle over the domain, sticky at its edges the way contour/contourf
    # make themselves: the domain is the frame, with no margin, whether or not anything
    # was shaded -- so "satisfied everywhere" frames exactly like "satisfied nowhere".
    r = Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="none", lw=0.0,
                  label="_nolegend_")
    r.sticky_edges.x[:] = [x0, x1]
    r.sticky_edges.y[:] = [y0, y1]
    ax.add_patch(r)
    ax.autoscale_view()          # add_patch updates the data limits but never rescales
    return r


def _fill_kw(L: _Region, zorder: float) -> dict[str, Any]:
    from matplotlib.colors import to_rgba
    return dict(facecolor=to_rgba(L.color, L.alpha), edgecolor="none", lw=0.0,
                hatch=L.hatch, zorder=zorder)


def _draw_1d(ax, L: _Region, zorder: float, out: list) -> None:
    x, v = L.x, L.v
    if L.fill is not None and v is not None:
        for lo, hi in _runs(x, v, _side(v, L.fill)):
            band = ax.axvspan(lo, hi, **_fill_kw(L, zorder))
            if L.hatch:
                band.set_hatchcolor(L.color)
            out.append(band)
    kw = {**dict(L.kw), "zorder": zorder}
    if L.boundary and v is not None:
        for r in _roots(x, v):
            out.append(ax.axvline(r, **{"color": L.color, "lw": L.lw, "ls": L.ls, **kw}))
    if isinstance(L, Feasible) and L.curve is not None:
        for r in _roots(x, L.curve):
            # The equality's roots, kept where every inequality holds there too.
            ok = True if v is None else np.interp(r, x, v) <= 0
            if ok:
                out.append(ax.axvline(r, **{"color": L.color, "lw": 2 * L.lw, "ls": "-", **kw}))


def _draw_2d(ax, L: _Region, zorder: float, out: list) -> None:
    from matplotlib.colors import to_rgba
    X, Y, v = L.x, L.y, L.v
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=_NO_LEVELS)
        # v can be nan throughout even when each g is not: two constraints defined on
        # disjoint halves of the domain leave no point where both can be judged.
        if L.fill is not None and v is not None and np.any(np.isfinite(v)):
            lo, hi = np.nanmin(v), np.nanmax(v)
            # contourf shades (l0, l1], the lowest band closed at both ends; the outer
            # level just has to clear the data, with room to spare at any magnitude.
            span = max(1.0, abs(lo), abs(hi))
            levels = None
            if L.fill == "fail" and hi > 0:
                levels = [0.0, hi + span]
            elif L.fill == "hold" and lo <= 0:
                levels = [lo - span, 0.0]
            if levels is not None:
                cs = ax.contourf(X, Y, v, levels=levels, colors=[to_rgba(L.color, L.alpha)],
                                 hatches=[L.hatch], zorder=zorder)
                cs.set_edgecolor("none")
                if L.hatch:
                    cs.set_hatchcolor(L.color)
                out.append(cs)
        if L.boundary and v is not None and _spans_zero(v):
            out.append(ax.contour(X, Y, v, levels=[0.0], **{
                "colors": [L.color], "linewidths": L.lw, "linestyles": L.ls,
                **dict(L.kw), "zorder": zorder}))
        if isinstance(L, Feasible) and L.curve is not None:
            E = L.curve
            if v is not None:
                with np.errstate(invalid="ignore"):
                    E = np.ma.masked_where(~(v <= 0), E)
            if _spans_zero(E):
                out.append(ax.contour(X, Y, E, levels=[0.0], **{
                    "colors": [L.color], "linewidths": 2 * L.lw, "linestyles": "-",
                    **dict(L.kw), "zorder": zorder}))


def _spans_zero(v: np.ndarray) -> bool:
    """ Whether the field reaches 0, so its zero contour is non-empty """
    a = np.ma.filled(np.ma.masked_invalid(v), np.nan)
    return bool(np.any(np.isfinite(a))) and np.nanmin(a) <= 0 <= np.nanmax(a)


@renders(_Region)
def _draw_region(ax, L: _Region) -> Drawn:
    # NOTE: no warp, the same as Contour and Heatmap.
    zorder = dict(L.kw).get("zorder", L.z)
    out: list[Any] = []
    (_draw_1d if L.y is None else _draw_2d)(ax, L, zorder, out)
    frame = _frame(ax, L)
    if frame is not None:
        out.append(frame)
    if L.label:
        if L.fill is not None:
            out.append(_proxy_patch(ax, L, edge=L.boundary))
        else:
            arc = isinstance(L, Feasible) and L.curve is not None
            out.append(_proxy_line(ax, L.label, L.color, 2 * L.lw if arc else L.lw,
                                   "-" if arc else L.ls))
    return Drawn(artists=tuple(out))
