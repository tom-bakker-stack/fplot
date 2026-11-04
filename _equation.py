""" Typeset equations: LaTeX source in, rendered display math out, aligned on & like TeX

mathtext has no environments -- `\\begin{align}` raises -- so multi-line, aligned display
math is emulated here: the source is split into rows on `\\\\` and into cells on `&`, each
cell is typeset on its own, and the cells are placed in TeX's align layout, columns
alternating right- and left-aligned so `a &= b` lines up on its `=` across rows.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from ._registry import Drawn, renders
from ._spec import Layer
from ._text import _parse, math_segments

# Display-math wrappers pasted straight from a .tex file. Stripping them is what lets a
# block copied out of lecture notes render as is. Matrix environments are deliberately
# NOT here: they would leave `&` cells that mean something else, so they fall through to
# mathtext and raise its own error, pointing at \substack.
_ENVS = ("align", "aligned", "alignat", "equation", "gather", "gathered", "multline",
         "split", "eqnarray", "displaymath", "math")
_ENV = re.compile(r"\\(begin|end)\{(?:%s)\*?\}(?:\{\d+\})?" % "|".join(_ENVS))
_JUNK = re.compile(r"\\(?:label|tag)\*?\{[^{}]*\}|\\(?:nonumber|notag)\b")
_FENCES = ((r"\[", r"\]"), ("$$", "$$"), (r"\(", r"\)"))


def _split(s: str, sep: str) -> list[str]:
    """ Split on sep only at brace depth 0, so \\substack{a \\\\ b} and {x & y} survive """
    out, depth, i, start = [], 0, 0, 0
    while i < len(s):
        if s.startswith(sep, i) and depth == 0:
            out.append(s[start:i])
            i += len(sep)
            start = i
            continue
        c = s[i]
        if c == "\\" and not s.startswith(sep, i):
            i += 2                      # an escaped char, \{ \} \& \\ -- never structure
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth = max(depth - 1, 0)
        i += 1
    out.append(s[start:])
    return out


def _display(c: str) -> str:
    r""" Display style: a top-level \frac becomes \dfrac, full size, as TeX sets it

    mathtext typesets everything in text style, so a fraction in an equation comes out
    at subscript size. Only depth-0 fractions are promoted -- TeX's display style drops
    back to text style inside a fraction, and so does this.
    """
    out, depth, i = [], 0, 0
    while i < len(c):
        if c.startswith("\\frac", i) and depth == 0 and not c[i + 5:i + 6].isalpha():
            out.append("\\dfrac")
            i += 5
            continue
        ch = c[i]
        if ch == "\\":
            out.append(c[i:i + 2])
            i += 2
            continue
        depth += ch == "{"
        depth -= ch == "}" and depth > 0
        out.append(ch)
        i += 1
    return "".join(out)


def _unwrap(s: str) -> str:
    """ Drop environment wrappers, \\[ \\] / $$ fences, and \\label/\\tag/\\nonumber """
    s = _JUNK.sub("", _ENV.sub("", s)).strip()
    for a, b in _FENCES:
        if s.startswith(a) and s.endswith(b) and len(s) >= len(a) + len(b):
            s = s[len(a):len(s) - len(b)].strip()
    return s


def rows(eq: str | Iterable[str], delim: str | None = None, *, where: str) -> tuple[tuple[str, ...], ...]:
    """ Source -> rows of cells, each cell a ready-to-draw string, validated

    Rows always break on TeX's `\\\\` -- at brace depth 0 it can mean nothing else. On
    top of that, delim=None breaks on newlines too, and a delim string breaks on that
    instead, newlines then being plain whitespace so one long equation can span several
    source lines. An iterable is one row per item, each split the same way. Every row
    is split into cells on `&`.

    A cell with no `$` in it is LaTeX source and gets wrapped as math. A row that
    already contains `$...$` is read as text with inline math -- "where $x > 0$" --
    and left alone.
    """
    if isinstance(eq, str):
        items = [eq]
    else:
        items = list(eq)
        bad = [type(e).__name__ for e in items if not isinstance(e, str)]
        if bad:
            raise TypeError(f"{where}: expected a str or an iterable of str, got items of type {bad[0]}")
    if delim is not None and (not isinstance(delim, str) or not delim):
        raise ValueError(f"{where}: delim must be a non-empty string, got {delim!r}")

    lines: list[str] = []
    for item in items:
        item = _unwrap(item)
        sep = "\n" if delim is None else delim
        parts = [p for chunk in _split(item, "\\\\") for p in _split(chunk, sep)]
        lines += [_unwrap(p) for p in parts]
    # Whitespace runs collapse to one space, as in TeX -- mathtext rejects a raw newline.
    lines = [ln for ln in (" ".join(ln.split()) for ln in lines) if ln]
    if not lines:
        raise ValueError(f"{where}: nothing to typeset in {eq!r}")

    out = []
    for ln in lines:
        if math_segments(ln):
            # Already text with inline $...$; validate each span and keep it as one cell.
            for seg in math_segments(ln):
                _parse(seg, s=ln, where=where)
            out.append((ln,))
            continue
        cells = [c.strip() for c in _split(ln, "&")]
        row = []
        for k, c in enumerate(cells):
            if k % 2 == 1:
                # TeX's align puts an empty group before the right-hand cell, so a
                # leading `=` keeps its relation spacing instead of hugging the edge.
                c = "{}" + c
            if c and c != "{}":
                c = _display(c)
                _parse(c, s=ln, where=where)
                row.append(f"${c}$")
            else:
                row.append("")
        out.append(tuple(row))
    return tuple(out)


@dataclass(frozen=True, eq=False)
class Equation(Layer):
    """ A block of display math, placed in axes coordinates """
    rows    : tuple[tuple[str, ...], ...] = ()
    at      : tuple[float, float]         = (0.5, 0.5)   # axes fraction of the anchor
    ha      : str                         = "center"     # block anchor, and row alignment without &
    va      : str                         = "center"
    size    : float                       = 18.0         # font size in points
    spacing : float                       = 0.45         # gap between rows, in units of size
    color   : str | None                  = None
    kw      : Mapping[str, Any]           = field(default_factory=dict)

    # An equation is not data: a plot of nothing but equations draws no axes at all.
    chrome = False


def equation(eq: str | Iterable[str], *, delim: str | None = None,
             at: tuple[float, float] = (0.5, 0.5), ha: str = "center", va: str = "center",
             size: float = 18.0, spacing: float = 0.45, color: str | None = None,
             z: int = 0, **kw: Any) -> Equation:
    """ Build an Equation layer; see Plot.equation """
    where = "equation()"
    if ha not in ("left", "center", "right"):
        raise ValueError(f"{where}: ha must be 'left', 'center' or 'right', got {ha!r}")
    if va not in ("top", "center", "bottom"):
        raise ValueError(f"{where}: va must be 'top', 'center' or 'bottom', got {va!r}")
    if not size > 0:
        raise ValueError(f"{where}: size must be positive, got {size}")
    if not spacing >= 0:
        raise ValueError(f"{where}: spacing must be >= 0, got {spacing}")
    x, y = (float(v) for v in at)
    return Equation(z=z, rows=rows(eq, delim, where=where), at=(x, y), ha=ha, va=va,
                    size=float(size), spacing=float(spacing), color=color, kw=kw)


def _renderer(fig):
    """ A renderer to measure text with, on any canvas """
    try:
        return fig.canvas.get_renderer()
    except AttributeError:
        return fig._get_renderer()


@renders(Equation)
def _draw_equation(ax, L: Equation) -> Drawn:
    from matplotlib.transforms import ScaledTranslation

    fig = ax.figure
    r = _renderer(fig)
    pt = 72.0 / fig.dpi                      # display pixels -> points
    kw = {"fontsize": L.size, "zorder": L.z, **({"color": L.color} if L.color else {}),
          **dict(L.kw)}

    # Typeset every cell once, at the origin, to measure it. Offsets are then kept in
    # POINTS from an axes-fraction anchor, so the block keeps its shape through the
    # layout pass, a resized window and savefig(dpi=...) alike.
    base_px = ax.transAxes.transform((0, 0))[1]
    metrics = []                             # per row: (text, width, ascent, descent) in pt
    for row in L.rows:
        m = []
        for c in row:
            t = ax.text(0, 0, c, transform=ax.transAxes, va="baseline", **kw)
            b = t.get_window_extent(r)
            if c:
                m.append((t, b.width * pt, (b.y1 - base_px) * pt, (base_px - b.y0) * pt))
            else:
                m.append((t, 0.0, 0.0, 0.0))      # an empty align cell, `&= x`
        metrics.append(m)

    ncol = max(len(row) for row in metrics)
    widths = [max((m[k][1] for m in metrics if k < len(m)), default=0.0) for k in range(ncol)]
    em = L.size
    # Columns come in pairs, right | left, meeting at the alignment point. Pairs are set
    # apart by 2em, as TeX's align does.
    left = []
    x = 0.0
    for k, w in enumerate(widths):
        if k and k % 2 == 0:
            x += 2.0 * em
        left.append(x)
        x += w
    W = x
    aligned = ncol > 1

    asc = [max((a for _, _, a, _ in m), default=0.0) or 0.7 * em for m in metrics]
    dsc = [max((d for _, _, _, d in m), default=0.0) or 0.2 * em for m in metrics]
    gap = L.spacing * em
    baselines = []
    y = 0.0
    for i in range(len(metrics)):
        y -= asc[i] if i == 0 else dsc[i - 1] + gap + asc[i]
        baselines.append(y)
    H = -(baselines[-1] - dsc[-1])            # block runs from y=0 down to -H

    dx0 = {"left": 0.0, "center": -W / 2, "right": -W}[L.ha]
    dy0 = {"top": 0.0, "center": H / 2, "bottom": H}[L.va]

    artists = []
    for i, m in enumerate(metrics):
        for k, (t, w, _, _) in enumerate(m):
            if aligned:
                ha = "right" if k % 2 == 0 else "left"
                xk = left[k] + (widths[k] if k % 2 == 0 else 0.0)
            else:
                ha = L.ha
                xk = {"left": 0.0, "center": W / 2, "right": W}[L.ha]
            t.set_horizontalalignment(ha)
            t.set_position(L.at)
            off = ScaledTranslation((dx0 + xk) / 72.0, (dy0 + baselines[i]) / 72.0,
                                    fig.dpi_scale_trans)
            t.set_transform(ax.transAxes + off)
            artists.append(t)
    return Drawn(artists=tuple(artists))
