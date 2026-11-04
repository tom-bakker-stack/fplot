""" fplot.help(): every chain method, its parameters, and one line on what it does

Generated from the code -- signatures by inspect, descriptions from the first docstring
line -- so it cannot drift from the API. Only the grouping is written by hand, and a test
fails when a public method is missing from it.
"""
from __future__ import annotations

import inspect
import shutil
import textwrap
from typing import Any, Callable

# (section, [(owner, name)]). owner is "" for module-level functions, "Plot"/"Figure"
# for methods, shown with a leading dot because they are links in a chain.
SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Start",               ("plot", "figure", "help")),
    ("Data",                (".line", ".scatter", ".hist", ".heatmap", ".text", ".vline",
                             ".hline")),
    ("Functions",           (".fn",)),
    ("Fields and optimisation", (".contour", ".constraint", ".feasible")),
    ("3-D",                 (".surface", ".zlabel", ".zlim", ".view")),
    ("Equations",           (".equation",)),
    ("Vectors and the plane", (".arrow", ".vector", ".transform")),
    ("Complex plane",       (".argand", ".unit_circle", ".phasor", ".domain_color")),
    ("Axes",                (".title", ".xlabel", ".ylabel", ".labels", ".xlim", ".ylim",
                             ".xticks", ".yticks", ".logx", ".logy", ".grid", ".legend",
                             ".aspect", ".equal", ".math_axes")),
    ("Theme",               (".size", ".dpi", ".mathfont", ".usetex", ".style",
                             ".fit_screen")),
    ("Animation",           (".animate",)),
    ("Output",              (".show", ".save", ".figure")),
    ("Extending",           (".add",)),
    ("Figure  (a grid of plots: figure(p1, p2, ...))",
                            ("Figure.add", "Figure.shape", "Figure.size", "Figure.dpi",
                             "Figure.show", "Figure.save", "Figure.figure")),
)

# Builder methods that hand **kw on to a factory: their real options live there, so
# they are shown inline instead of a bare **kw.
def _forwards() -> dict[str, tuple[Callable, frozenset[str]]]:
    from . import _level, _surface
    from . import complexplane as cx
    skip = frozenset({"X", "Y", "Z", "g", "gs", "domain", "res", "f", "re", "im", "w",
                      "n", "extent", "warp"})
    return {
        "surface":      (_surface.surface, skip),
        "contour":      (_level.contour, skip),
        "constraint":   (_level.constraint, skip),
        "feasible":     (_level.feasible, skip),
        "argand":       (cx.argand, skip),
        "unit_circle":  (cx.unit_circle, skip),
        "phasor":       (cx.phasor, skip),
        "domain_color": (cx.domain_color, skip),
    }


def _default(v: Any) -> str:
    r = repr(v)
    # A sentinel reprs as "<object at 0x...>": it means the value is worked out from the
    # other arguments (constraint's shade= follows its op=), so say that instead.
    return "auto" if r.startswith("<") else r


def _param(p: inspect.Parameter) -> str:
    if p.kind is p.VAR_POSITIONAL:
        return f"*{p.name}"
    if p.kind is p.VAR_KEYWORD:
        return f"**{p.name}"
    return p.name if p.default is p.empty else f"{p.name}={_default(p.default)}"


def params(fn: Callable, name: str) -> list[str]:
    """ ["a", "b=1", "*", "c=2", "**kw"]: annotations dropped, forwarded options inlined """
    params = [p for p in inspect.signature(fn).parameters.values() if p.name != "self"]
    fwd = _forwards().get(name)
    if fwd is not None:
        factory, skip = fwd
        have = {p.name for p in params}
        extra = [p for p in inspect.signature(factory).parameters.values()
                 if p.kind is p.KEYWORD_ONLY and p.name not in skip | have]
        # The factory's options go where **kw was, and **kw stays last: it still
        # forwards whatever is left to matplotlib.
        var = [p for p in params if p.kind is p.VAR_KEYWORD]
        params = [p for p in params if p.kind is not p.VAR_KEYWORD] + extra + var
    out, star = [], False
    for p in params:
        if p.kind is p.KEYWORD_ONLY and not star:
            out.append("*")
            star = True
        if p.kind is p.VAR_POSITIONAL:
            star = True
        out.append(_param(p))
    return out


def signature(fn: Callable, name: str, label: str | None = None, width: int = 10**6) -> list[str]:
    """ label(a, b=1, ...) as lines of at most width, broken between parameters only """
    head = f"{label or name}("
    ps = params(fn, name)
    lines, cur = [], head
    for k, p in enumerate(ps):
        piece = p + (", " if k < len(ps) - 1 else ")")
        if len(cur) + len(piece.rstrip()) > width and cur.strip() != head:
            lines.append(cur.rstrip())
            cur = " " * len(head)
        cur += piece
    if not ps:
        cur += ")"
    lines.append(cur)
    return lines


def _resolve(entry: str):
    """ ".line" -> Plot.line, "Figure.add" -> Figure.add, "plot" -> fplot.plot """
    import fplot
    if entry.startswith("."):
        return entry, getattr(fplot.Plot, entry[1:]), entry[1:]
    if "." in entry:
        cls, meth = entry.split(".")
        return "." + meth, getattr(getattr(fplot, cls), meth), meth
    return entry, getattr(fplot, entry), entry


def _summary(fn: Callable) -> str:
    doc = inspect.getdoc(fn) or ""
    return doc.strip().splitlines()[0] if doc.strip() else ""


def text(topic: str | None = None, width: int | None = None) -> str:
    """ The help listing as a string; topic filters by method or section name """
    if width is None:
        width = min(shutil.get_terminal_size((100, 24)).columns, 100)
    t = None if topic is None else topic.lower().lstrip(".")
    lines: list[str] = []
    hits: list[tuple[str, Callable]] = []
    for section, entries in SECTIONS:
        block = []
        for entry in entries:
            label, fn, name = _resolve(entry)
            if t is not None and t not in section.lower() and t not in name.lower():
                continue
            hits.append((label, fn))
            block += ["  " + ln for ln in signature(fn, name, label, width - 2)]
            desc = _summary(fn)
            if desc:
                block += textwrap.wrap(desc, width - 6, initial_indent="      ",
                                       subsequent_indent="      ")
        if block:
            lines += ["", section, *block]
    if not hits:
        return f"fplot.help: nothing matches {topic!r}; call fplot.help() for everything"
    if len(hits) == 1:
        # One match: the whole docstring is short enough to be worth showing.
        doc = inspect.getdoc(hits[0][1]) or ""
        rest = doc.strip().split("\n", 1)[1:] if doc.strip() else []
        if rest and rest[0].strip():
            lines += ["", textwrap.indent(textwrap.dedent(rest[0]).strip("\n"), "      ")]
    head = [] if topic is None else None
    if head is not None:
        for para in ("fplot -- every method returns a new Plot; chain them, end with "
                     ".show() / .save().", "**kw is passed on to the matplotlib call underneath."):
            head += textwrap.wrap(para, width)
    return "\n".join((head or []) + lines).lstrip("\n") + "\n"


def help(topic: str | None = None) -> None:
    """ Print every method with its parameters and a one-line description

    fplot.help()               everything, grouped by what it is for
    fplot.help("surface")      just the matching methods or section, with full docs
    """
    print(text(topic), end="")
