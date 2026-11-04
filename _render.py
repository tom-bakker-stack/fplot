""" The interpreter: walks a Spec and is the only module that touches matplotlib """
from __future__ import annotations

import io
import warnings
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Importing these populates the layer registry. _render is itself imported lazily from
# the builder terminals, so `import fplot` stays cheap and matplotlib loads on first draw.
from . import _basic, _colors, _equation, _level, _screen, _surface, complexplane, transform  # noqa: F401
from ._registry import draw_fn
from ._spec import Anim, Spec, Theme, ease
from ._text import resolve_usetex


def _rc(spec: Spec) -> dict[str, Any]:
    """ rcParams derived from the theme, resolved against what this machine actually has """
    t = spec.theme
    return {
        "mathtext.fontset": t.fontset,
        "text.usetex":      resolve_usetex(t.usetex),
        "figure.figsize":   t.figsize,
        "figure.dpi":       t.dpi,
    }


def projection(spec: Spec) -> str:
    """ "3d" when any layer needs 3-D axes, else "2d"; raises on an impossible mix """
    kinds = {L: L.projection() for L in spec.layers}
    if "3d" not in kinds.values():
        flat = [k for k in ("zlabel", "zlim", "view") if getattr(spec.axes, k) is not None]
        if flat:
            raise ValueError(
                f"{', '.join(f'.{k}()' for k in flat)} only applies to a 3-D plot, and no "
                f"layer here is 3-D; add a .surface(), or give .line()/.scatter() a z="
            )
        return "2d"
    flat = sorted({type(L).__name__ for L, k in kinds.items() if k == "2d"})
    if flat:
        # Drawing a 2-D layer onto 3-D axes either raises deep inside matplotlib or
        # quietly pins it to z=0, neither of which is what the caller wrote.
        raise ValueError(
            f"this plot is 3-D, but {', '.join(flat)} only draw(s) in 2-D; give "
            f".line()/.scatter()/.text() a z=, or put the 2-D layers in their own "
            f"subplot with figure()"
        )
    if not spec.axes.spines:
        raise ValueError(".math_axes() has no meaning on a 3-D plot")
    return "3d"


def _subplot_kw(spec: Spec) -> dict[str, Any]:
    # computed_zorder=False: matplotlib otherwise depth-sorts whole artists, and an
    # optimiser's path drawn on a surface vanishes under it. Layer order then decides,
    # exactly as on a 2-D plot.
    return {"projection": "3d", "computed_zorder": False} if projection(spec) == "3d" else {}


def _apply_axes(ax, spec: Spec) -> None:
    a = spec.axes
    if a.title  is not None: ax.set_title(a.title)
    if a.xlabel is not None: ax.set_xlabel(a.xlabel)
    if a.ylabel is not None: ax.set_ylabel(a.ylabel)
    if a.zlabel is not None: ax.set_zlabel(a.zlabel)
    if a.xlim   is not None: ax.set_xlim(*a.xlim)
    if a.ylim   is not None: ax.set_ylim(*a.ylim)
    if a.zlim   is not None: ax.set_zlim(*a.zlim)
    if a.view   is not None: ax.view_init(elev=a.view[0], azim=a.view[1])
    if a.aspect is not None: ax.set_aspect(a.aspect)
    ax.set_xscale(a.xscale)
    ax.set_yscale(a.yscale)
    # AFTER the scales: set_xscale installs a fresh locator and formatter, so ticks
    # fixed before it would be silently thrown away.
    for axis, t in (("x", a.xticks), ("y", a.yticks)):
        if t is not None:
            setter = ax.set_xticks if axis == "x" else ax.set_yticks
            # set_xticks rejects styling kwargs unless labels are given; the builder
            # already refuses that combination, so passing kw straight through is safe.
            if t.labels is None:
                setter(list(t.pos))
            else:
                setter(list(t.pos), list(t.labels), **dict(t.kw))
    if a.grid:
        ax.grid(True, **dict(a.grid_kw))
    if not a.spines:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_position("zero")
        ax.spines["bottom"].set_position("zero")
    if a.legend:
        ax.legend()


# A window bigger than the display gets scaled down by the GUI, which shrinks every label
# with it -- so a grid that opens at 25x30in is unreadable however carefully it was laid
# out. Fitting the canvas to the screen up front keeps the window 1:1 instead.
_SCREEN_MARGIN = 0.90    # leave room for window chrome, the menu bar and a dock
_MIN_FONT_SCALE = 0.60   # a shrunk canvas scales its text too, but only down to legible


def _screen_fit(figsize: tuple[float, float], dpi: float) -> tuple[tuple[float, float], float]:
    """ Canvas shrunk to fit the display, and the font scale that goes with it

    Returns the figsize unchanged with scale 1.0 when it already fits, or when there is
    no display to measure -- so this is a no-op on a headless box rather than a guess.
    """
    px = _screen.screen_px()
    if px is None:
        return figsize, 1.0
    w, h = figsize
    room_w, room_h = px[0] / dpi * _SCREEN_MARGIN, px[1] / dpi * _SCREEN_MARGIN
    s = min(room_w / w, room_h / h, 1.0)     # only ever shrink; never inflate a small plot
    if s >= 1.0:
        return figsize, 1.0
    # Scaling the text by the same factor keeps the picture proportionally identical,
    # just smaller. The floor is where that stops being true: past it the labels would
    # be too small to read, so they keep their size and the axes give up the room.
    return (w * s, h * s), max(s, _MIN_FONT_SCALE)


def _scale_fonts(scale: float) -> None:
    """ Scale every text size by `scale`, relative to whatever is in force right now

    Called inside the rc_context and AFTER .style(), so it multiplies the style's own
    base size rather than overwriting it, and unwinds with the context. Only font.size
    needs setting: titles, tick labels and legends default to relative sizes ("large",
    "medium") that resolve against it.
    """
    if scale != 1.0:
        mpl.rcParams["font.size"] = mpl.rcParams["font.size"] * scale


def _layout(fig) -> None:
    """ Lay the figure out so titles, tick labels and colorbars stop colliding

    On by default, and it has to be: matplotlib's subplot gaps are a fixed FRACTION of
    the canvas, so on a grid the labels of one row run into the titles of the next no
    matter how large the figure gets. Only a layout pass, which measures the text,
    fixes that.
    """
    # tight_layout(), not the "constrained" engine, on purpose. constrained re-solves on
    # every draw, which is both slow and visibly jittery once artists start moving under
    # .animate(), and it divides by zero outright on the axes a .heatmap() colorbar
    # steals space from. This measures once, here, and freezes the geometry.
    with warnings.catch_warnings():
        # An over-constrained figure (equal aspect on a log scale, say) can leave no room
        # to lay out. matplotlib then warns and changes nothing -- which is exactly the
        # pre-layout behaviour, so there is no news to report about a default the caller
        # never asked for.
        warnings.filterwarnings("ignore", message="Tight layout not applied")
        fig.tight_layout()


def _bare(spec: Spec) -> bool:
    """ Nothing but layers that aren't data (equations): draw no axes, just the content """
    return bool(spec.layers) and not any(getattr(L, "chrome", True) for L in spec.layers)


def _fit_content(fig, drawn, spec: Spec) -> None:
    """ Shrink a bare plot's canvas to its content, unless the caller sized it

    An equation on the default 6.4x4.8in canvas is a small island in a sea of white, in
    the window and in a saved file. The default size is the signal: a .size() of
    anything else is kept exactly.
    """
    if spec.theme.figsize != Theme().figsize:
        return
    from ._equation import _renderer
    r = _renderer(fig)
    boxes = [a.get_window_extent(r) for d in drawn for a in d.artists]
    boxes = [b for b in boxes if b.width > 0 and b.height > 0]
    if not boxes:
        return
    w = (max(b.x1 for b in boxes) - min(b.x0 for b in boxes)) / fig.dpi
    h = (max(b.y1 for b in boxes) - min(b.y0 for b in boxes)) / fig.dpi
    pad = 0.35
    title = 0.45 if spec.axes.title else 0.0
    fig.set_size_inches(w + 2 * pad, h + 2 * pad + title)


def _draw_spec(ax, spec: Spec) -> tuple[list, list]:
    """ Draw one Spec's layers and axes settings onto ax; return (drawn, updates) """
    # Layers left without a colour get theirs here, where every layer -- and so every
    # colormap they have to stand out against -- is known.
    drawn = [draw_fn(L)(ax, L) for L in _colors.auto_colors(spec.layers)]
    _apply_axes(ax, spec)
    if _bare(spec):
        ax.set_axis_off()
    updates = [d.update for d in drawn if d.update is not None]
    if spec.anim is not None and not updates:
        raise ValueError(
            "animate() was called but no layer in this spec is animatable; "
            "only layers whose draw fn returns an update callable can move"
        )
    return drawn, updates


def build(spec: Spec, *, fit_screen: bool = False):
    """ Realise a Spec as (figure, animation|None). The animation must be kept alive """
    rc = _rc(spec)
    scale = 1.0
    if fit_screen and spec.theme.fit_screen:
        rc["figure.figsize"], scale = _screen_fit(rc["figure.figsize"], rc["figure.dpi"])
    with plt.rc_context(rc):
        if spec.theme.style:
            plt.style.use(spec.theme.style)
        _scale_fonts(scale)
        fig, ax = plt.subplots(subplot_kw=_subplot_kw(spec))
        drawn, updates = _draw_spec(ax, spec)
        if _bare(spec):
            _fit_content(fig, drawn, spec)
        _layout(fig)

        anim = None
        if spec.anim is not None:
            anim = _animate(fig, spec.anim, updates, drawn)
    return fig, anim


def _animate(fig, cfg: Anim, updates, drawn) -> FuncAnimation:
    artists = tuple(a for d in drawn for a in d.artists)

    def step(i: int):
        t = ease(i / max(cfg.frames - 1, 1), cfg.ease)
        for u in updates:
            u(t)
        return artists

    return FuncAnimation(
        fig, step, frames=cfg.frames, interval=1000.0 / cfg.fps,
        blit=cfg.blit, repeat=cfg.repeat,
    )


def show(spec: Spec) -> None:
    # fit_screen only on the interactive path: a saved file should not depend on which
    # monitor happened to be attached when it was written.
    fig, anim = build(spec, fit_screen=True)
    fig._fplot_anim = anim   # NOTE: FuncAnimation is garbage-collected without a live ref
    plt.show()


def save(spec: Spec, path: str, **kw) -> str:
    fig, anim = build(spec)
    if anim is not None and str(path).rsplit(".", 1)[-1].lower() in ("mp4", "gif", "webm"):
        anim.save(path, fps=spec.anim.fps, **kw)
    else:
        fig.savefig(path, **kw)
    plt.close(fig)
    return path


def to_png(spec: Spec) -> bytes:
    fig, _ = build(spec)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def to_html(spec: Spec) -> str | None:
    """ JS-animated HTML for notebooks; None when the spec is static """
    fig, anim = build(spec)
    if anim is None:
        plt.close(fig)
        return None
    html = anim.to_jshtml(fps=spec.anim.fps)
    plt.close(fig)
    return html


# --------------------------------------------------------------------- figures

def build_figure(specs: tuple[Spec, ...], grid: tuple[int, int],
                  figsize: tuple[float, float] | None, dpi: int | None,
                  *, fit_screen: bool = False):
    """ Realise a grid of Specs, one per subplot, as (figure, animation|None) """
    rows, cols = grid
    # rcParams (mathtext fontset, usetex, style) are figure-global in matplotlib, so
    # they cannot vary per subplot; the first subplot's theme sets them for the figure.
    # figsize/dpi are Figure-level settings and override whatever the first theme carries.
    rc = _rc(specs[0])
    if figsize is not None:
        rc["figure.figsize"] = figsize
    if dpi is not None:
        rc["figure.dpi"] = dpi
    scale = 1.0
    if fit_screen and specs[0].theme.fit_screen:
        rc["figure.figsize"], scale = _screen_fit(rc["figure.figsize"], rc["figure.dpi"])

    with plt.rc_context(rc):
        if specs[0].theme.style:
            plt.style.use(specs[0].theme.style)
        _scale_fonts(scale)
        # add_subplot per cell rather than plt.subplots(rows, cols): projection is fixed
        # when an axes is created, and each subplot picks its own -- a 3-D surface can
        # sit next to its 2-D contour map.
        fig = plt.figure()
        flat = [fig.add_subplot(rows, cols, i + 1,
                                **(_subplot_kw(specs[i]) if i < len(specs) else {}))
                for i in range(rows * cols)]
        for ax in flat[len(specs):]:
            ax.set_visible(False)   # unused cells when the grid outsizes the plot count

        all_drawn: list = []
        all_updates: list = []
        anim_cfg: Anim | None = None
        for ax, spec in zip(flat, specs):
            drawn, updates = _draw_spec(ax, spec)
            all_drawn.extend(drawn)
            if spec.anim is not None:
                if anim_cfg is not None and (spec.anim.frames, spec.anim.fps, spec.anim.ease) != \
                        (anim_cfg.frames, anim_cfg.fps, anim_cfg.ease):
                    raise ValueError(
                        "every animated subplot in a Figure must share the same "
                        "frames/fps/ease; call .animate() identically on each"
                    )
                anim_cfg = spec.anim
                all_updates.extend(updates)

        _layout(fig)
        anim = None if anim_cfg is None else _animate(fig, anim_cfg, all_updates, all_drawn)
    return fig, anim


def show_figure(specs: tuple[Spec, ...], grid: tuple[int, int],
                figsize: tuple[float, float] | None, dpi: int | None) -> None:
    fig, anim = build_figure(specs, grid, figsize, dpi, fit_screen=True)
    fig._fplot_anim = anim   # NOTE: FuncAnimation is garbage-collected without a live ref
    plt.show()


def save_figure(specs: tuple[Spec, ...], grid: tuple[int, int],
                figsize: tuple[float, float] | None, fig_dpi: int | None, path: str, **kw) -> str:
    # fig_dpi, not dpi: savefig's own dpi= arrives in **kw and must not collide with it.
    fig, anim = build_figure(specs, grid, figsize, fig_dpi)
    if anim is not None and str(path).rsplit(".", 1)[-1].lower() in ("mp4", "gif", "webm"):
        anim_fps = next(s.anim.fps for s in specs if s.anim is not None)
        anim.save(path, fps=anim_fps, **kw)
    else:
        fig.savefig(path, **kw)
    plt.close(fig)
    return path
