""" The interpreter: walks a Spec and is the only module that touches matplotlib """
from __future__ import annotations

import io
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Importing these populates the layer registry. _render is itself imported lazily from
# the builder terminals, so `import fplot` stays cheap and matplotlib loads on first draw.
from . import _basic, complexplane, transform  # noqa: F401
from ._registry import draw_fn
from ._spec import Anim, Spec, ease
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


def _apply_axes(ax, spec: Spec) -> None:
    a = spec.axes
    if a.title  is not None: ax.set_title(a.title)
    if a.xlabel is not None: ax.set_xlabel(a.xlabel)
    if a.ylabel is not None: ax.set_ylabel(a.ylabel)
    if a.xlim   is not None: ax.set_xlim(*a.xlim)
    if a.ylim   is not None: ax.set_ylim(*a.ylim)
    if a.aspect is not None: ax.set_aspect(a.aspect)
    ax.set_xscale(a.xscale)
    ax.set_yscale(a.yscale)
    if a.grid:
        ax.grid(True, **dict(a.grid_kw))
    if not a.spines:
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.spines["left"].set_position("zero")
        ax.spines["bottom"].set_position("zero")
    if a.legend:
        ax.legend()


def build(spec: Spec):
    """ Realise a Spec as (figure, animation|None). The animation must be kept alive """
    with plt.rc_context(_rc(spec)):
        if spec.theme.style:
            plt.style.use(spec.theme.style)
        fig, ax = plt.subplots()
        drawn = [draw_fn(L)(ax, L) for L in spec.layers]
        _apply_axes(ax, spec)

        anim = None
        updates = [d.update for d in drawn if d.update is not None]
        if spec.anim is not None and updates:
            anim = _animate(fig, spec.anim, updates, drawn)
        elif spec.anim is not None:
            raise ValueError(
                "animate() was called but no layer in this spec is animatable; "
                "only layers whose draw fn returns an update callable can move"
            )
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
    fig, anim = build(spec)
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
