""" Immutable plot specification: pure data, imports no plotting backend """
from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

#NOTE: Why is this not a lambda expression in the file it is used, i.e. builder.py?
def arr(x: Any) -> np.ndarray:
    """ Boundary coercion: numpy, jax, mlx, torch, lists, or any iterable of numbers """
    # Generators, map(), dict views: np.asarray would wrap them as one opaque object.
    if (isinstance(x, Iterable) and not isinstance(x, (Sequence, np.ndarray, str, bytes))
            and not hasattr(x, "__array__")):
        x = list(x)
    try:
        return np.asarray(x)
    except (TypeError, ValueError, RuntimeError):
        if hasattr(x, "tolist"):   # dtypes numpy can't read, e.g. mlx bfloat16
            return np.asarray(x.tolist())
        raise

@dataclass(frozen=True, eq=False)
class Layer:
    """ Base for every drawable layer; feature modules subclass and register a draw fn """
    # NOTE: eq=False is load-bearing. With the default eq=True this generates a z-only
    # __eq__/__hash__, and a subclass declaring eq=False INHERITS it rather than falling
    # back to identity -- so any two same-type layers at the same z would compare equal
    # and collide in a set, whatever their data. Keep eq=False here and on every subclass.
    z : int = 0

    def projection(self) -> str:
        """ "2d" or "3d": which kind of axes this layer draws on

        A plot is 3-D as soon as any of its layers is, and every layer then has to be;
        the renderer raises on a mix rather than silently dropping a dimension. Layers
        that genuinely work on either kind return "any".
        """
        return "2d"


@dataclass(frozen=True)
class Ticks:
    """ Explicit tick positions, optionally renamed """
    pos    : tuple[float, ...]        = ()
    labels : tuple[str, ...] | None   = None
    kw     : Mapping[str, Any]        = field(default_factory=dict)


@dataclass(frozen=True)
class Axes:
    """ Axis-level settings, applied once per figure """
    title   : str | None                    = None
    xlabel  : str | None                    = None
    ylabel  : str | None                    = None
    zlabel  : str | None                    = None   # 3-D plots only
    xlim    : tuple[float, float] | None    = None
    ylim    : tuple[float, float] | None    = None
    zlim    : tuple[float, float] | None    = None   # 3-D plots only
    view    : tuple[float, float] | None    = None   # (elev, azim) in degrees, 3-D only
    xticks  : Ticks | None                  = None
    yticks  : Ticks | None                  = None
    xscale  : str                           = "linear"
    yscale  : str                           = "linear"
    aspect  : str | float | None            = None
    grid    : bool                          = False
    grid_kw : Mapping[str, Any]             = field(default_factory=dict)
    legend  : bool                          = False
    spines  : bool                          = True   # False -> centred math axes


@dataclass(frozen=True)
class Theme:
    """ Figure-level rendering settings """
    figsize : tuple[float, float] = (6.4, 4.8)
    dpi     : int                 = 120
    fontset : str                 = "cm"    # mathtext fontset; see _text.resolve_fontset
    usetex  : bool                = False   # opt-in, probed and downgraded in _text
    style   : str | None          = None
    # .show() only: shrink a canvas bigger than the display, and scale the text with it.
    # Saved files ignore this -- output must not depend on the attached monitor.
    fit_screen : bool             = True


@dataclass(frozen=True)
class Anim:
    """ Present iff the spec is animated; t runs 0.0 -> 1.0 across frames """
    frames   : int   = 60
    fps      : int   = 30
    repeat   : bool  = True
    blit     : bool  = False   # NOTE: zorder is ignored by matplotlib under blitting
    ease     : str   = "smooth"  # "linear" | "smooth" (smoothstep)


@dataclass(frozen=True)
class Spec:
    """ The whole plot as data; every builder method returns a new one of these """
    layers : tuple[Layer, ...] = ()
    axes   : Axes              = field(default_factory=Axes)
    theme  : Theme             = field(default_factory=Theme)
    anim   : Anim | None       = None
    # Set by .transform(A): the linear map subsequently-added vectors, arrows, lines,
    # scatter points and complex-plane layers get pushed through, so they land in the
    # same warped picture as the transform's own grid instead of ignoring it.
    warp   : np.ndarray | None = None


def ease(t: float, kind: str) -> float:
    """ Map raw frame fraction to eased parameter in [0,1] """
    if kind == "linear":
        return t
    if kind == "smooth":
        return t * t * (3.0 - 2.0 * t)
    raise ValueError(f"unknown ease {kind!r}; expected 'linear' or 'smooth'")
