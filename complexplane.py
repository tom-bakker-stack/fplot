""" Complex-plane layers: Argand axes, unit circle and roots of unity, phasors, OKLAB domain colouring """
#
# IMPORTANT (consumer contract): equal aspect is mandatory on this plane, or the unit
# circle renders as an ellipse and every angle it shows is a lie. Aspect lives in the
# parent Axes spec, so nothing in this module sets it -- callers must chain .equal()
# themselves. The domain-colouring renderer passes aspect="auto" to imshow for exactly
# this reason: imshow would otherwise silently force equal aspect behind the caller.
#
# Colour: OKLAB, not HSV. HSL/HSV phase maps are not perceptually uniform and produce
# visible colour streaking. Implemented from the published OKLAB formulation; no code
# is taken from the GPL-3.0 cplot package.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from ._registry import Drawn, renders
from ._sample import _backends
from ._spec import Layer, arr

# NOTE: eq=False throughout, matching _basic -- the generated __eq__ would compare
# ndarray fields elementwise and raise on the ambiguous truth value.

# Powers of two flanking the emphasised unit-modulus contour
_CONTOUR_K = (-3, -2, -1, 0, 1, 2, 3)


# ---------------------------------------------------------------- colour ----
def abs_scale(x: np.ndarray) -> np.ndarray:
    """ Default modulus -> lightness squash: 0 -> black, 1 -> mid, inf -> white """
    return x / (x + 1.0)


def _gamma(c: np.ndarray) -> np.ndarray:
    """ Linear sRGB -> sRGB transfer, safe for out-of-gamut negatives """
    cp = np.clip(c, 0.0, None)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * cp ** (1.0 / 2.4) - 0.055)


def oklab_to_srgb(L: Any, a: Any, b: Any) -> np.ndarray:
    """ OKLab -> sRGB clipped to [0,1], stacked on a trailing axis of size 3 """
    L = np.asarray(L, dtype=float)
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)

    l_ = L + 0.3963377774 * a + 0.2158037573 * b
    m_ = L - 0.1055613458 * a - 0.0638541728 * b
    s_ = L - 0.0894841775 * a - 1.2914855480 * b

    l, m, s = l_ ** 3, m_ ** 3, s_ ** 3

    R = 4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    G = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    B = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s

    return np.clip(_gamma(np.stack([R, G, B], axis=-1)), 0.0, 1.0)


def _contour_boost(r: np.ndarray, width: float, strength: float, unit_strength: float) -> np.ndarray:
    """ Smooth lightness bumps at |z| = 2^k, strongest on the unit circle """
    ok = np.isfinite(r) & (r > 0.0)
    u = np.log2(np.where(ok, r, 1.0))          # sentinel 1.0 keeps log2 off 0 and inf
    out = np.zeros(np.shape(u), dtype=float)
    for k in _CONTOUR_K:
        s = unit_strength if k == 0 else strength
        out = out + s * np.exp(-(((u - k) / width) ** 2))
    return np.where(ok, out, 0.0)              # zeros and poles get no contour


def complex_srgb(
    z             : Any,
    *,
    chroma        : float                              = 0.12,
    scaling       : Callable[[np.ndarray], np.ndarray] = abs_scale,
    contours      : bool                               = True,
    width         : float                              = 0.05,
    strength      : float                              = 0.22,
    unit_strength : float                              = 0.45,
    nan_rgb       : Sequence[float]                    = (0.5, 0.5, 0.5),
) -> np.ndarray:
    """ Domain-colour a complex array: arg -> OKLAB hue, modulus -> lightness, shape (...,3) """
    z = np.asarray(z)
    if not np.iscomplexobj(z):
        z = z.astype(complex)

    with np.errstate(all="ignore"):             # poles and 0/0 are expected here, not exceptional
        r  = np.abs(z)
        th = np.angle(z)

        # Pole takes precedence: 1/0 gives inf+nanj, whose angle is NaN but which is
        # a pole, not indeterminate. Only genuinely undefined samples fall through.
        pole = np.isinf(r)
        nan  = np.isnan(r) | (np.isnan(th) & ~pole)

        L = np.asarray(scaling(np.where(np.isfinite(r), r, 0.0)), dtype=float)
        L = np.where(pole, 1.0, L)
        L = np.where(nan, 0.0, L)
        L = np.clip(L, 0.0, 1.0)

        if contours:
            L = np.clip(L + _contour_boost(r, width, strength, unit_strength) * (1.0 - L), 0.0, 1.0)

        # Poles, NaNs and exact zeros carry no meaningful phase -- arg(0) is undefined --
        # so drop them onto the achromatic axis. This is what keeps a zero exactly black.
        c = np.where(nan | pole | (r == 0.0), 0.0, chroma)
        a = c * np.cos(np.where(np.isnan(th), 0.0, th))
        b = c * np.sin(np.where(np.isnan(th), 0.0, th))

        rgb = oklab_to_srgb(L, a, b)

    return np.where(np.asarray(nan)[..., None], np.asarray(nan_rgb, dtype=float), rgb)


def _ident(z: np.ndarray) -> np.ndarray:
    """ Identity map, the default domain-colouring subject """
    return z


def _grid(re: tuple[float, float], im: tuple[float, float], res: int | tuple[int, int]) -> np.ndarray:
    """ Complex sample grid, rows along the imaginary axis to suit origin='lower' """
    nx, ny = (res, res) if isinstance(res, int) else res
    X, Y = np.meshgrid(np.linspace(re[0], re[1], nx), np.linspace(im[0], im[1], ny))
    return X + 1j * Y


def domain_rgb(
    f   : Callable[[np.ndarray], Any] = _ident,
    re  : tuple[float, float]         = (-2.0, 2.0),
    im  : tuple[float, float]         = (-2.0, 2.0),
    res : int | tuple[int, int]       = 400,
    **kw: Any,
) -> np.ndarray:
    """ Evaluate f on a rectangle and return its domain colouring, shape (ny,nx,3) """
    Z = _grid(re, im, res)
    err = None
    for b in _backends():   # numpy first, then mlx / jax if loaded
        try:
            with np.errstate(all="ignore"):
                W = arr(f(b.to(Z)))
            return complex_srgb(W, **kw)
        except Exception as e:
            err = err or e
    raise err


# ---------------------------------------------------------------- layers ----

@dataclass(frozen=True, eq=False)
class Argand(Layer):
    """ Real axis horizontal, imaginary axis vertical, both through the origin """
    extent : float | None      = None    # None -> axis-spanning rules, no arrowheads
    ticks  : float | None      = None    # tick spacing; requires extent
    labels : bool              = True
    kw     : Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class UnitCircle(Layer):
    """ Circle of given radius, optionally with its n-th roots of unity marked """
    radius    : float             = 1.0
    n         : int               = 0        # 0 -> circle only
    labels    : str | None        = None     # "index" | "power" | "exp"
    circle_kw : Mapping[str, Any] = field(default_factory=dict)
    point_kw  : Mapping[str, Any] = field(default_factory=dict)
    warp      : np.ndarray | None = None     # set by Plot.transform(); a linear map on the plane


@dataclass(frozen=True, eq=False)
class Phasor(Layer):
    """ Arrow from the origin to w, optionally with an angle arc and a rotation """
    w     : complex            = 1 + 0j   # tip; named w because Layer.z is the zorder
    arc   : bool               = False
    arc_r : float | None       = None     # None -> 0.3 * |w|
    label : str | None         = None
    spin  : float              = 0.0      # turns swept across the animation
    kw    : Mapping[str, Any]  = field(default_factory=dict)
    warp  : np.ndarray | None  = None     # set by Plot.transform(); a linear map on the plane


@dataclass(frozen=True, eq=False)
class DomainColor(Layer):
    """ OKLAB domain colouring of f over a rectangle of the plane """
    f    : Callable[[np.ndarray], Any] = _ident
    re   : tuple[float, float]         = (-2.0, 2.0)
    im   : tuple[float, float]         = (-2.0, 2.0)
    res  : int | tuple[int, int]       = 400
    opts : Mapping[str, Any]           = field(default_factory=dict)


# ------------------------------------------------------------- renderers ----

@renders(Argand)
def _draw_argand(ax: Any, L: Argand) -> Drawn:
    # zorder rides inside the merged dict so a caller-supplied zorder= cannot collide.
    kw = {"color": "0.25", "linewidth": 1.0, "zorder": L.z, **dict(L.kw)}
    out: list[Any] = []

    if L.extent is None:
        out.append(ax.axhline(0.0, **kw))
        out.append(ax.axvline(0.0, **kw))
    else:
        e = float(L.extent)
        arrow = {"arrowstyle": "-|>", "color": kw["color"], "linewidth": kw["linewidth"]}
        for xy, xytext in (((e, 0.0), (-e, 0.0)), ((0.0, e), (0.0, -e))):
            out.append(ax.annotate("", xy=xy, xytext=xytext, arrowprops=arrow,
                                   zorder=kw["zorder"]))
        if L.ticks:
            d, t = float(L.ticks), 0.035 * e
            ks = np.arange(d, e, d)
            for k in np.concatenate([-ks[::-1], ks]):
                out.extend(ax.plot([k, k], [-t, t], **kw))
                out.extend(ax.plot([-t, t], [k, k], **kw))

    if L.labels:
        out.append(ax.annotate(r"$\mathrm{Re}$", xy=(0.99, 0.5), xycoords="axes fraction",
                               ha="right", va="bottom", zorder=L.z))
        out.append(ax.annotate(r"$\mathrm{Im}$", xy=(0.5, 0.99), xycoords="axes fraction",
                               ha="left", va="top", zorder=L.z))
    return Drawn(artists=tuple(out))


def _root_label(k: int, n: int, kind: str) -> str:
    """ Mathtext label for the k-th n-th root of unity """
    if kind == "index":
        return f"${k}$"
    if kind == "power":
        return r"$1$" if k == 0 else (r"$\omega$" if k == 1 else rf"$\omega^{{{k}}}$")
    return r"$1$" if k == 0 else rf"$e^{{2\pi i \cdot {k}/{n}}}$"


def _warp_pts(warp: np.ndarray | None, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ Push (x, y) arrays through the active .transform() matrix, if any """
    if warp is None:
        return x, y
    out = np.stack([x, y], axis=-1) @ warp.T
    return out[..., 0], out[..., 1]


@renders(UnitCircle)
def _draw_unit_circle(ax: Any, L: UnitCircle) -> Drawn:
    th = np.linspace(0.0, 2.0 * np.pi, 512)
    # A circle warped by a general linear map is an ellipse, so this samples the
    # circle pointwise and pushes each sample through, rather than special-casing.
    cx, cy = _warp_pts(L.warp, L.radius * np.cos(th), L.radius * np.sin(th))
    ckw = {"color": "0.4", "linewidth": 1.2, "zorder": L.z, **dict(L.circle_kw)}
    out = list(ax.plot(cx, cy, **ckw))

    if L.n:
        w = roots_of_unity(L.n, L.radius)
        wx, wy = _warp_pts(L.warp, w.real, w.imag)
        pkw = {"color": "C0", "zorder": L.z + 1, **dict(L.point_kw)}
        out.append(ax.scatter(wx, wy, **pkw))
        if L.labels:
            for k in range(L.n):
                px, py = wx[k] * 1.14, wy[k] * 1.14
                out.append(ax.annotate(_root_label(k, L.n, L.labels), xy=(px, py),
                                       ha="center", va="center", zorder=L.z + 2))
    return Drawn(artists=tuple(out))


@renders(Phasor)
def _draw_phasor(ax: Any, L: Phasor) -> Drawn:
    from matplotlib.patches import Arc, FancyArrowPatch   # kept local: the spec stays backend-free

    w = complex(L.w)
    r, th0 = abs(w), float(np.angle(w))
    tipx, tipy = _warp_pts(L.warp, np.array(w.real), np.array(w.imag))
    tipx, tipy = float(tipx), float(tipy)
    # zorder rides inside the merged dict; passing it alongside **kw would raise the
    # moment a caller supplies zorder= of their own.
    kw = {"arrowstyle": "-|>", "mutation_scale": 14, "color": "C3", "linewidth": 1.6,
          "zorder": L.z + 1, **dict(L.kw)}

    arrow = FancyArrowPatch((0.0, 0.0), (tipx, tipy), **kw)
    ax.add_patch(arrow)
    out: list[Any] = [arrow]

    arc = None
    if L.arc and r > 0.0:
        d = 2.0 * (L.arc_r if L.arc_r is not None else 0.3 * r)
        arc = Arc((0.0, 0.0), d, d, theta1=0.0, theta2=np.degrees(th0),
                  color=kw["color"], linewidth=1.0, zorder=kw["zorder"] - 1)
        ax.add_patch(arc)
        out.append(arc)

    txt = None
    if L.label:
        txt = ax.annotate(L.label, xy=(tipx * 1.1, tipy * 1.1),
                          ha="center", va="center", zorder=L.z + 2)
        out.append(txt)

    if not L.spin:
        return Drawn(artists=tuple(out))

    def upd(t: float) -> tuple[Any, ...]:
        """ Rotate the phasor through t of the full spin """
        ang = th0 + 2.0 * np.pi * L.spin * t
        tx, ty = _warp_pts(L.warp, np.array(r * np.cos(ang)), np.array(r * np.sin(ang)))
        tip = (float(tx), float(ty))
        arrow.set_positions((0.0, 0.0), tip)
        if arc is not None:
            arc.theta2 = float(np.degrees(ang))
        if txt is not None:
            txt.set_position((tip[0] * 1.1, tip[1] * 1.1))
        return tuple(out)

    return Drawn(artists=tuple(out), update=upd)


@renders(DomainColor)
def _draw_domain_color(ax: Any, L: DomainColor) -> Drawn:
    rgb = domain_rgb(L.f, L.re, L.im, L.res, **dict(L.opts))
    im = ax.imshow(
        rgb,
        extent=(L.re[0], L.re[1], L.im[0], L.im[1]),
        origin="lower",
        aspect="auto",              # never stomp the caller's aspect; they chain .equal()
        interpolation="nearest",
        zorder=L.z,
    )
    return Drawn(artists=(im,))


# ---------------------------------------------------------- constructors ----

def roots_of_unity(n: int, radius: float = 1.0) -> np.ndarray:
    """ The n-th roots of unity, exp(2*pi*i*k/n) for k in 0..n-1, scaled by radius """
    n = int(n)
    if n < 1:
        raise ValueError(f"roots_of_unity needs n >= 1, got {n}")
    return radius * np.exp(2j * np.pi * np.arange(n) / n)


def argand(extent: float | None = None, *, ticks: float | None = None,
           labels: bool = True, z: int = 0, **kw: Any) -> Argand:
    """ Argand axes through the origin; pair with .equal() on the chain """
    if extent is not None and extent <= 0:
        raise ValueError(f"argand extent must be positive, got {extent}")
    if ticks is not None:
        if ticks <= 0:
            raise ValueError(f"argand ticks must be positive, got {ticks}")
        if extent is None:
            raise ValueError("argand ticks require an explicit extent")
    return Argand(z=z, extent=extent, ticks=ticks, labels=labels, kw=kw)


def unit_circle(n: int = 0, *, radius: float = 1.0, labels: str | None = None,
                z: int = 0, point_kw: Mapping[str, Any] | None = None,
                warp: np.ndarray | None = None, **kw: Any) -> UnitCircle:
    """ Circle of the given radius, with its n-th roots of unity when n >= 1 """
    if radius <= 0:
        raise ValueError(f"unit_circle radius must be positive, got {radius}")
    if n < 0:
        raise ValueError(f"unit_circle n must be non-negative, got {n}")
    if labels is not None and labels not in ("index", "power", "exp"):
        raise ValueError(f"labels must be 'index', 'power', 'exp' or None, got {labels!r}")
    return UnitCircle(z=z, radius=float(radius), n=int(n), labels=labels,
                      circle_kw=kw, point_kw=dict(point_kw or {}), warp=warp)


def phasor(w: complex, *, arc: bool = False, arc_r: float | None = None,
           label: str | None = None, spin: float = 0.0, z: int = 0,
           warp: np.ndarray | None = None, **kw: Any) -> Phasor:
    """ Arrow from the origin to w; a non-zero spin makes it animatable """
    w = complex(w)
    if not (np.isfinite(w.real) and np.isfinite(w.imag)):
        raise ValueError(f"phasor needs a finite tip, got {w}")
    if arc_r is not None and arc_r <= 0:
        raise ValueError(f"phasor arc_r must be positive, got {arc_r}")
    if arc and warp is not None:
        raise ValueError(
            "phasor() arc= draws a circular angle sweep, which a general linear "
            "transform() does not preserve -- pass arc=False under an active transform"
        )
    return Phasor(z=z, w=w, arc=arc, arc_r=arc_r, label=label, spin=float(spin), kw=kw, warp=warp)


def domain_color(f: Callable[[np.ndarray], Any] = _ident,
                 re: tuple[float, float] = (-2.0, 2.0),
                 im: tuple[float, float] = (-2.0, 2.0),
                 res: int | tuple[int, int] = 400,
                 *, z: int = 0, **opts: Any) -> DomainColor:
    """ Domain colouring of f over the rectangle re x im """
    if not callable(f):
        raise TypeError(f"domain_color needs a callable, got {type(f).__name__}")
    nx, ny = (res, res) if isinstance(res, int) else res
    if nx < 2 or ny < 2:
        raise ValueError(f"domain_color res must be >= 2 on each axis, got {res}")
    if re[0] >= re[1] or im[0] >= im[1]:
        raise ValueError(f"domain_color needs increasing ranges, got re={re}, im={im}")
    return DomainColor(z=z, f=f, re=(float(re[0]), float(re[1])),
                       im=(float(im[0]), float(im[1])), res=res, opts=opts)


__all__ = [
    "abs_scale", "oklab_to_srgb", "complex_srgb", "domain_rgb", "roots_of_unity",
    "Argand", "UnitCircle", "Phasor", "DomainColor",
    "argand", "unit_circle", "phasor", "domain_color",
]
