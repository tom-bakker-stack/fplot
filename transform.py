""" Linear maps of the plane: warped grids, basis arrows, determinant and eigen overlays """
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

from ._basic import kwz
from ._registry import Drawn, renders
from ._spec import Layer

# CONVENTION, stated once and loudly: this module is COLUMN-VECTOR throughout.
# A point p is a column and its image is A @ p. Vectorised over a stack of points
# stored row-wise that is written `pts @ A.T`.
#
# This is the TRANSPOSE of manim's convention. manim stores points as rows and
# right-multiplies, `p @ A.T`, which is why its public `apply_matrix(M)` forwards to
# `apply_transposed_matrix(M.T)`. Porting a matrix from a manim scene therefore needs
# no change here (manim's user-facing argument is already column-convention), but
# porting code that touches `apply_transposed_matrix` directly does.

I2 = np.eye(2)
FLIP = np.array([[1.0, 0.0], [0.0, -1.0]])     # reflection across the x-axis

I_COLOR = "#3FA45B"    # i-hat
J_COLOR = "#E4572E"    # j-hat
POS_COLOR = "#4C72B0"  # det > 0, orientation preserved
NEG_COLOR = "#C44E52"  # det < 0, orientation reversed


# ---------------------------------------------------------------- decomposition

def polar(A: Any) -> tuple[np.ndarray, np.ndarray]:
    """ Polar factors of A as (U, P) with A = U @ P, U orthogonal and P symmetric psd """
    A = np.asarray(A, dtype=float)
    _check_2x2(A, "polar")
    W, S, Vt = np.linalg.svd(A)
    if S[-1] <= 1e-12 * max(S[0], 1.0) and np.linalg.det(W @ Vt) < 0.0:
        # A is singular, so its polar factor is NOT unique: the singular vector paired
        # with the zero singular value has a free sign. Pick the sign that makes U a
        # rotation, so a rank-deficient matrix does not acquire a spurious reflection.
        # Flipping that column is free -- it is scaled by S[-1] == 0 in the product.
        W = W.copy()
        W[:, -1] *= -1.0
    U = W @ Vt
    P = Vt.T @ np.diag(S) @ Vt
    return U, P


def angle_of(R: np.ndarray) -> float:
    """ Rotation angle in radians of a 2x2 rotation matrix """
    return float(np.arctan2(R[1, 0], R[0, 0]))


def rot(th: float) -> np.ndarray:
    """ Planar rotation by th radians """
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s], [s, c]], dtype=float)


def interpolator(A: Any, mode: str = "polar") -> Callable[[float], np.ndarray]:
    """ Build M(t) with M(0) = I and M(1) = A, for t in [0,1]

    mode='polar' (default) is the shortest-path animation. Factor A = U @ P, take the
    rotation angle th of U, and run R(t*th) @ ((1-t)I + t*P): the rotation is carried by
    the angle and only the symmetric stretch is lerped.

    mode='entrywise' is the naive (1-t)I + t*A and is NOT the default because it is wrong
    for rotation-like matrices. For A = -I (a rotation by pi) it degenerates to (1-2t)I,
    which is SINGULAR at t=0.5: the entire plane collapses onto a single point and the
    determinant passes through zero, staging a fake orientation reversal for a map that
    reverses nothing. Polar gets the same A right, sweeping a genuine 180 degree turn with
    det == 1 at every instant.

    det(A) < 0 is a separate and unavoidable case; see the note below on the flip factor.
    """
    A = np.asarray(A, dtype=float)
    _check_2x2(A, "interpolator")

    if mode == "entrywise":
        return lambda t: (1.0 - float(t)) * I2 + float(t) * A
    if mode != "polar":
        raise ValueError(f"mode must be 'polar' or 'entrywise', got {mode!r}")

    U, P = polar(A)

    if np.linalg.det(U) < 0.0:
        # det(A) < 0. GL(2,R) has two connected components and I sits in the other one,
        # so EVERY continuous path from I to A has det pass through zero -- by the
        # intermediate value theorem on a continuous det, since det(I) = +1 > 0 > det(A).
        # There is no reflection-free animation to be had; the only choice is where the
        # collapse happens and how ugly it is.
        #
        # Decision: split the orthogonal factor as U = R @ F with F = diag(1,-1) a fixed
        # reflection, then open the flip continuously as diag(1, 1-2t) while the rotation
        # R(t*th) runs alongside. The plane degenerates exactly ONCE, at t=0.5, and it
        # degenerates onto a LINE (the x-axis of the reflection frame) rather than onto a
        # point. That reads as the plane turning over, which is what a reflection is,
        # instead of imploding, which is what entrywise does to A = -I.
        Rf = U @ FLIP
        th = angle_of(Rf)

        def M_reflect(t: float) -> np.ndarray:
            t = float(t)
            F = np.array([[1.0, 0.0], [0.0, 1.0 - 2.0 * t]], dtype=float)
            return rot(t * th) @ F @ ((1.0 - t) * I2 + t * P)

        return M_reflect

    th = angle_of(U)

    def M(t: float) -> np.ndarray:
        t = float(t)
        return rot(t * th) @ ((1.0 - t) * I2 + t * P)

    return M


def is_singular(A: Any, tol: float = 1e-10) -> bool:
    """ True when A is rank deficient, tested on singular values rather than det """
    S = np.linalg.svd(np.asarray(A, dtype=float), compute_uv=False)
    return bool(S[-1] <= tol * max(S[0], 1.0))


def eigen_rays(A: Any, tol: float = 1e-9) -> tuple[np.ndarray, np.ndarray] | None:
    """ Real eigenpairs as (values, unit vectors as columns), or None when complex """
    A = np.asarray(A, dtype=float)
    _check_2x2(A, "eigen_rays")
    w, V = np.linalg.eig(A)
    if np.max(np.abs(w.imag)) > tol:
        return None
    w = w.real
    V = V.real
    V = V / np.linalg.norm(V, axis=0, keepdims=True)
    keep = [0]
    for k in range(1, V.shape[1]):
        # A defective matrix (a shear, say) reports two eigenvectors that are the same
        # ray up to sign. Drawing it twice is noise, so collapse near-parallel columns.
        if all(abs(abs(float(V[:, k] @ V[:, j])) - 1.0) > 1e-7 for j in keep):
            keep.append(k)
    return w[keep], V[:, keep]


def _check_2x2(A: np.ndarray, where: str) -> None:
    """ Reject anything that is not a planar matrix, at the call that supplied it """
    if A.shape != (2, 2):
        raise ValueError(f"{where}: expected a 2x2 matrix, got shape {A.shape}")
    if not np.all(np.isfinite(A)):
        raise ValueError(f"{where}: matrix contains non-finite entries")


# ---------------------------------------------------------------------- layers

@dataclass(frozen=True, eq=False)
class Grid(Layer):
    """ Static grey reference plane plus a dense foreground grid warped by A """
    A          : np.ndarray        = field(default_factory=lambda: np.eye(2))
    span       : float             = 12.0   # half-extent, deliberately >> the visible frame
    step       : float             = 1.0
    samples    : int               = 64     # points per line; the grid maps POINTWISE
    mode       : str               = "polar"
    background : bool              = True
    color      : str               = "#5B8FF9"
    bg_color   : str               = "#B0B0B0"
    width      : float             = 1.4
    bg_width   : float             = 0.8
    kw         : Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Basis(Layer):
    """ i-hat and j-hat arrows under A, with optional faded ghosts of their originals """
    A       : np.ndarray        = field(default_factory=lambda: np.eye(2))
    mode    : str               = "polar"
    ghost   : bool              = True
    label   : bool              = True
    width   : float             = 2.6
    head    : float             = 16.0
    kw      : Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Det(Layer):
    """ Image of the unit square, filled and labelled with |det| """
    A     : np.ndarray        = field(default_factory=lambda: np.eye(2))
    mode  : str               = "polar"
    label : bool              = True
    alpha : float             = 0.35
    kw    : Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class Eigen(Layer):
    """ Invariant rays of A, or a rotation annotation when the spectrum is complex """
    A      : np.ndarray        = field(default_factory=lambda: np.eye(2))
    span   : float             = 12.0
    label  : bool              = True
    color  : str               = "#9467BD"
    width  : float             = 1.8
    kw     : Mapping[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------ renderers

def _grid_points(span: float, step: float, samples: int) -> np.ndarray:
    """ (n_lines, samples, 2) densely sampled grid lines, ready for pointwise mapping """
    if span <= 0.0 or step <= 0.0:
        raise ValueError(f"grid needs span > 0 and step > 0, got span={span}, step={step}")
    if samples < 2:
        raise ValueError(f"grid needs samples >= 2 to map pointwise, got {samples}")
    c = np.arange(-span, span + 0.5 * step, step)
    s = np.linspace(-span, span, samples)
    C = np.repeat(c[:, None], samples, axis=1)
    S = np.tile(s, (len(c), 1))
    vert = np.stack([C, S], axis=-1)
    horz = np.stack([S, C], axis=-1)
    return np.concatenate([vert, horz], axis=0)


@renders(Grid)
def _draw_grid(ax, L: Grid) -> Drawn:
    A = np.asarray(L.A, dtype=float)
    _check_2x2(A, "grid")
    pts = _grid_points(L.span, L.step, L.samples)
    M = interpolator(A, L.mode)

    bg = []
    # A singular A collapses the image onto a line or a point. The grey pre-image is the
    # only thing left showing what the plane used to be, so it is forced on rather than
    # left to the caller -- and inv() is never called anywhere on this path.
    if L.background or is_singular(A):
        for p in pts:
            bg += ax.plot(p[:, 0], p[:, 1], color=L.bg_color, lw=L.bg_width,
                          alpha=0.55, zorder=L.z, solid_capstyle="butt")

    q = pts @ M(1.0).T
    fg = []
    for p in q:
        fg += ax.plot(p[:, 0], p[:, 1], **kwz(L, dz=1, color=L.color, lw=L.width,
                                              solid_capstyle="butt"))

    def update(t: float) -> tuple[Any, ...]:
        r = pts @ M(t).T
        for line, p in zip(fg, r):
            line.set_data(p[:, 0], p[:, 1])
        return tuple(fg)

    return Drawn(artists=tuple(bg + fg), update=update)


def _arrow(ax, v: np.ndarray, color: str, L: Basis, alpha: float, z: int) -> FancyArrowPatch:
    a = FancyArrowPatch((0.0, 0.0), (float(v[0]), float(v[1])),
                        **kwz(L, dz=z - L.z, arrowstyle="-|>", mutation_scale=L.head,
                              lw=L.width, color=color, alpha=alpha,
                              shrinkA=0.0, shrinkB=0.0))
    ax.add_patch(a)
    return a


@renders(Basis)
def _draw_basis(ax, L: Basis) -> Drawn:
    A = np.asarray(L.A, dtype=float)
    _check_2x2(A, "basis")
    M = interpolator(A, L.mode)

    ghosts = []
    if L.ghost:
        ghosts = [_arrow(ax, np.array([1.0, 0.0]), I_COLOR, L, 0.30, L.z),
                  _arrow(ax, np.array([0.0, 1.0]), J_COLOR, L, 0.30, L.z)]

    E = M(1.0)
    i_arrow = _arrow(ax, E[:, 0], I_COLOR, L, 1.0, L.z + 2)
    j_arrow = _arrow(ax, E[:, 1], J_COLOR, L, 1.0, L.z + 2)

    texts = []
    if L.label:
        texts = [ax.text(*_tip(E[:, 0]), r"$\hat{\imath}$", color=I_COLOR, zorder=L.z + 3),
                 ax.text(*_tip(E[:, 1]), r"$\hat{\jmath}$", color=J_COLOR, zorder=L.z + 3)]

    def update(t: float) -> tuple[Any, ...]:
        Mt = M(t)
        for a, v in ((i_arrow, Mt[:, 0]), (j_arrow, Mt[:, 1])):
            a.set_positions((0.0, 0.0), (float(v[0]), float(v[1])))
            # Shrink the head as a vector collapses, or the arrowhead survives a
            # transform that sent its vector to zero and draws a spike out of nothing.
            n = float(np.linalg.norm(v))
            a.set_mutation_scale(L.head * min(n / 0.35, 1.0))
        for txt, v in zip(texts, (Mt[:, 0], Mt[:, 1])):
            txt.set_position(_tip(v))
        return tuple(ghosts) + (i_arrow, j_arrow) + tuple(texts)

    return Drawn(artists=tuple(ghosts) + (i_arrow, j_arrow) + tuple(texts), update=update)


def _tip(v: np.ndarray) -> tuple[float, float]:
    """ Label anchor just past the tip of v """
    return float(v[0]) * 1.08 + 0.06, float(v[1]) * 1.08 + 0.06


_UNIT_SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])


@renders(Det)
def _draw_det(ax, L: Det) -> Drawn:
    A = np.asarray(L.A, dtype=float)
    _check_2x2(A, "det")
    M = interpolator(A, L.mode)

    def xy(Mt: np.ndarray) -> np.ndarray:
        return _UNIT_SQUARE @ Mt.T

    E = M(1.0)
    d = float(np.linalg.det(E))
    poly = Polygon(xy(E), closed=True, **kwz(L, facecolor=_det_color(d),
                                             edgecolor=_det_color(d), alpha=L.alpha))
    ax.add_patch(poly)

    label = None
    if L.label:
        label = ax.text(*_centroid(xy(E)), _det_text(d), ha="center", va="center",
                        zorder=L.z + 1)

    def update(t: float) -> tuple[Any, ...]:
        Mt = M(t)
        p = xy(Mt)
        dt = float(np.linalg.det(Mt))
        poly.set_xy(p)
        poly.set_facecolor(_det_color(dt))
        poly.set_edgecolor(_det_color(dt))
        if label is not None:
            label.set_position(_centroid(p))
            label.set_text(_det_text(dt))
        return (poly,) if label is None else (poly, label)

    return Drawn(artists=(poly,) if label is None else (poly, label), update=update)


def _det_color(d: float) -> str:
    """ Fill flips colour once the map reverses orientation """
    return NEG_COLOR if d < 0.0 else POS_COLOR


def _det_text(d: float) -> str:
    s = rf"$|\det| = {abs(d):.2f}$"
    return s + "\n" + r"$\mathrm{flipped}$" if d < 0.0 else s


def _centroid(p: np.ndarray) -> tuple[float, float]:
    m = p.mean(axis=0)
    return float(m[0]), float(m[1])


@renders(Eigen)
def _draw_eigen(ax, L: Eigen) -> Drawn:
    A = np.asarray(L.A, dtype=float)
    _check_2x2(A, "eigen")
    found = eigen_rays(A)

    if found is None:
        # Complex conjugate eigenvalues: the map has NO invariant real line, so there is
        # no ray to draw and drawing one would be a lie. Report the rotation carried by
        # the polar factor instead -- that is the real geometric content.
        U, _ = polar(A)
        th = np.degrees(angle_of(U if np.linalg.det(U) > 0.0 else U @ FLIP))
        txt = ax.text(0.02, 0.98, rf"$\mathrm{{complex\ spectrum}},\ \theta = {th:.1f}^\circ$",
                      **kwz(L, transform=ax.transAxes, ha="left", va="top", color=L.color))
        return Drawn(artists=(txt,))

    w, V = found
    art: list[Any] = []
    for k in range(V.shape[1]):
        v = V[:, k] * L.span
        art += ax.plot([-v[0], v[0]], [-v[1], v[1]],
                       **kwz(L, color=L.color, lw=L.width, ls="--"))
        if L.label:
            art.append(ax.text(v[0] * 0.55, v[1] * 0.55, rf"$\lambda = {w[k]:.2f}$",
                               color=L.color, zorder=L.z + 1))
    return Drawn(artists=tuple(art))


# ------------------------------------------------------- convenience constructors

def grid(A: Any = I2, **kw: Any) -> Grid:
    """ Warped foreground grid over a grey reference plane """
    return Grid(A=np.asarray(A, dtype=float), **kw)


def basis(A: Any = I2, **kw: Any) -> Basis:
    """ i-hat and j-hat arrows under A """
    return Basis(A=np.asarray(A, dtype=float), **kw)


def det(A: Any = I2, **kw: Any) -> Det:
    """ Filled image of the unit square, labelled with |det| """
    return Det(A=np.asarray(A, dtype=float), **kw)


def eigen(A: Any = I2, **kw: Any) -> Eigen:
    """ Invariant rays, or a rotation annotation for a complex spectrum """
    return Eigen(A=np.asarray(A, dtype=float), **kw)


def plane(A: Any = I2, *, mode: str = "polar", show_det: bool = True,
          show_eigen: bool = False, **kw: Any) -> tuple[Layer, ...]:
    """ The usual bundle: warped grid, basis arrows, and optionally det and eigen overlays """
    A = np.asarray(A, dtype=float)
    out: list[Layer] = [grid(A, mode=mode, **kw), basis(A, mode=mode)]
    if show_det:
        out.append(det(A, mode=mode))
    if show_eigen:
        out.append(eigen(A))
    return tuple(out)


__all__ = [
    "Grid", "Basis", "Det", "Eigen",
    "grid", "basis", "det", "eigen", "plane",
    "polar", "interpolator", "eigen_rays", "is_singular", "rot", "angle_of",
]
