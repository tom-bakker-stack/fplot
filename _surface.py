""" 3-D surfaces with a mesh drawn on, and their renderer """
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from ._registry import Drawn, renders
from ._spec import Layer
from ._text import check_math

# Mesh lines per direction for mesh=True. Independent of the sampling: a 60x60 or a
# 200x200 surface both get ~this many lines, so a finer res= smooths the faces without
# turning the mesh to solid ink. A grid with fewer sample lines than this gets one mesh
# line per sample line -- the classic "surf" look of a small data matrix.
MESH_LINES = 16

# Default mesh ink: dark and translucent, so it reads on both ends of a colormap
# without competing with the colours underneath.
MESH_COLOR = (0.0, 0.0, 0.0, 0.45)
MESH_LW    = 0.6


@dataclass(frozen=True, eq=False)
class Surface(Layer):
    """ z = f(x, y) -- or any parametric X, Y, Z grid -- as shaded faces with a mesh on top """
    X          : np.ndarray        = field(default_factory=lambda: np.empty((0, 0)))
    Y          : np.ndarray        = field(default_factory=lambda: np.empty((0, 0)))
    Z          : np.ndarray        = field(default_factory=lambda: np.empty((0, 0)))
    cmap       : str               = "viridis"
    color      : Any               = None      # a solid colour instead of the colormap
    mesh       : int               = MESH_LINES   # lines per direction; 0 = none
    mesh_color : Any               = None      # None -> MESH_COLOR, or the cmap when wireframe
    mesh_lw    : float             = MESH_LW
    wireframe  : bool              = False     # the mesh alone, no faces
    alpha      : float | None      = None
    shade      : bool              = True
    vmin       : float | None      = None
    vmax       : float | None      = None
    colorbar   : bool              = False
    cbar_label : str | None        = None
    label      : str | None        = None
    grow       : bool              = False     # animate: rise from flat to full height
    kw         : Mapping[str, Any] = field(default_factory=dict)

    def projection(self) -> str:
        return "3d"


def surface(X: np.ndarray, Y: np.ndarray, Z: np.ndarray, *, cmap: str = "viridis",
            color: Any = None, mesh: bool | int = True, mesh_color: Any = None,
            mesh_lw: float = MESH_LW, wireframe: bool = False, alpha: float | None = None,
            shade: bool = True, vmin: float | None = None, vmax: float | None = None,
            colorbar: bool = False, cbar_label: str | None = None,
            label: str | None = None, grow: bool = False, z: int = 0,
            **kw: Any) -> Surface:
    """ Build the Surface layer from a normalised field; see _sample.field2 """
    where = "surface()"
    X, Y, Z = (np.asarray(a, dtype=float) for a in (X, Y, Z))
    if X.ndim == 1 and Y.ndim == 1:
        X, Y = np.meshgrid(X, Y)
    if not (X.shape == Y.shape == Z.shape) or Z.ndim != 2:
        raise ValueError(f"{where}: X, Y and Z must share one 2-D shape, got "
                         f"{X.shape}, {Y.shape} and {Z.shape}")
    ny, nx = Z.shape
    if ny < 2 or nx < 2:
        raise ValueError(f"{where}: a surface needs at least a 2x2 grid of points, got {Z.shape}")

    # mesh: bool first -- True is also an int, and must not mean "one line".
    if isinstance(mesh, (bool, np.bool_)):
        n_mesh = MESH_LINES if mesh else 0
    elif isinstance(mesh, (int, np.integer)):
        if mesh < 2:
            raise ValueError(f"{where}: mesh= is a line count per direction and needs at "
                             f"least 2 (the two edges); pass mesh=False for none, got {mesh}")
        n_mesh = int(mesh)
    else:
        raise TypeError(f"{where}: mesh= takes True, False or a line count, got {mesh!r}")
    if wireframe and n_mesh == 0:
        raise ValueError(f"{where}: wireframe=True draws only the mesh, so it can't take mesh=False")

    mesh_lw = float(mesh_lw)
    if not (np.isfinite(mesh_lw) and mesh_lw > 0):
        raise ValueError(f"{where}: mesh_lw must be a positive width, got {mesh_lw}")
    if alpha is not None:
        alpha = float(alpha)
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"{where}: alpha must be in [0, 1], got {alpha}")
    if vmin is not None and vmax is not None and not float(vmin) < float(vmax):
        raise ValueError(f"{where}: needs vmin < vmax, got vmin={vmin}, vmax={vmax}")
    if cbar_label is not None and not colorbar:
        raise ValueError(f"{where}: cbar_label= labels the colorbar; pass colorbar=True too")
    if colorbar and color is not None:
        raise ValueError(f"{where}: a solid color= has no scale to show; drop colorbar=True "
                         f"or use cmap= instead")
    if colorbar and wireframe and mesh_color is not None:
        raise ValueError(f"{where}: a wireframe in one mesh_color= has no scale to show")
    _check_colors(cmap, color, mesh_color, where=where)

    return Surface(
        X=X, Y=Y, Z=Z, cmap=cmap, color=color, mesh=n_mesh, mesh_color=mesh_color,
        mesh_lw=mesh_lw, wireframe=bool(wireframe), alpha=alpha, shade=bool(shade),
        vmin=None if vmin is None else float(vmin), vmax=None if vmax is None else float(vmax),
        colorbar=bool(colorbar), cbar_label=check_math(cbar_label, where=where),
        label=check_math(label, where=where), grow=bool(grow), z=int(z), kw=kw,
    )


def _check_colors(cmap: Any, color: Any, mesh_color: Any, *, where: str) -> None:
    """ Reject an unknown colormap or colour here, not at draw time """
    # NOTE: imports matplotlib -- but at this call, never at `import fplot`; the same
    # trade check_math makes for a label with math in it. matplotlib.pyplot stays out.
    import matplotlib
    from matplotlib.colors import Colormap, is_color_like

    if not isinstance(cmap, Colormap):
        if cmap not in matplotlib.colormaps:
            close = [n for n in matplotlib.colormaps if n.lower() == str(cmap).lower()]
            hint = f" -- did you mean {close[0]!r}?" if close else ""
            raise ValueError(f"{where}: unknown colormap {cmap!r}{hint}")
    for name, c in (("color", color), ("mesh_color", mesh_color)):
        if c is not None and not is_color_like(c):
            raise ValueError(f"{where}: {name}={c!r} is not a matplotlib colour")


# --------------------------------------------------------------------- geometry

def mesh_index(n: int, k: int) -> np.ndarray:
    """ Which of n sample lines carry a mesh line: k of them, evenly spread, ends included """
    if k >= n:
        return np.arange(n)
    # Mesh lines have to sit ON sample lines -- that is what keeps them lying exactly on
    # the faces' edges -- so k evenly spaced lines snap to the nearest sample. Rounding
    # spreads the leftover evenly instead of dumping it all into the last gap.
    return np.unique(np.round(np.linspace(0, n - 1, k)).astype(int))


def _faces(P: np.ndarray) -> np.ndarray:
    """ (ny-1, nx-1, 4, 3) quads from a (ny, nx, 3) grid of points, counter-clockwise """
    return np.stack([P[:-1, :-1], P[:-1, 1:], P[1:, 1:], P[1:, :-1]], axis=2)


def _segments(P: np.ndarray, rows: np.ndarray, cols: np.ndarray):
    """ Mesh segments between neighbouring samples, and the faces each one touches

    Returns (segs, touch): segs is (m, 4, 3), each segment stored as the degenerate quad
    A-B-B-A so it shares the faces' array shape; touch is (m, 6) flat face indices into
    the (ny-1)*(nx-1) faces, with -1 where a neighbour falls off the grid.
    """
    ny, nx, _ = P.shape
    fy, fx = ny - 1, nx - 1

    def fid(i, j):
        ok = (i >= 0) & (i < fy) & (j >= 0) & (j < fx)
        return np.where(ok, i * fx + j, -1)

    segs, touch = [], []
    # Along x, on mesh row r: from (r, j) to (r, j+1). Touches the faces of rows r-1 and r.
    r, j = np.meshgrid(rows, np.arange(fx), indexing="ij")
    r, j = r.ravel(), j.ravel()
    A, B = P[r, j], P[r, j + 1]
    segs.append(np.stack([A, B, B, A], axis=1))
    touch.append(np.stack([fid(r + di, j + dj) for di in (-1, 0) for dj in (-1, 0, 1)], axis=1))
    # Along y, on mesh column c: from (i, c) to (i+1, c). Touches columns c-1 and c.
    i, c = np.meshgrid(np.arange(fy), cols, indexing="ij")
    i, c = i.ravel(), c.ravel()
    A, B = P[i, c], P[i + 1, c]
    segs.append(np.stack([A, B, B, A], axis=1))
    touch.append(np.stack([fid(i + di, c + dj) for dj in (-1, 0) for di in (-1, 0, 1)], axis=1))
    return np.concatenate(segs), np.concatenate(touch)


def _normals(F: np.ndarray) -> np.ndarray:
    """ Unit normal per quad, turned as a whole to face up, or outward on a closed shape

    The cross product of the diagonals is consistently oriented across the grid, but
    which side it picks is an accident of the parametrisation -- a sphere drawn from
    (u, v) can come out lit from inside. So the sign is chosen once, for the whole
    surface: a graph z = f(x, y) (all normals on one side of horizontal) faces up;
    anything that folds over, like a sphere, faces away from its own centre.
    """
    n = np.cross(F[:, 2] - F[:, 0], F[:, 3] - F[:, 1])
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        n = np.where(ln > 0, n / ln, 0.0)
    up, down = int((n[:, 2] > 0).sum()), int((n[:, 2] < 0).sum())
    if min(up, down) <= 0.02 * len(n):
        flip = down > up
    else:
        c = F.mean(axis=1)
        flip = float(((c - c.mean(axis=0)) * n).sum()) < 0
    return -n if flip else n


def _shade(rgba: np.ndarray, normals: np.ndarray, *, floor: float) -> np.ndarray:
    """ Darken faces turned away from a fixed light, down to `floor` of their colour """
    from matplotlib.colors import LightSource

    # Light from the left of matplotlib's default camera (azim=-60), 45 degrees up: the
    # left flank of a hill is lit and its right flank falls into shade.
    d = LightSource(azdeg=225, altdeg=45).direction
    lit = 0.5 * (1.0 + normals @ d)                     # cos(angle) in [-1, 1] -> [0, 1]
    out = rgba.copy()
    out[:, :3] *= (floor + (1.0 - floor) * lit)[:, None]
    return out


def _clip_polygon(P: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray | None:
    """ Sutherland-Hodgman: the part of polygon P inside the box [lo, hi]; None if empty

    Works on the degenerate A-B-B-A quads that carry mesh segments too, giving back the
    clipped segment in the same form.
    """
    for k in range(3):
        for bound, sign in ((lo[k], 1.0), (hi[k], -1.0)):
            d = sign * (P[:, k] - bound)
            keep = d >= 0
            if keep.all():
                continue
            if not keep.any():
                return None
            out = []
            n = len(P)
            for i in range(n):
                j = (i + 1) % n
                if keep[i]:
                    out.append(P[i])
                if keep[i] != keep[j]:
                    t = d[i] / (d[i] - d[j])
                    out.append(P[i] + t * (P[j] - P[i]))
            P = np.array(out)
    return P if len(P) >= 2 else None


# --------------------------------------------------------------------- rendering

_CLS: dict[str, type] = {}


def _collection_cls() -> type:
    """ The faces-and-mesh collection, built on first use so the module stays backend-free """
    if "cls" in _CLS:
        return _CLS["cls"]
    from matplotlib.legend import Legend
    from matplotlib.legend_handler import HandlerPolyCollection
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    class SurfaceCollection(Poly3DCollection):
        """ Faces and mesh segments in ONE depth sort, so hills hide the lines behind them

        Two separate artists -- plot_surface plus plot_wireframe -- are each sorted as a
        whole, so the wireframe is either entirely over the surface (lines on the back of
        a hill show through it) or entirely under it. Sorting every face and every mesh
        segment together is the painter's algorithm at the resolution of the faces.

        The catch is that a segment lies exactly on the edge it shares with its faces, so
        an ordinary key ties with, or loses to, the face just in front of it, and that
        face then paints over half the line. Each segment is therefore keyed just in front
        of the nearest face it touches: drawn after all its neighbours, before anything
        genuinely closer.
        """

        def __init__(self, verts, *, n_faces: int, touch: np.ndarray, legend_fc, legend_ec,
                     **kw):
            super().__init__(verts, **kw)
            self._fplot_nf = n_faces
            # Faces dropped for nan are re-indexed by the caller; -1 = no such face.
            self._fplot_touch = touch
            self._fplot_legend = (legend_fc, legend_ec)
            self._fplot_colors = (np.asarray(kw["facecolors"], dtype=float),
                                  np.asarray(kw["edgecolors"], dtype=float))
            self._fplot_full = np.asarray(verts, dtype=float)
            self._fplot_lims = None
            # NOTE: _zsortfunc is how Poly3DCollection keys its painter's sort; set_zsort
            # only offers average/min/max, none of which can see adjacency.
            self._zsortfunc = self._key

        def set_full(self, verts: np.ndarray) -> None:
            """ Replace the unclipped geometry (the grow animation moves it per frame) """
            self._fplot_full = np.asarray(verts, dtype=float)
            self._fplot_lims = None
            self.set_verts(self._fplot_full)

        def do_3d_projection(self):
            # Limits cut the surface off at the box, as they do on 2-D axes, instead of
            # leaving it sticking out through the panes. matplotlib's own axlim_clip
            # drops just the outlying VERTICES and still fills what is left of each
            # polygon, which turns the cut into a row of spikes. Here every face and
            # segment that crosses a limit is clipped against it, and those wholly
            # outside are hidden. Done at draw time, because the limits are only final
            # once the axes settings have been applied; cached until they change.
            if self.axes is not None and len(self._fplot_full):
                lims = tuple(tuple(sorted(l)) for l in
                             (self.axes.get_xlim3d(), self.axes.get_ylim3d(),
                              self.axes.get_zlim3d()))
                if lims != self._fplot_lims:
                    self._fplot_lims = lims
                    self._clip(lims)
            return super().do_3d_projection()

        def _clip(self, lims) -> None:
            V = self._fplot_full
            lo = np.array([l[0] for l in lims])
            hi = np.array([l[1] for l in lims])
            tol = 1e-9 * (hi - lo)
            inside = ((V >= lo - tol) & (V <= hi + tol)).all(axis=-1)    # per vertex
            gone = ~inside.any(axis=1)
            cut = ~inside.all(axis=1) & ~gone
            fc, ec = self._fplot_colors[0].copy(), self._fplot_colors[1].copy()
            fc[gone, 3] = 0.0
            ec[gone, 3] = 0.0
            self._facecolor3d, self._edgecolor3d = fc, ec
            if not cut.any():
                super().set_verts(V)
                return
            polys = list(V)
            for i in np.flatnonzero(cut):
                P = _clip_polygon(V[i], lo, hi)
                if P is None:                    # only grazed the box at a vertex
                    fc[i, 3] = ec[i, 3] = 0.0
                else:
                    polys[i] = P
            super().set_verts(polys)

        def set_zsort(self, zsort):   # keep our key when matplotlib resets it
            super().set_zsort(zsort)
            if hasattr(self, "_fplot_nf"):
                self._zsortfunc = self._key

        def _key(self, pzs, axis=-1):
            z = np.ma.filled(np.ma.average(pzs, axis=axis), np.nan)
            nf = self._fplot_nf
            if len(z) == nf:
                return z
            faces = np.append(z[:nf], np.inf)                 # index -1 -> inf, ignored by min
            near = faces[self._fplot_touch].min(axis=1)
            own = z[nf:]
            seg = np.where(np.isfinite(near), near, own)
            # nextafter towards the viewer: strictly in front of the face it ties with.
            z[nf:] = np.nextafter(seg, -np.inf)
            return z

    class HandlerSurface(HandlerPolyCollection):
        """ Legend swatch: the surface's representative colour, edged in mesh colour """
        def _update_prop(self, legend_handle, orig_handle):
            super()._update_prop(legend_handle, orig_handle)
            fc, ec = orig_handle._fplot_legend
            legend_handle._facecolor = fc
            legend_handle._edgecolor = ec
            legend_handle._fill = fc[3] > 0
            legend_handle.set_linewidth(1.0)

    Legend.update_default_handler_map({SurfaceCollection: HandlerSurface()})
    _CLS["cls"] = SurfaceCollection
    return SurfaceCollection


@renders(Surface)
def _draw_surface(ax, L: Surface) -> Drawn:
    import matplotlib
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize, to_rgba

    if not hasattr(ax, "get_zlim"):
        raise TypeError("a Surface draws on 3-D axes only")   # _render guarantees this
    # The axes' own depth sort orders whole artists, not faces, so a line drawn on the
    # surface -- an optimiser's path, say -- usually lands underneath it. Draw in layer
    # order instead, the same rule as on 2-D axes: later layers, and higher z=, on top.
    ax.computed_zorder = False

    P = np.stack([L.X, L.Y, L.Z], axis=-1)
    ny, nx, _ = P.shape
    F = _faces(P).reshape(-1, 4, 3)
    ok = np.isfinite(F).all(axis=(1, 2))
    finite = np.isfinite(L.Z)
    zs = L.Z[finite]

    cmap = matplotlib.colormaps[L.cmap] if isinstance(L.cmap, str) else L.cmap
    lo = L.vmin if L.vmin is not None else (float(zs.min()) if zs.size else 0.0)
    hi = L.vmax if L.vmax is not None else (float(zs.max()) if zs.size else 1.0)
    if hi <= lo:
        lo, hi = lo - 0.5, hi + 0.5                          # a flat surface still maps
    norm = Normalize(lo, hi)

    # Faces: one colour each, from the mean height of their corners.
    Fv = F[ok]
    if L.color is not None:
        fc = np.tile(to_rgba(L.color), (len(Fv), 1))
    else:
        fc = cmap(norm(Fv[:, :, 2].mean(axis=1)))
    if L.shade and len(Fv):
        # A colormap already carries height, so it only gets a light touch of shading --
        # enough to read the shape, not so much that colours stop matching the colorbar.
        fc = _shade(fc, _normals(Fv), floor=0.55 if L.color is not None else 0.75)
    if L.alpha is not None:
        fc[:, 3] = L.alpha

    # Mesh segments, keyed to the faces they touch (re-indexed past the dropped ones).
    rows = mesh_index(ny, L.mesh) if L.mesh else np.empty(0, int)
    cols = mesh_index(nx, L.mesh) if L.mesh else np.empty(0, int)
    S, touch = _segments(P, rows, cols)
    sok = np.isfinite(S).all(axis=(1, 2))
    S, touch = S[sok], touch[sok]
    remap = np.full(len(F) + 1, -1)
    remap[np.flatnonzero(ok)] = np.arange(len(Fv))
    touch = remap[touch]                                    # -1 stays -1 via remap[-1]

    if L.mesh_color is not None:
        sc = np.tile(to_rgba(L.mesh_color), (len(S), 1))
    elif L.wireframe:
        # No faces to colour, so the colour moves onto the lines themselves.
        sc = (np.tile(to_rgba(L.color), (len(S), 1)) if L.color is not None
              else cmap(norm(S[:, :2, 2].mean(axis=1))))
    else:
        sc = np.tile(MESH_COLOR, (len(S), 1))
    if L.wireframe and L.alpha is not None:
        sc[:, 3] = L.alpha

    if L.wireframe:
        Fv, fc, touch = Fv[:0], fc[:0], np.full_like(touch, -1)
    clear = np.zeros((len(S), 4))
    # Faces are edged in their own colour: an unedged face leaves a hairline seam of
    # background between neighbours under antialiasing. Translucent faces skip it --
    # the doubled edge would show as a darker grid of its own.
    fe = fc.copy() if (L.alpha is None or L.alpha >= 1.0) else np.zeros_like(fc)
    verts = np.concatenate([Fv, S]) if len(Fv) else S
    Cls = _collection_cls()
    kw = dict(L.kw)
    kw.setdefault("zorder", L.z)
    pc = Cls(verts, n_faces=len(Fv), touch=touch,
             facecolors=np.concatenate([fc, clear]),
             edgecolors=np.concatenate([fe, sc]),
             linewidths=L.mesh_lw,
             legend_fc=_legend_face(L, cmap, norm, fc),
             legend_ec=tuple(sc[0]) if len(sc) else (0, 0, 0, 0),
             **kw)
    if L.label is not None:
        pc.set_label(L.label)
    # Asked BEFORE adding: afterwards the axes "has data" and the first surface would be
    # unioned with the empty axes' default unit box.
    had_data = ax.has_data()
    ax.add_collection3d(pc, autolim=False)
    if zs.size:
        # Only the finite points: a pole must not stretch the axes towards infinity.
        ax.auto_scale_xyz(L.X[finite], L.Y[finite], zs, had_data=had_data)

    out: list[Any] = [pc]
    if L.colorbar:
        sm = ScalarMappable(norm=norm, cmap=cmap)
        cb = ax.figure.colorbar(sm, ax=ax, shrink=0.65, pad=0.08, aspect=18)
        if L.cbar_label:
            cb.set_label(L.cbar_label)

    if not L.grow:
        return Drawn(artists=tuple(out))

    # Rise from flat: every point slides vertically from the base height to its own.
    base = 0.0 if lo <= 0.0 <= hi else (lo if lo > 0 else hi)
    full = verts.copy()

    def update(t: float):
        v = full.copy()
        v[..., 2] = base + float(t) * (full[..., 2] - base)
        pc.set_full(v)
        return (pc,)

    return Drawn(artists=tuple(out), update=update)


def _legend_face(L: Surface, cmap, norm, fc: np.ndarray) -> tuple[float, ...]:
    """ One colour to stand for the whole surface in a legend """
    from matplotlib.colors import to_rgba
    if L.wireframe:
        return (0.0, 0.0, 0.0, 0.0)
    if L.color is not None:
        c = to_rgba(L.color)
    else:
        c = tuple(cmap(0.6))
    return (*c[:3], L.alpha if L.alpha is not None else c[3])
