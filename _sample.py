""" Sampling a callable over a domain: the one place f(x) / f(x, y) becomes arrays

Every layer that accepts a function instead of data -- .line(f, domain), .heatmap(f, ...),
.surface(f, ...), .contour(f, ...), .constraint(g, ...) -- goes through here, so the rules
for what a domain is and how f gets called are the same everywhere. Pure numpy: this
module imports no plotting backend.

Domains
-------
1-D   (lo, hi)                    an interval, sampled at `res` evenly spaced points
      xs                          a 1-D array of more than two points, used as given
2-D   ((x0, x1), (y0, y1))        a rectangle, sampled on a res x res grid
      (xs, ys)                    two 1-D coordinate arrays, used as given

A 2-element sequence of plain numbers is always an INTERVAL, never two sample points.

Calling f
---------
f is called once on whole arrays first -- numpy arrays, then mlx and jax arrays if the
caller has loaded those -- which is what vectorised array code wants.
If that raises -- `math.sin`, or an `if x > 0` branch on an array -- or hands back the
wrong shape, it is called point by point instead. On a 2-D domain a one-argument f is
read as taking a point `v = (x, y)`, so optimisation-style objectives `lambda v: v @ Q @ v`
work unchanged.
"""
from __future__ import annotations

import inspect
import sys
from collections.abc import Iterator
from typing import Any, Callable

import numpy as np

from ._spec import arr

# Defaults chosen per use: a line needs many points to look smooth, a heatmap a fine
# grid, a 3-D surface far fewer before the mesh turns to solid ink.
RES_LINE    = 500
RES_GRID    = 200
RES_SURFACE = 61     # 60 cells: the default 16-line mesh lands every 4th sample


def arity(f: Callable) -> int | None:
    """ Number of required positional parameters, or None when it can't be told

    None for *args signatures and for callables inspect can't see into (some builtins,
    some C extensions); the caller then trusts the domain alone.
    """
    try:
        sig = inspect.signature(f)
    except (TypeError, ValueError):
        return None
    n = 0
    for p in sig.parameters.values():
        if p.kind is p.VAR_POSITIONAL:
            return None
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.default is p.empty:
            n += 1
    return n


def _is_interval(d: Any) -> bool:
    """ A pair of plain numbers: (lo, hi) """
    if isinstance(d, (str, bytes)):
        return False
    try:
        a = arr(d)
    except Exception:
        return False
    return a.ndim == 1 and a.size == 2 and np.issubdtype(a.dtype, np.number)


def dims(domain: Any, *, where: str) -> int:
    """ 1 for an interval or a vector of points, 2 for a rectangle or a coordinate pair """
    if domain is None:
        raise TypeError(f"{where}: a function needs a domain, e.g. (-1, 1) or ((-1, 1), (-1, 1))")
    if _is_interval(domain):
        return 1
    if isinstance(domain, (tuple, list)) and len(domain) == 2:
        return 2
    a = arr(domain)
    if a.ndim == 1 and np.issubdtype(a.dtype, np.number):
        return 1
    raise ValueError(
        f"{where}: can't read {domain!r} as a domain; expected (lo, hi), an array of x "
        f"values, ((x0, x1), (y0, y1)), or (xs, ys)"
    )


def axis(d: Any, res: int, *, where: str, name: str = "x", centred: bool = False) -> np.ndarray:
    """ Sample points along one axis: linspace over an interval, or the given points

    centred=True puts the samples at the centres of `res` equal cells instead of on the
    endpoints -- what a heatmap wants, so its cells exactly tile the interval.
    """
    if _is_interval(d):
        lo, hi = (float(v) for v in arr(d).astype(float))
        if not (np.isfinite(lo) and np.isfinite(hi)):
            raise ValueError(f"{where}: {name} interval must be finite, got ({lo}, {hi})")
        if lo >= hi:
            raise ValueError(f"{where}: {name} interval needs lo < hi, got ({lo}, {hi})")
        if res < 2:
            raise ValueError(f"{where}: res must be >= 2, got {res}")
        if centred:
            return lo + (np.arange(res) + 0.5) * (hi - lo) / res
        return np.linspace(lo, hi, res)
    a = arr(d).astype(float).reshape(-1)
    if a.size < 2:
        raise ValueError(f"{where}: {name} needs at least 2 sample points, got {a.size}")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{where}: {name} sample points must be finite")
    if not np.all(np.diff(a) > 0):
        raise ValueError(f"{where}: {name} sample points must be strictly increasing")
    return a


def once(d: Any) -> Any:
    """ A domain whose one-shot iterators (generator, map) are tuples, safe to read twice """
    d = tuple(d) if isinstance(d, Iterator) else d
    if isinstance(d, (tuple, list)) and len(d) == 2:   # ((x0, x1), (y0, y1)) or (xs, ys)
        d = tuple(tuple(e) if isinstance(e, Iterator) else e for e in d)
    return d


def _res2(res: int | tuple[int, int]) -> tuple[int, int]:
    if np.isscalar(res):
        return int(res), int(res)
    nx, ny = res
    return int(nx), int(ny)


def _clean(v: Any, shape: tuple[int, ...], *, where: str) -> np.ndarray:
    """ f's output as a float array of `shape`; inf -> nan so colour scales survive poles """
    out = arr(v)
    if np.iscomplexobj(out):
        raise ValueError(
            f"{where}: f returned complex values; plot a real part, e.g. lambda x: f(x).real, "
            f"or use .domain_color() for a complex function"
        )
    out = np.broadcast_to(out.astype(float), shape).copy()   # a constant f gives a scalar
    out[~np.isfinite(out)] = np.nan
    return out


class _Backend:
    """ One array library f might be written in: how to hand it arrays, and its vmap """
    def __init__(self, name: str, to: Callable[[Any], Any], vmap: Callable | None):
        self.name, self.to, self.vmap = name, to, vmap


def _backends(prefer: str | None = None) -> list[_Backend]:
    """ numpy, then each array library the caller has already imported; `prefer` first

    Nothing is imported here: a library that isn't loaded can't be what f is written in.
    `prefer` is the library a domain array came from, so f sees its own array type first.
    """
    out = [_Backend("numpy", lambda a: a, None)]
    if (mx := sys.modules.get("mlx.core")) is not None:
        out.append(_Backend("mlx", mx.array, mx.vmap))
    if (jax := sys.modules.get("jax")) is not None:
        out.append(_Backend("jax", jax.numpy.asarray, jax.vmap))
    return sorted(out, key=lambda b: b.name != prefer)


def library(x: Any) -> str | None:
    """ "numpy" / "mlx" / "jax" / ... from an array's type; None for lists and tuples """
    root = type(x).__module__.split(".")[0]
    return {"jaxlib": "jax"}.get(root, root) if hasattr(x, "__array__") else None


def _constant(v: np.ndarray, flat: list[np.ndarray], one: Callable[..., Any]) -> bool:
    """ Whether a scalar answer to a whole-array call really is a constant function

    `lambda v: np.sum(v**2)` also comes back scalar -- it summed the whole grid -- so a
    scalar is only taken as constant when f agrees with it at the two ends of the domain.
    """
    try:
        with np.errstate(all="ignore"):
            ends = [arr(one(*(float(a[k]) for a in flat))) for k in (0, -1)]
        return all(e.size == 1 and np.allclose(e, v, equal_nan=True) for e in ends)
    except Exception:
        return False


def _whole(f: Callable, grids: tuple[np.ndarray, ...], b: _Backend, *,
           point: bool) -> np.ndarray | None:
    """ f called once on whole arrays of b's type; None if it raises or misfits """
    shape = grids[0].shape
    flat = [g.reshape(-1) for g in grids]
    one = _one(f, b, point)
    try:
        with np.errstate(all="ignore"):
            v = arr(f(b.to(np.stack(grids))) if point else f(*(b.to(g) for g in grids)))
        if v.shape == shape or (v.shape == () and _constant(v, flat, one)):
            return v
    except Exception:
        pass
    return None


def _vmapped(f: Callable, flat: list[np.ndarray], b: _Backend, point: bool) -> np.ndarray | None:
    """ b's vmap over the points; None if b has no vmap or f won't trace

    An objective written for one point (`v @ Q @ v`) misfits a whole-grid call, and
    per-point Python calls into jax or mlx cost ~1ms each -- minutes on a fine grid.
    vmap gets the vectorised call back.
    """
    if b.vmap is None:
        return None
    try:
        args = (b.to(np.stack(flat, axis=-1)),) if point else tuple(b.to(a) for a in flat)
        v = arr(b.vmap(f)(*args))
        return v if v.shape == flat[0].shape else None
    except Exception:
        return None


def _one(f: Callable, b: _Backend, point: bool) -> Callable[..., Any]:
    """ f at a single point given as floats, in b's array type """
    return (lambda *p: f(b.to(np.array(p)))) if point else (lambda *p: f(*(b.to(np.array(x)) for x in p)))


def _call(f: Callable, grids: tuple[np.ndarray, ...], *, point: bool, where: str,
          prefer: str | None = None) -> np.ndarray:
    """ f over the grids: whole arrays, then vmap, then one call per point

    Each step tries every loaded array library (numpy, mlx, jax), so an f written in any
    of them is called with arrays it accepts. point=True calls f with a single point
    v = (x, y) instead of as f(x, y). The whole-array attempt then stacks along the FIRST
    axis, so v[0], v[1] and `x, y = v` see the full grid; anything that needs a real
    length-2 vector misfits and falls through.
    """
    shape = grids[0].shape
    flat = [g.reshape(-1) for g in grids]
    backends = _backends(prefer)
    for b in backends:
        v = _whole(f, grids, b, point=point)
        if v is not None:
            return _clean(v, shape, where=where)
    for b in backends:
        v = _vmapped(f, flat, b, point)
        if v is not None:
            return _clean(v.reshape(shape), shape, where=where)
    p0 = tuple(float(a[0]) for a in flat)
    one, err = None, None
    for b in backends:   # the first library f accepts at one point does the whole loop
        try:
            _one(f, b, point)(*p0)
            one = _one(f, b, point)
            break
        except Exception as e:
            err = err or e
    if one is None:
        raise ValueError(f"{where}: f raised at {p0}: {err}") from err
    vals = np.empty(flat[0].size, dtype=float)
    with np.errstate(all="ignore"):
        for k in range(vals.size):
            p = tuple(float(a[k]) for a in flat)
            try:
                r = arr(one(*p))
            except Exception as e:
                raise ValueError(f"{where}: f raised at {p}: {e}") from e
            if r.size != 1:
                raise ValueError(f"{where}: f must return one number per point, got shape {r.shape}")
            if np.iscomplexobj(r):
                _clean(r, (), where=where)         # raises the complex-values message
            vals[k] = float(r.reshape(()))
    return _clean(vals.reshape(shape), shape, where=where)


def sample1(f: Callable, domain: Any, res: int | None = None, *,
            where: str) -> tuple[np.ndarray, np.ndarray]:
    """ (x, f(x)) over a 1-D domain """
    if not callable(f):
        raise TypeError(f"{where}: expected a callable, got {type(f).__name__}")
    domain = once(domain)
    if dims(domain, where=where) != 1:
        raise ValueError(f"{where}: f takes one variable, so the domain must be (lo, hi) or an array of x")
    n = arity(f)
    if n is not None and n != 1:
        raise ValueError(
            f"{where}: f takes {n} arguments but the domain {domain!r} is 1-D; "
            f"give a 2-D domain ((x0, x1), (y0, y1)) for f(x, y)"
        )
    x = axis(domain, RES_LINE if res is None else int(res), where=where)
    y = _call(f, (x,), point=False, where=where, prefer=library(domain))
    return x, y


def sample2(f: Callable, domain: Any, res: int | tuple[int, int] | None = None, *,
            where: str, centred: bool = False,
            default_res: int = RES_GRID) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ (xs, ys, Z) over a 2-D domain, with Z[i, j] = f(xs[j], ys[i]) -- rows along y

    That row convention is the one heatmap, contour and plot_surface all read, so Z can
    be handed to any of them as is.
    """
    if not callable(f):
        raise TypeError(f"{where}: expected a callable, got {type(f).__name__}")
    domain = once(domain)
    if dims(domain, where=where) != 2:
        raise ValueError(
            f"{where}: f(x, y) needs a 2-D domain ((x0, x1), (y0, y1)) or (xs, ys), got {domain!r}"
        )
    n = arity(f)
    if n is not None and n not in (1, 2):
        raise ValueError(f"{where}: f must take (x, y) or one point v = (x, y), but it takes {n} arguments")
    nx, ny = _res2(default_res if res is None else res)
    dx, dy = domain
    xs = axis(dx, nx, where=where, name="x", centred=centred)
    ys = axis(dy, ny, where=where, name="y", centred=centred)
    X, Y = np.meshgrid(xs, ys)
    # One argument on a 2-D domain: f takes a point v = (x, y), optimisation style.
    prefer = next(filter(None, (library(d) for d in (domain, dx, dy))), None)
    Z = _call(f, (X, Y), point=(n == 1), where=where, prefer=prefer)
    return xs, ys, Z


def field2(values: Any, domain: Any = None, *, x: Any = None, y: Any = None,
           res: int | tuple[int, int] | None = None, where: str,
           default_res: int = RES_GRID, centred: bool = False
           ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ A scalar field as (X, Y, Z) from either a function and a domain, or data

    f, domain        sampled here; X, Y come back 1-D (len nx, len ny)
    Z                index coordinates 0..n-1, 1-D
    Z, x=, y=        x, y either 1-D (one per column / row) or 2-D, Z's shape, for a
                     curvilinear grid; returned as given after shape checks

    Z is always (ny, nx), rows along y. Non-finite values come back as nan.
    """
    if callable(values):
        if x is not None or y is not None:
            raise ValueError(f"{where}: a function takes its grid from the domain, not x=/y=")
        return sample2(values, domain, res, where=where, centred=centred, default_res=default_res)
    if domain is not None:
        raise ValueError(
            f"{where}: a domain is for a function; data takes its coordinates from x= and y="
        )
    if res is not None:
        raise ValueError(f"{where}: res= sets how finely a function is sampled; data is already sampled")
    Z = arr(values).astype(float)
    if Z.ndim != 2:
        raise ValueError(f"{where}: needs a 2-D array of values or a function f(x, y), got shape {Z.shape}")
    if Z.size == 0:
        raise ValueError(f"{where}: needs a non-empty array")
    Z = np.where(np.isfinite(Z), Z, np.nan)
    ny, nx = Z.shape
    if (x is None) != (y is None):
        raise ValueError(f"{where}: needs both x= and y=, or neither")
    if x is None:
        return np.arange(nx, dtype=float), np.arange(ny, dtype=float), Z
    X, Y = arr(x).astype(float), arr(y).astype(float)
    if X.ndim == 2 or Y.ndim == 2:
        if X.shape != Z.shape or Y.shape != Z.shape:
            raise ValueError(
                f"{where}: 2-D x and y must match the values' shape {Z.shape}, "
                f"got {X.shape} and {Y.shape}"
            )
        return X, Y, Z
    X, Y = X.reshape(-1), Y.reshape(-1)
    if X.size != nx:
        raise ValueError(f"{where}: x has {X.size} coordinates but the values have {nx} columns")
    if Y.size != ny:
        raise ValueError(f"{where}: y has {Y.size} coordinates but the values have {ny} rows")
    return X, Y, Z
