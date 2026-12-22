# How fplot works

## Immutable specs

A `Plot` holds a frozen specification: the layers, the axes settings, the theme and the animation settings.
Every method validates its arguments and returns a copy made with `dataclasses.replace`.
The original is never changed, so a partial chain is safe to reuse and branch.

```python
base = plot(x, y).grid().xlabel(r"$t$")
a = base.title("variant A").legend()
b = base.scatter(px, py)

len(base.spec.layers)   # 1, unchanged by a and b
base                    # <fplot.Plot [Line]>
```

Bad arguments fail on the call that caused them, not later at render time.
LaTeX labels are checked against the subset that matplotlib's mathtext supports.

## Deferred rendering

`import fplot` does not import matplotlib.
matplotlib loads on the first draw, when you call a terminal method:

| Terminal | Result |
|---|---|
| `.show()` | a window, fitted to the screen |
| `.save(path)` | a file; `.mp4` or `.gif` when the plot is animated |
| `.figure()` | the raw matplotlib `(figure, animation)` for manual tweaks |
| notebook repr | the plot renders as the last value of a cell |

## A layer registry

Each kind of layer (line, contour, surface, vector, ...) is a frozen dataclass.
A draw function is registered for its type with `@renders(LayerType)`.
The renderer walks the layers and calls the registered function for each one.
Feature modules (`transform.py`, `complexplane.py`) only add layers and draw functions, so they stay independent of each other.

Your own layer type works the same way:

```python
from dataclasses import dataclass, field
from fplot import Layer, Drawn, plot, renders

@dataclass(frozen=True, eq=False)     # eq=False is required, see REFERENCE.md
class Ring(Layer):
    r  : float = 1.0
    kw : dict  = field(default_factory=dict)

@renders(Ring)
def _draw_ring(ax, L):
    import matplotlib.pyplot as plt
    c = plt.Circle((0, 0), L.r, fill=False, zorder=L.z, **L.kw)
    ax.add_patch(c)
    return Drawn(artists=(c,), update=lambda t: c.set_radius(L.r * t))

plot().add(Ring(r=2.0)).equal().show()
```

## Animation

A draw function can return an `update(t)` callback with `t` from 0 to 1.
`.animate(frames, fps, ease=...)` calls it once per frame.
Grids, vectors, surfaces and linear transformations animate this way.
A linear map moves from the identity to `A` along its polar decomposition `A = U P`, so a rotation stays a rotation the whole way.

## Arrays and functions

fplot reads arrays through the numpy array protocol.
numpy, JAX and MLX arrays, and any iterable, can be mixed in one chain.

`plot(f, domain)` evaluates `f` on a grid for you:

- A vectorised function is called once on the whole grid.
- A scalar-only function (`math.sin`, or one with `if` branches) is called once per point.
- A function written for one point `v` is vectorised with `jax.vmap` when it is a JAX function.

## Help from the code

`fplot.help()` lists every method with its parameters and a one-line description, grouped by purpose.
`fplot.help("surface")` shows one method with its full docstring.
Signatures come from `inspect` and descriptions from docstrings, so the help cannot go out of date.
