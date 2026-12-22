# fplot

A fluent, immutable plotting builder for general and mathematical figures.

```python
from fplot import plot

plot(x, y).grid().xlabel(r"$\theta$").title(r"$\sin\theta$").show()
```

Or hand it a function, a surface, a constraint or an equation:

```python
plot(lambda x: x**2, (-1, 1))                                  # y = f(x)
plot().surface(lambda x, y: x**2 - y**2, ((-1, 1), (-1, 1)))   # 3-D, with a mesh
plot().contour(f, D).constraint(g, D, label=r"$g \leq 0$")     # optimisation pictures
plot(r"f(x) &= (x+1)^2 \\ &= x^2 + 2x + 1")                    # LaTeX, aligned on =
```

Every method returns a **new** builder. Nothing touches matplotlib until a terminal
(`.show()`, `.save()`, `.figure()`, or a notebook repr).

---

## Install

See the [README](../README.md#install). fplot needs Python 3.11 or later, matplotlib and numpy.

---

## Help

Every method, its parameters and one line on what it does, grouped by purpose, in the
terminal:

```python
import fplot

fplot.help()                 # everything
fplot.help("surface")        # one method or section, with its full docstring
```

It is generated from the code — signatures by `inspect`, descriptions from docstrings —
so it can't go stale. Methods that forward their keywords (`.surface()`, `.contour()`,
`.constraint()`, ...) list the real options instead of a bare `**kw`. It isn't exported by
`from fplot import *`, which would shadow the builtin `help()`; call it as `fplot.help()`.

---

## The chain is immutable

Methods clone the spec and return the clone. The original is untouched, so a partial
chain is a reusable base:

```python
base = plot(x, y).grid().xlabel(r"$t$")

a = base.title("variant A").legend()
b = base.scatter(px, py)          # base still has exactly one layer

a.save("a.png")
b.save("b.png")
```

The data itself is held **by reference** — only the settings tree is copied, so cloning
per call is cheap even for large arrays.

Inspect what you've built without rendering:

```python
>>> base
<fplot.Plot [Line]>
>>> base.spec.axes.xlabel
'$t$'
```

---

## numpy, jax, mlx and any iterable are interchangeable

Data goes through one coercion at the API boundary. numpy, jax, mlx and torch arrays
pass through the array protocol; generators, `map()` and other iterables are read once
into a list; dtypes numpy can't read (mlx `bfloat16`) go through `.tolist()`. None of
these libraries is a dependency:

```python
import jax.numpy as jnp
import mlx.core as mx
import numpy as np

x = jnp.linspace(0, 2 * np.pi, 200)
plot(x, jnp.sin(x)).scatter(np.arange(7), np.zeros(7)).show()
plot(mx.linspace(0, 1, 50), (k * k for k in range(50))).show()
```

Pass `y` alone and the index is used as `x`:

```python
plot(jnp.array([3.0, 1.0, 2.0]))      # x = [0, 1, 2]
```

---

## Data layers

```python
(plot()
    .line(x, y, color="C0", lw=2, label=r"$f$")
    .scatter(px, py, s=30, zorder=3)
    .text(1.0, 0.5, r"$x_0$", ha="center")
    .vline(0.0, ls="--", color="0.6")
    .hline(1.0, ls=":")
    .legend()
    .show())
```

Unrecognized keywords pass straight through to the matplotlib call underneath.

---

## Plotting a function

Hand `plot()` a function and a domain instead of data. The **domain decides the
picture**: one interval draws the graph `y = f(x)`, a rectangle draws the field
`z = f(x, y)`:

```python
plot(lambda x: np.sin(3 * x) / x, (-5, 5)).grid().show()          # a curve
plot(lambda x, y: np.sin(x) * np.cos(y), ((-3, 3), (-2, 2))).show()  # a heatmap
```

`plot(f, domain)` is shorthand for `plot().fn(f, domain)`. `.fn()` picks the view for a
2-D domain with `kind=`, and every view also takes `(f, domain)` directly, so use
whichever reads better:

```python
f = lambda x, y: x**2 - y**2

plot().fn(f, ((-1, 1), (-1, 1)), kind="surface")     # same as .surface(f, ...)
plot().fn(f, ((-1, 1), (-1, 1)), kind="contour")     # same as .contour(f, ...)
plot().heatmap(f, ((-1, 1), (-1, 1)), cmap="magma")
plot().line(np.exp, (0, 1), label=r"$e^x$")
```

| Domain | Read as |
|---|---|
| `(lo, hi)` | an interval, sampled at `res` evenly spaced points |
| `xs` (array, > 2 points) | the x values to sample at, used as given |
| `((x0, x1), (y0, y1))` | a rectangle, sampled on a `res` x `res` grid |
| `(xs, ys)` | the grid's coordinates, used as given; either can be an interval instead |

A two-element sequence of plain numbers is **always an interval**, never two sample
points. `res=` sets the sampling, an int or `(nx, ny)`; the defaults are 500 points for a
curve, 200x200 for a heatmap or contour, and 61x61 for a surface (its mesh stays at
16 lines whatever `res` is). A function heatmap samples the **cell centres**, so its cells
tile exactly the rectangle you asked for and the axes run edge to edge.

**How `f` gets called.** Once, on whole arrays — so numpy, `jax.numpy` and `mlx.core`
code is vectorised for free. `f` gets numpy arrays first, then mlx and jax arrays if
those libraries are already imported (a domain array of one library puts it first), so
`lambda v: mx.sum(v * v)` works even though `mx.sum` rejects numpy. If every whole-array
call raises (`math.sin`, or an `if x > 0` branch) or comes back the wrong shape, `fplot`
tries `mx.vmap` / `jax.vmap`, and otherwise calls `f` point by point. Plain-Python
functions work, just slower:

```python
import math

plot(math.sin, (0, 2 * math.pi))                      # scalar-only: called per point
plot(lambda x: x if x > 0 else 0.0, (-1, 1))          # branches: called per point
```

**Optimisation-style objectives work unchanged.** On a 2-D domain, a one-argument `f` is
read as taking a point `v = (x, y)`:

```python
Q = jnp.array([[3.0, 1.0], [1.0, 2.0]])

plot(lambda v: v @ Q @ v, ((-1, 1), (-1, 1)))         # jax: vmapped over the grid
plot(lambda v: v[0]**2 + 3 * v[1]**2, ((-1, 1), (-1, 1)))
```

Poles and other non-finite values become `nan` — a gap in the curve, a blank cell in
the heatmap — rather than an infinite spike that wrecks the colour scale. A function
whose argument count doesn't fit the domain, or that returns complex values, is
rejected at the call; plot `f(z).real`, or use `.domain_color()` for a complex map.

---

## Histograms

```python
plot().hist(samples, bins=30).xlabel(r"$x$").ylabel("count").show()
```

`bins` takes a count, explicit edges, or one of numpy's strategy names
(`"auto"`, `"fd"`, `"doane"`, `"scott"`, `"stone"`, `"rice"`, `"sturges"`, `"sqrt"`):

```python
plot().hist(samples, bins="auto")
plot().hist(samples, bins=[0.0, 1.0, 2.0, 5.0])     # uneven bins, on purpose
```

`density=True` normalises the bars to integrate to 1, which is what you want when
overlaying a pdf on top:

```python
(plot()
    .hist(samples, bins=40, density=True, alpha=0.5, label="samples")
    .line(x, pdf, lw=2, label=r"$p(x)$")
    .legend()
    .show())
```

| Keyword | Meaning |
|---|---|
| `bins=` | bin count, explicit edges, or a numpy strategy name |
| `range=(lo, hi)` | span to bin over, dropping everything outside; the alternative to explicit edges, not an extra constraint on them |
| `density=` | normalise so the bars integrate to 1 |
| `cumulative=` | running total instead of per-bin counts |
| `weights=` | one weight per sample, instead of counting each as 1 |
| `orientation=` | `"vertical"` (default) or `"horizontal"` |
| `histtype=` | `"bar"` (default), `"barstacked"`, `"step"`, `"stepfilled"` |

**One sample per call.** matplotlib reads a 2-D array as one dataset *per column*;
`.hist()` rejects that outright rather than silently plotting something you didn't ask
for. Overlay two samples by chaining, which also lets each carry its own style:

```python
plot().hist(a, alpha=0.5, label="a").hist(b, alpha=0.5, label="b").legend().show()
```

Non-finite values are rejected at the `.hist()` call. Left alone they surface as
numpy's `autodetected range of [nan, nan] is not finite`, thrown from inside the draw
and naming nothing you wrote — filter first with `v[np.isfinite(v)]`.

A histogram is a summary, not a shape in the plane, so like `.heatmap()` it is **not**
pushed through an active `.transform()`.

---

## Heatmaps

```python
M = np.arange(12.0).reshape(3, 4)

plot().heatmap(M, cmap="magma", cbar_label=r"$|z|$").title("a matrix").show()
```

`annotate=True` writes each cell's value on top, flipping to light text over dark
cells. The default is **y-up, with the axis left alone**: cell `(0, 0)` sits at the
bottom-left, as in math. This is the opposite of matplotlib's `imshow` default, whose
"upper" origin inverts the y-axis so its labels descend from 0 at the top. Pass
`origin="upper"` when you want the matrix / `np.print` look, row 0 at top:

```python
# the matrix look, on purpose
plot().heatmap(M, origin="upper").show()
```

A format spec instead of `True` controls the annotation — and a bad spec raises at the
`.heatmap()` call, not once per cell mid-draw:

```python
plot().heatmap(M, annotate=".1f", colorbar=False).show()
```

**Naming rows and columns.** `x=`/`y=` are numeric *coordinates*, not names. To label a
matrix — a correlation matrix, a confusion matrix — leave them off and name the ticks,
which already sit at `0, 1, 2 ...` where the cells are:

```python
names = [rf"$X_{{{i}}}$" for i in range(n)]

(plot()
    .heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, cbar_label="correlation")
    .xticks(names, rotation=90).yticks(names)
    .title("Correlation matrix")
    .show())
```

`.xticks()`/`.yticks()` work on any plot, in either of matplotlib's two shapes —
`.xticks(names)` for names at `0, 1, 2 ...`, or `.xticks(pos, names)` to place them.
Extra keywords (`rotation=`, `fontsize=`, ...) style the labels, and are rejected up
front if you pass them with no labels to style. Names are `$...$`-checked like every
other label.

**Your own axes.** If the field lives on particular x and y values — uniform or not —
hand them in as cell *centres*. There is no `extent` for non-uniform spacing;
`x=`/`y=` are the general form and are placed with `pcolormesh`:

```python
xs = np.array([0.0, 1.0, 2.5, 6.0])      # len 4 = one per column
ys = np.array([0.0, 0.5, 3.0])           # len 3 = one per row

plot().heatmap(M, x=xs, y=ys, cbar_label=r"$z$", annotate=".0f").show()
```

Both vectors are required together and must be strictly monotonic — descending input is
accepted and normalised to ascending, with the values flipped to follow their cells, so
the axis is never silently inverted. `origin=` has no role on that path and is rejected.
`.xlim()`/`.ylim()` then extend the window exactly as anywhere else.

| Keyword | Meaning |
|---|---|
| `x=`, `y=` | cell-centre coordinates, uniform or non-uniform; rendered via `pcolormesh` |
| `extent=(left, right, bottom, top)` | place the grid in data coordinates; default is one unit per cell |
| `origin="lower"` / `"upper"` | which row is at the bottom (default `"lower"`, y-up); `"upper"` inverts the y-axis, matrix style |
| `vmin`, `vmax`, `cmap` | colour scaling |
| `colorbar`, `cbar_label` | the colorbar is on by default and gets its own axes |

The heatmap does **not** force equal aspect, so `.aspect(2.0)` or `.equal()` still wins —
`imshow` would otherwise silently override you. Non-finite cells are skipped by the
annotation rather than printing `nan`.

---

## Contours, constraints and feasible regions

The optimisation-textbook picture — objective contours, constraint boundaries, the
infeasible side shaded away so the feasible set is the one clean region left:

```python
import numpy as np
from fplot import plot

f = lambda x, y: (x - 2) ** 2 + (y - 1) ** 2
D = ((-2, 3), (-2, 3))
xs = np.sqrt(2 / 5) * np.array([2.0, 1.0])          # the constrained minimiser

(plot()
    .contour(f, D, levels=12, clabel=".1f")
    .constraint(lambda x, y: x**2 + y**2, D, rhs=2.0, label=r"$x^2 + y^2 \leq 2$")
    .constraint(lambda x, y: x + y, D, op=">=", rhs=0.5, color="C0", hatch="//",
                label=r"$x + y \geq \frac{1}{2}$")
    .scatter([xs[0]], [xs[1]], color="k", zorder=3, label=r"$x^*$")
    .equal().legend()
    .show())
```

Every function here takes `f(x, y)` or a point `f(v)` with `v = (x, y)`, numpy or
jax, so an objective written for an optimiser — `lambda v: v @ Q @ v` — plots unchanged.
Sampling happens at the call, so an `f` that raises, returns complex values, or is `nan`
everywhere fails at the link that introduced it.

### Contours

```python
plot().contour(f, D)                                 # level curves of f(x, y)
plot().contour(Z)                                    # data, on index coordinates
plot().contour(Z, x=xs, y=ys)                        # data on your own axes, 1-D or 2-D
plot().fn(f, D, kind="contour")                      # the same, via the dispatcher
```

`filled=True` shades the bands between levels and draws thin edges on top (`lines=False`
drops them). `clabel=` writes each level on its line — `True` for a default format, or a
format spec, which like `.heatmap(annotate=)` is checked at the call:

```python
Q = np.array([[2.0, 0.5], [0.5, 1.0]])

(plot()
    .contour(lambda v: v @ Q @ v, D, filled=True, levels=15, colorbar=True,
             cbar_label=r"$v^\top Q v$")
    .equal()
    .show())
```

| Keyword | Meaning |
|---|---|
| `levels=` | a count (matplotlib picks round values; default 10) or the values themselves, increasing |
| `filled=` | shade the bands between levels; needs at least 2 levels |
| `lines=` | with `filled=True`, thin line contours over the bands (default on) |
| `cmap=` / `colors=` | a colormap (default viridis), or one colour / one per level instead — not both |
| `clabel=` | `True` or a format spec like `".2f"`: label the lines inline |
| `colorbar=`, `cbar_label=` | off by default, unlike `.heatmap()` |
| `label=` | a legend entry, drawn as a line in the middle level's colour |
| `res=` | grid size for a function, `n` or `(nx, ny)`; default 200 |

One colour for every level (`colors="k"`) draws the negative levels dashed — that is
matplotlib's convention for monochrome contours; pass `negative_linestyles="solid"` to
turn it off. Other keywords go straight to `ax.contour` / `ax.contourf`.

### Constraints

`.constraint(g, domain, op="<=", rhs=0.0)` draws the constraint `g(x) <op> rhs`: its
boundary `g = rhs`, and — by default — the side where it **fails** shaded. Stack several
and the feasible set is what stays unshaded.

| `op` | Shaded by default | Boundary |
|---|---|---|
| `"<="`, `">="` | where the constraint fails | solid — it belongs to the set |
| `"<"`, `">"` | where the constraint fails | dashed — it does not |
| `"=="` | nothing | the curve `g = rhs`, which *is* the feasible set |

`shade="feasible"` flips which side is shaded and `shade=None` draws the boundary alone.
`hatch=` (any matplotlib pattern, `"//"`, `"xx"`, `".."`, ...) hatches the shaded side in
the constraint's colour, and `alpha=0` keeps the hatching but drops the tint. `lw=`/`ls=`
style the boundary, and other keywords go to it.

**Colours are picked for you**, from the [Okabe–Ito](https://jfly.uni-koeln.de/color/)
palette — the colour-blind-safe set recommended by *Nature Methods* — available as
`fplot.palette` (`palette["vermillion"]`, `["blue"]`, `["orange"]`, ...). Constraints
without `color=` take a new colour each — vermillion, blue, orange, purple, sky, yellow —
so stacked ones stay apart; green is left for `.feasible()`. Over a heatmap, a contour map
or domain colouring, colours too close to its colormap are skipped (blue over viridis,
vermillion over `"Reds"`), with black as the last resort; `.feasible()` gives up its green the same way. The choice is made when the plot
is drawn, so it holds whichever order the layers were added in. Arrows and vectors
get the same treatment, starting from blue and steering clear of the constraints' colours.

An equality constraint, Lagrange style — the minimiser is where a level curve of `f`
touches the constraint curve:

```python
(plot()
    .contour(lambda x, y: x + y, D, levels=[-3, -2, -1, 0, 1, 2, 3], colors="0.6",
             negative_linestyles="solid", clabel=".0f")
    .constraint(lambda x, y: x**2 + y**2, D, op="==", rhs=2.0, label=r"$x^2 + y^2 = 2$")
    .scatter([-1.0], [-1.0], color="k", zorder=3, label=r"$x^*$")
    .equal().legend()
    .show())
```

**On a 1-D domain** `g(x)` is sampled along the interval and the failing side becomes
full-height vertical bands, with the boundary points — refined between samples by linear
interpolation — as vertical rules. Overlay it on the graph of the objective:

```python
x = np.linspace(-3, 3, 400)

(plot(x, x**3 - 3 * x, label=r"$f$")
    .constraint(lambda x: x**2, (-3, 3), rhs=2.0, label=r"$x^2 \leq 2$")
    .grid().legend()
    .show())
```

A legend entry comes from `label=` as a swatch matching the shading (or a line, when
nothing is shaded) — matplotlib's own `legend()` can't read a contour set. A constraint
satisfied everywhere shades nothing and one satisfied nowhere shades everything; both
still frame the domain. Where `g` is `nan` nothing is shaded either way. The default grid
is `300 x 300` on a 2-D domain (`res=` to change it) and 500 points on a 1-D one.

### Feasible regions

`.feasible(gs, domain)` shades the set where **every** constraint holds, and outlines it.
A bare callable `g` means `g <= 0`; a tuple `(g, op)` or `(g, op, rhs)` says otherwise:

```python
(plot()
    .contour(f, D, levels=12, colors="0.7")
    .feasible([lambda x, y: x**2 + y**2 - 4,           # x^2 + y^2 <= 4
               (lambda x, y: y - x**2, ">="),          # y >= x^2
               (lambda x, y: x, "<=", 1.0)],           # x <= 1
              D, label="feasible")
    .equal().legend()
    .show())
```

It works on a 1-D domain the same way. One equality is allowed among the constraints, and
turns the feasible set into the arc of its curve where the others hold, drawn as a thick
line — two equalities would meet in isolated points, so that raises; mark those with
`.scatter()`. A constraint that can't be evaluated (`nan`) at a point leaves it unshaded.

Like `.heatmap()`, none of these is pushed through an active `.transform()`: a field is a
picture of values over the plane, not a shape in it.

---

## 3-D surfaces

```python
f = lambda x, y: np.sin(x) * np.cos(y)

plot().surface(f, ((-3, 3), (-3, 3))).labels(x=r"$x$", y=r"$y$", z=r"$f$").show()
```

`.surface()` draws `z = f(x, y)` as shaded, coloured faces with a mesh on top, and makes
the plot 3-D. It takes the same inputs as `.heatmap()`: a function and a domain (sampled
on a 61x61 grid; `res=` changes that), a matrix of heights over index coordinates, or a
matrix with your own `x=`/`y=`:

```python
plot().surface(Z)                              # heights over 0, 1, 2 ...
plot().surface(Z, x=xs, y=ys)                  # one x per column, one y per row
plot().surface(lambda v: v @ Q @ v, D)         # an objective written for one point v
```

`x=`/`y=` can also be 2-D, the same shape as the values, for a surface that isn't a graph
over the plane. The values are then the third coordinate, so a parametric sphere is:

```python
u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 61), np.linspace(0, np.pi, 31))

(plot()
    .surface(np.cos(v), x=np.cos(u) * np.sin(v), y=np.sin(u) * np.sin(v), color="C0")
    .equal()
    .show())
```

Chain `.equal()` here or the sphere is drawn as an egg. On 3-D axes it equalises all
three axes.

### The mesh

The mesh lines are the point of a surface plot, so they are on by default. There are
**16 lines per direction whatever the resolution**: `res=200` makes the faces smoother but
doesn't pack more lines in until the mesh is solid ink. A grid with fewer sample lines
than that, like a small data matrix, gets a line on every sample, which is the classic
`surf` look.

```python
plot().surface(f, D, mesh=8)              # 8 lines per direction
plot().surface(f, D, mesh=False)          # faces only
plot().surface(f, D, wireframe=True)      # the mesh alone, coloured by height
```

Each mesh line runs along a row or column of samples, so it lies exactly on the face edges
under it. Faces and lines are depth-sorted **together**, so a hill hides the lines behind
it. matplotlib's usual `plot_surface` + `plot_wireframe` pairing can't do that: it sorts
each one as a single block, so the wireframe either shows through every hill or vanishes
under the surface.

| Keyword | Meaning |
|---|---|
| `cmap=` | colormap for height (default `"viridis"`); an unknown name raises at the call |
| `color=` | one solid colour instead of a colormap |
| `vmin=`, `vmax=` | colour scaling; the data range by default |
| `mesh=` | `True` (16 lines per direction), a line count, or `False` |
| `mesh_color=`, `mesh_lw=` | mesh ink; translucent black at 0.6pt by default |
| `wireframe=` | draw the mesh alone, coloured by height unless `color=`/`mesh_color=` |
| `alpha=` | face opacity |
| `shade=` | light the faces from the left (default `True`); a colormapped surface gets only a little, so its colours still match the colorbar |
| `colorbar=`, `cbar_label=` | off by default for a surface (the z-axis already shows height) |
| `label=` | legend entry |

```python
(plot()
    .surface(f, D, cmap="magma", colorbar=True, cbar_label=r"$f(x, y)$")
    .view(40, -120)
    .show())
```

**Holes are fine.** Non-finite values (a pole, or `nan` outside where `f` is defined)
just drop the faces and mesh segments that touch them. You get no warnings and the axes
aren't stretched to infinity:

```python
plot().surface(lambda x, y: np.log(x**2 + y**2), ((-1, 1), (-1, 1)), res=61).show()
```

### Paths on a surface

`.line()`, `.scatter()` and `.text()` take a third coordinate, `z=`, and then draw in
3-D. Put an optimiser's iterates on its objective like this:

```python
f = lambda x, y: (1 - x)**2 + 5 * (y - x**2)**2

xs, ys = [-1.5], [2.0]
for _ in range(500):
    x, y = xs[-1], ys[-1]
    xs.append(x - 0.02 * (-2 * (1 - x) - 20 * x * (y - x**2)))
    ys.append(y - 0.02 * (10 * (y - x**2)))
xs, ys = np.array(xs), np.array(ys)

(plot()
    .surface(f, ((-2, 2), (-1, 3)), label=r"$f$")
    .line(xs, ys, f(xs, ys), color="r", lw=2, label="gradient descent")
    .scatter(xs[::50], ys[::50], f(xs[::50], ys[::50]), color="r", s=12)
    .text(1.0, 1.0, r"$x^*$", z=12, ha="center")
    .labels(x=r"$x$", y=r"$y$", z=r"$f$")
    .legend()
    .show())
```

The path is drawn **on top** of the surface. matplotlib's 3-D axes normally sort whole
artists by depth, which buries a line lying on a surface underneath it most of the time.
fplot turns that off and draws in layer order, the same rule as in 2-D, so later layers
and higher `zorder=` go on top. The catch is that a path running behind a hill also
shows through the hill. 3-D scatter points keep their full colour, without matplotlib's
fade-with-distance.

### Camera and axes

```python
saddle = lambda x, y: x**2 - y**2

(plot()
    .surface(saddle, ((-1.5, 1.5), (-1.5, 1.5)), vmin=-1, vmax=1)
    .labels(x=r"$x$", y=r"$y$", z=r"$x^2 - y^2$", title="saddle")
    .zlim(-1, 1)          # cuts the surface off at the box, as limits do in 2-D
    .view(30, -60)        # elevation, azimuth in degrees -- matplotlib's defaults
    .size(7, 6)
    .show())
```

Limits **clip** the surface. Each face and mesh segment that crosses the box is cut at
the boundary, so the edge is clean. matplotlib on its own leaves a surface sticking out
through the panes, and its `axlim_clip` turns the cut into spikes. The colours still
span the whole data range, so pass `vmin=`/`vmax=` to match, as above, and the colormap
is spent on what you can see.

`.zlabel()`, `.zlim()` and `.view()` mean nothing on a 2-D plot and raise there. A plot
is 3-D as soon as one layer is, and then every layer has to be: a 2-D `.line()` (no `z=`),
`.heatmap()` or `.hist()` on a 3-D plot raises rather than being silently flattened onto
`z = 0`. Put them side by side with `figure()` instead, where each subplot picks its own
projection:

```python
g = lambda x, y: np.sin(x) * np.cos(y)
D = ((-3, 3), (-3, 3))

figure(plot().surface(g, D).title("surface"),
       plot().heatmap(g, D).title("from above")).size(11, 4.5).show()
```

`plot(f, D)` with a 2-D domain is still a heatmap. Ask for the surface with
`plot().fn(f, D, kind="surface")`, or call `.surface()` directly.

### Animating it

`grow=True` raises the surface from flat to full height:

```python
plot().surface(f, D, grow=True).animate(48).save("rise.gif")
```

It rises from `z = 0`, or from the nearer end of the data's range when 0 lies outside
it, so the surface never starts outside the box.

---

## Arrows and vectors

A **vector is an arrow with its tail pinned to the origin** — `Vector` subclasses `Arrow`,
fixes `x0 = y0 = 0`, and moves the label from mid-shaft to just past the tip:

```python
(plot()
    .vector(2.0, 1.0, label=r"$v$")                    # from the origin
    .vector(jnp.array([1.0, -1.5]), label=r"$w$", color="C3")
    .arrow((-1.0, -1.0), (1.0, 2.0), label="free")     # tail and tip, both absolute
    .arrow(0.0, 0.0, 2.0, 1.0, color="0.7", ls=":")    # or four scalars
    .equal().xlim(-3, 3).ylim(-3, 3)
    .show())
```

Both accept either form: `.vector(x, y)` or `.vector(v)` for any 2-element sequence,
`.arrow(tail, tip)` or `.arrow(x0, y0, x, y)`.

> **Both of an arrow's endpoints are absolute.** matplotlib's `ax.arrow` takes a *delta*
> for its second pair; this doesn't. A matplotlib habit would silently mislead here.

Chain `.equal()` or the angles are a lie — the same reason the complex plane needs it.

`grow=True` makes either one animatable, sweeping the tip out along the shaft:

```python
plot().vector(2.0, 1.0, grow=True, label=r"$v$").equal().animate(60).save("v.mp4")
```

Because `Vector` inherits from `Arrow`, the registry resolves it through the MRO — there
is no separate `Vector` renderer, and `isinstance(v, Arrow)` holds.

---

## Axes and theme

```python
(plot(x, y)
    .labels(x=r"$t$", y=r"$v(t)$", title=r"$v = \frac{dx}{dt}$")
    .xlim(0, 10).ylim(-1, 1)
    .grid(alpha=0.3)
    .logy()
    .equal()                  # or .aspect(2.0)
    .math_axes()              # spines through the origin instead of a box
    .size(8, 5).dpi(150)
    .mathfont("stix")         # cm | stix | stixsans | dejavusans | dejavuserif
    .style("seaborn-v0_8")
    .show())
```

---

## Math labels

Any `$...$` span is typeset as math. **Each span is parsed by matplotlib's own parser at
the call that introduced it**, so a bad command fails at the offending link in the chain
rather than mid-render:

```python
plot(x, y).title(r"$\frac{1}{2}$")     # fine
plot(x, y).title(r"$\tfrac{1}{2}$")    # ValueError, here -- \tfrac is outside the subset
```

Three behaviors worth knowing, all verified against matplotlib rather than assumed:

| Label | What happens |
|---|---|
| `"cost ($)"` | Unbalanced `$` renders **literally**. Currency is fine, no error. |
| `"from $5 to $10"` | Balanced `$` around digits is **valid mathtext** and typesets silently wrong. `fplot` warns. |
| `r"from \$5 to \$10"` | Escaped. Literal, silent. |

So write currency with escaped dollars when there is more than one of them.

Mathtext is a *subset* of TeX, not TeX. Notably **`\begin{...}` environments do not
exist** — `\begin{pmatrix}` raises. Verified working alternatives for a matrix label:

```python
r"$\left[\substack{2 & 1\\0 & \frac{1}{2}}\right]$"    # bracketed array
r"$\mathrm{diag}(2, \frac{1}{2})$"                      # or just name it
r"$\binom{2}{1}$"
```

`\frac`, `\sqrt[n]{}`, `\sum_{}^{}`, `\hat{\imath}`, `\mathbb`, `\mathrm`, `\substack`,
`\genfrac`, `\left...\right` and the usual Greek and relation tables all work. `\tfrac`
does not. You don't have to memorize the boundary — an unsupported command raises at the
call that introduced it, with matplotlib's own parser message attached.

`usetex()` opts into a real TeX install. There is no TeX on this machine, so it probes
for `latex` and `dvipng`, warns, and falls back to mathtext — rather than letting
matplotlib raise a `RuntimeError` deep inside the draw:

```python
plot(x, y).usetex().save("fig.pdf")   # RuntimeWarning, renders via mathtext
```

---

## Equations

Hand `plot()` LaTeX and it typesets it — no `$...$`, no axes, a canvas cut to fit:

```python
plot(r"e^{i\pi} + 1 = 0").show()
```

**Several lines.** Rows break on TeX's `\\`, and on newlines; a list is one row per
string. `&` aligns the rows the way `align` does — so a derivation lines up on its `=`:

```python
plot(r"f(x) &= (x+1)^2 \\ &= x^2 + 2x + 1").show()

plot([r"\nabla f(x^*) = 0", r"\nabla^2 f(x^*) \succeq 0"]).show()
```

A block pasted straight out of your notes works as is. `\begin{align*}`…`\end{align*}`
(and `align`, `aligned`, `equation`, `gather`, `split`, `multline`), `\[ \]`, `$$`, and
`\label`, `\tag`, `\nonumber` are stripped before typesetting:

```python
plot(r"""
\begin{align*}
    \mathcal{L}(x, \lambda) &= f(x) + \lambda^\top g(x)        \label{eq:lagrangian} \\
    x_{k+1}                 &= x_k - \frac{f'(x_k)}{f''(x_k)}
\end{align*}
""").title("Lagrangian / Newton").show()
```

**Your own row separator.** `delim=` replaces the newline split, so newlines become
plain whitespace and one long equation can span several source lines. `\\` always
breaks a row regardless — at the top level it can't mean anything else:

```python
plot("a = 1; b = 2; c = a + b", delim=";")
plot(["x = 1; y = 2", "z = 3"], delim=";")          # 3 rows: delim splits each item too
```

**Beside data.** `.equation()` is an ordinary layer, anchored in axes fractions. `ha`
and `va` say which side of the block sits on the anchor:

```python
(plot(x, x**2)
    .equation(r"y &= x^2 \\ y' &= 2x", at=(0.05, 0.95), ha="left", va="top", size=14)
    .grid()
    .show())
```

| Keyword | Meaning |
|---|---|
| `delim=` | row separator replacing newlines; `\\` always breaks |
| `at=(x, y)` | anchor, in axes fractions; default the centre |
| `ha`, `va` | which side of the block sits on the anchor; `ha` also aligns rows without `&` |
| `size=` | font size in points (default 18) |
| `spacing=` | gap between rows, in units of `size` |
| `color=`, ... | anything else goes to each `ax.text` |

Some things worth knowing, all of them consequences of mathtext being a subset of TeX:

- **Fractions are display size.** mathtext typesets everything inline, which shrinks a
  `\frac` to subscript size. A top-level `\frac` is promoted to `\dfrac`; nested ones
  stay small, as in TeX's display style.
- **A row with `$` in it is text.** `"where $x > 0$"` renders as prose with inline math,
  rather than being wrapped as one big formula.
- **`\\` and `&` inside braces are left alone**, so `\substack{a \\ b}` still works.
  Matrix environments (`pmatrix`, `bmatrix`, ...) are *not* stripped; mathtext has no
  environments, so they raise at the call like any other unsupported command.
- Every cell is parsed when you call `plot()` / `.equation()`, so a typo fails at that
  line, not at `.show()`.

Left at the default `.size()`, an equation-only plot shrinks its canvas to the content.
Any other `.size()` is kept exactly. Inside a `figure()` grid it is just another panel.

---

## Linear transformations of the plane

```python
import numpy as np

A = np.array([[2.0, 1.0], [0.0, 0.5]])

(plot()
    .transform(A, det=True, eigen=True)
    .xlim(-4, 4).ylim(-4, 4)
    .title(r"$A = \left[\substack{2 & 1\\0 & \frac{1}{2}}\right]$")
    .show())
```

`.transform()` bundles a warped grid, basis arrows, and optional determinant and
eigenvector overlays, then sets equal aspect. Under the hood the foreground grid spans
far beyond the visible frame and is mapped **pointwise**, so a shear doesn't drag the
grid's ends into view.

Convention: **column vectors**, `A @ p`. This is the transpose of manim's internal
row-vector form, though manim's user-facing `apply_matrix` argument already matches.

### Layers added after `.transform()` are pushed through it too

```python
(plot()
    .transform(A, det=False)
    .vector(1.0, 0.0, label=r"$v$")       # drawn at A @ (1, 0), not at (1, 0)
    .unit_circle()                        # drawn as the ellipse A maps the circle to
    .equal().show())
```

`.transform(A)` arms an **active warp**: `.vector()`, `.arrow()`, `.line()`, `.scatter()`,
`.unit_circle()` and `.phasor()` called afterwards have their coordinates pushed through
`A` before they are drawn, so a vector or a unit circle plotted under a transform lands
in the same warped picture as the grid instead of ignoring it. Layers added *before*
`.transform()` are unaffected. `.phasor(..., arc=True)` is rejected under an active
transform -- a circular angle sweep is not preserved by a general linear map.

### Animating it

```python
ROT90 = np.array([[0.0, -1.0], [1.0, 0.0]])

(plot()
    .transform(ROT90)
    .xlim(-3, 3).ylim(-3, 3)
    .animate(frames=60, fps=30)
    .save("rotate.mp4"))
```

The default interpolation is **polar / shortest-path**: factor `A = U @ P`, take the
rotation angle of `U`, and run `R(t·θ) @ ((1-t)I + t·P)`. The rotation is carried by the
angle; only the symmetric stretch is lerped.

The naive alternative is available and is *not* the default for a concrete reason:

```python
plot().transform(-np.eye(2), mode="entrywise").animate(60).save("bad.mp4")
```

For `A = -I` that gives `(1-2t)I`, which is **singular at t=0.5** — the whole plane
collapses to a point and the determinant crosses zero, staging a fake orientation
reversal for a map that reverses nothing. Polar sweeps a genuine 180° turn with `det = 1`
throughout.

### When `det(A) < 0`

There is no clean animation available, and that's a fact about the group, not a
limitation: `GL(2,ℝ)` has two connected components with `I` in the other one, so by the
intermediate value theorem *every* continuous path crosses `det = 0`. `fplot` splits off
a fixed reflection and opens it as `diag(1, 1-2t)`, so the plane degenerates exactly once
and onto a **line** — reading as a turn-over rather than an implosion.

Complex eigenvalues have no invariant real line, so the eigen overlay suppresses the rays
and annotates the rotation angle instead. Singular matrices never hit `np.linalg.inv`.

### Lower-level pieces

```python
from fplot import transform as tf

U, P = tf.polar(A)                    # A = U @ P
M    = tf.interpolator(A, "polar")    # M(0) = I, M(1) = A
tf.eigen_rays(A)                      # (values, unit vectors) or None if complex
tf.is_singular(A)
tf.rot(np.pi / 3)

plot().add(tf.grid(A)).add(tf.basis(A)).equal().show()   # compose by hand
```

---

## The complex plane

```python
(plot()
    .argand(extent=2.0, ticks=0.5)
    .unit_circle(6, labels="exp")
    .phasor(1 + 1j, arc=True, label=r"$z$")
    .title(r"sixth roots of unity")
    .show())
```

`.unit_circle(n)` marks the `n`-th roots of unity; `labels` is `"index"`, `"power"`,
`"exp"`, or `None`. A phasor with non-zero `spin` becomes animatable:

```python
plot().argand(extent=1.5).unit_circle().phasor(1 + 0j, spin=1.0).animate(48).save("spin.gif")
```

All of these set equal aspect for you. That isn't cosmetic — without it the unit circle
is an ellipse and every angle it shows is a lie.

### Domain colouring

```python
f = lambda z: (z ** 3 - 1) / z

plot().domain_color(f, re=(-2, 2), im=(-2, 2), res=600).title(r"$\frac{z^3-1}{z}$").show()
```

Phase maps to hue in **OKLAB**, not HSV — HSL/HSV phase maps aren't perceptually uniform
and streak. Modulus maps to lightness through `x/(x+1)`, so zeros are black and poles
white, with contour emphasis on `|z| = 1` and weaker bands at `2^k`. Poles, zeros, and
NaN are handled without warning spew.

The colour mapping is reusable on its own:

```python
from fplot import complexplane as cx

cx.complex_srgb(z)                       # (...,3) float sRGB from a complex array
cx.oklab_to_srgb(L, a, b)
cx.domain_rgb(f, (-2, 2), (-2, 2), 400)  # evaluate and colour in one step
cx.roots_of_unity(5)
```

No code is taken from `cplot` — it's GPL-3.0 and unreleased since 2022. This is
implemented from the published OKLAB formulation.

---

## Animation

`.animate()` marks the spec; the renderer builds a `FuncAnimation` at terminal time.
The frame parameter is eased and handed to each animatable layer as `t ∈ [0,1]`:

```python
.animate(frames=60, fps=30, repeat=True, ease="smooth")   # or ease="linear"
```

Only layers whose renderer returns an update callable can move — currently the transform
layers, a spinning phasor, growing arrows and vectors, and `.surface(..., grow=True)`. Animating a spec with nothing animatable raises rather than
silently producing a still.

Output picks itself from the extension: `.mp4` / `.gif` / `.webm` go through the
animation writer (ffmpeg), anything else saves a still frame.

---

## Terminals

```python
p.show()                      # GUI window (macosx backend here)
p.save("fig.png", dpi=200)    # any matplotlib format, or mp4/gif when animated
fig, anim = p.figure()        # raw matplotlib, for escape-hatch tweaking
```

In Jupyter, a static spec renders through `_repr_png_` and an animated one through
`_repr_html_` (JS animation, no ffmpeg needed) — so returning the builder from a cell
just works:

```python
plot(x, y).grid().title(r"$\sin\theta$")     # last line of a cell, no .show() needed
```

Keep a reference to the animation if you built it via `.figure()`; matplotlib
garbage-collects an unreferenced `FuncAnimation`.

---

## Subplots

`Figure` is the same fluent, immutable pattern as `Plot`, one level up: it holds a grid
of independent `Plot` chains instead of layers.

```python
import numpy as np
from fplot import figure, plot

x = np.linspace(0, 2 * np.pi, 200)

(figure()
    .add(plot(x, np.sin(x)).title(r"$\sin$"))
    .add(plot(x, np.cos(x)).title(r"$\cos$"))
    .shape(1, 2)
    .size(10, 4)
    .show())
```

`figure(p1, p2, ...)` is shorthand for `figure().add(p1).add(p2)...`. Each subplot keeps
its own layers, axes settings (title, limits, aspect, ...) and even its own
`.transform()`/`.animate()` -- `Figure` just gives each one its own matplotlib axes.

Without `.shape()`, subplots lay out in a single row. Give either dimension and the
other is inferred; give both and the grid must have at least as many cells as plots.
`.size()`/`.dpi()` set the whole canvas and override any subplot's own `.size()`/`.dpi()`.

**The grid you ask for is the grid you get.** `.shape(rows, cols)` is `(rows, cols)`, in
that order, and rows your plots never reach are dropped rather than drawn as a blank
band:

```python
figure(*p24).shape(7, 4)     # 24 plots fill 6 rows -> a 6x4 grid, no empty 7th row
figure(*p23).shape(7, 4)     # 23 plots still need 6 rows; the spare cell is hidden
figure(*p28).shape(7, 4)     # 28 plots fill it exactly -> 7x4
```

A partly-filled last row keeps its spare cells hidden, so only whole empty rows go. The
canvas is then sized for the rows that actually appear.

### The canvas grows with the grid

`.size()` is optional. Left alone, **each cell gets the canvas a standalone `Plot`
would get**, so a grid zooms out instead of squeezing every subplot into a thumbnail:

```python
fig = figure().shape(7, 4)
for i in range(n):
    fig = fig.add(plot().hist(X[:, i]).title(rf"$X_{{{i}}}$").grid())
fig.show()          # 4 x 6.4in wide, 7 x 4.8in tall, capped at 30in a side
```

A 1x1 `Figure` therefore comes out exactly the size a lone `Plot` does, and a subplot's
own `.size()` sets the per-cell size. Past 30 inches a side the canvas stops growing —
at that point the layout pass, not the canvas, is what keeps things legible.

Remember `Figure` is immutable like `Plot`: `fig.add(...)` returns a **new** figure. A
loop has to rebind (`fig = fig.add(...)`); `[fig.add(p) for p in plots]` builds a pile of
one-plot figures and throws them all away.

### Layout is tight by default

Nothing needs a layout call, and nothing needs `matplotlib.pyplot`:

```python
figure(p1, p2, p3).shape(3, 1).show()     # titles and tick labels already clear
```

This is on by default because it has to be — matplotlib's subplot gaps are a fixed
*fraction* of the canvas, so on a grid one row's tick labels collide with the next row's
title no matter how large the figure is. Only a pass that measures the text fixes it.

It is `tight_layout`, not the `constrained` engine: constrained re-solves on every draw,
which is slow and visibly jittery once `.animate()` starts moving artists, and it divides
by zero outright on the axes a `.heatmap()` colorbar steals space from. When a figure is
too cramped to lay out at all (equal aspect on a log scale, say), matplotlib declines and
changes nothing — the same picture you'd have had anyway, so `fplot` doesn't pass the
warning on.

### `.show()` fits the window to your screen

A canvas larger than the display gets scaled down by the window manager, which shrinks
every label with it — so a 25x30in grid opens unreadable however well it was laid out.
`.show()` therefore measures the screen and shrinks the canvas to fit, scaling the text
by the same factor so the picture stays proportionally identical, just smaller:

```python
figure(*plots).shape(7, 4).show()    # 25.6x28.8in canvas -> a window that fits 1:1
```

Aspect is preserved, so nothing is distorted, and a figure that already fits is left
exactly alone — a lone `plot()` never changes. Text scaling stops at 60% of the base
size; past that the labels keep their size and the axes give up the room instead.

**Only `.show()` does this.** `.save()` and `.figure()` never consult the display, because
a written file must not come out a different size depending on which monitor happened to
be attached.

| | |
|---|---|
| `.fit_screen(False)` | opt out; the window opens at the literal `.size()` |
| `FPLOT_SCREEN=2560x1440` | override the probe — useful in CI, over SSH, or when a scaled display is guessed wrong |

The probe asks `tkinter` first, then the platform (`system_profiler` on macOS, `xrandr`
on X11/Wayland, `GetSystemMetrics` on Windows), takes the *logical* pixel count rather
than the native one so a HiDPI panel isn't read as twice its usable size, and caches the
answer for the process. Headless, or with no toolkit available, it reports nothing and
the canvas is left alone rather than guessed at.

Animating several subplots at once works as long as every animated one calls
`.animate()` with the same `frames`/`fps`/`ease` -- they are driven by one shared
`FuncAnimation`, so mismatched settings raise rather than silently picking one:

```python
(figure()
    .add(plot().transform(ROT90).animate(60, 30))
    .add(plot().transform(-ROT90).animate(60, 30))
    .shape(1, 2)
    .save("both.mp4"))
```

`Figure.figure()` / `.show()` / `.save()` mirror `Plot`'s terminals.

---

## Extending it

Layers are plain frozen dataclasses and renderers are registered by type, so a new visual
lives entirely in its own file:

```python
from dataclasses import dataclass, field
from fplot import Layer, Drawn, renders

@dataclass(frozen=True, eq=False)        # eq=False is required -- see below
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

`Drawn.update` is optional; supply it and the layer becomes animatable.
A layer that draws on 3-D axes overrides `projection()` to return `"3d"`; the renderer
creates the axes to match and refuses a plot that mixes it with 2-D-only layers.

**`eq=False` is not optional.** `Layer` declares it, and a subclass that omits it would
inherit a z-only `__eq__` — making any two same-type layers at the same z compare equal
and collide in a set, whatever their data.

---

## Notes

- `import fplot` does **not** import matplotlib. The backend loads on first draw, and the
  mathtext parser only when a label actually contains math. `.surface()` is the one
  exception that imports matplotlib (never pyplot) at the call, to validate its colormap
  and colours up front.
- 3-D surfaces lean on a few private matplotlib internals (`_zsortfunc`, `_faces`, ...)
  to depth-sort faces and mesh together; each use is commented in `_surface.py`, and a
  matplotlib upgrade is the first suspect if surfaces break.
- The `$...$` guard rejects unsupported commands at call time but can't know what a label
  *means*; the currency warning is a heuristic on spans that start with a digit.
- Version is pinned statically in `pyproject.toml`.

---

## Tests

```bash
.venv/bin/python -m pytest tests -q
```
