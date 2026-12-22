# fplot

fplot is a clean way to plot mathematics in Python.
You import one function, `plot`, and you chain calls on it.
You give it a function, data, a constraint, a surface or a LaTeX equation, and it draws it with matplotlib.
There is no `meshgrid`, no axes bookkeeping and no hand-placed equation text.

> Built using [Claude Code](https://claude.com/claude-code).

![fplot: an optimisation problem, its picture, its surface and a complex function](docs/gallery/hero.png)

<details>
<summary>Code for this figure</summary>

<!-- gallery: hero -->
```python
from fplot import figure, plot

f = lambda x, y: (x - 2) ** 2 + (y - 1) ** 2
D = ((-2, 3), (-2, 3))

figure(
    plot(r"\min_{x}\ f(x) \\ \mathrm{s.t.}\ \|x\|^2 \leq 2").title("the problem"),
    plot().contour(f, D, levels=12).constraint(lambda x, y: x**2 + y**2, D, rhs=2.0, label=r"$\|x\|^2 \leq 2$")
          .equal().legend().title("its picture"),
    plot().surface(f, D).title("in 3-D"),
    plot().domain_color(lambda z: (z**3 - 1) / z, re=(-2, 2), im=(-2, 2)).title(r"$\frac{z^3 - 1}{z}$"),
).shape(1, 4).size(22, 5).show()
```

</details>

---

## Install

fplot needs Python 3.11 or later. It installs matplotlib and numpy.

```bash
pip install "fplot @ git+https://github.com/tom-bakker-stack/fplot.git"
```

To use it as a dependency of another project, add it to that project's `pyproject.toml`:

```toml
dependencies = ["fplot @ git+https://github.com/tom-bakker-stack/fplot.git"]
```

---

## Usage

Every chain starts with `plot(...)` and ends with `.show()` or `.save("file.png")`.

### A function

Give a function and an interval. fplot samples it for you.

<!-- gallery: function -->
```python
import numpy as np
from fplot import plot

plot(lambda x: np.sin(3 * x) / x, (-5, 5)).grid().title(r"$\frac{\sin 3x}{x}$").show()
```

![function](docs/gallery/function.png)

### Data, functions and samples together

<!-- gallery: functions -->
```python
import numpy as np
from fplot import plot

x = np.linspace(0, 2 * np.pi, 200)
px = np.linspace(0, 2 * np.pi, 9)

(plot(lambda t: np.sin(t) * np.exp(-t / 4), (0, 2 * np.pi), label=r"$e^{-t/4}\sin t$")
    .line(x, np.cos(x) / 2, ls="--", label=r"$\frac{1}{2}\cos t$")
    .scatter(px, np.sin(px) * np.exp(-px / 4), zorder=3, label="samples")
    .labels(x=r"$t$", title="a curve, data and samples in one chain")
    .grid().legend()
    .show())
```

![functions](docs/gallery/functions.png)

### An equation

A LaTeX string is a figure of its own. `&` aligns the rows, as in a LaTeX `align` block.

<!-- gallery: equation -->
```python
from fplot import plot

plot(r"""
    \mathcal{L}(x, \lambda) &= f(x) + \lambda^\top g(x) \\
    x_{k+1}                 &= x_k - \frac{f'(x_k)}{f''(x_k)}
""").title("Lagrangian / Newton").show()
```

![equation](docs/gallery/equation.png)

### A constrained problem

Contours, constraints and points chain onto one picture.

<!-- gallery: constraints -->
```python
import numpy as np
from fplot import plot

f = lambda x, y: (x - 2) ** 2 + (y - 1) ** 2
D = ((-2, 3), (-2, 3))
xs = np.sqrt(2 / 5) * np.array([2.0, 1.0])

(plot()
    .contour(f, D, levels=12, clabel=".1f")
    .constraint(lambda x, y: x**2 + y**2, D, rhs=2.0, label=r"$x^2 + y^2 \leq 2$")
    .constraint(lambda x, y: x + y, D, op=">=", rhs=0.5, color="C0", hatch="//",
                label=r"$x + y \geq \frac{1}{2}$")
    .scatter([xs[0]], [xs[1]], color="k", zorder=3, label=r"$x^*$")
    .equal().legend()
    .show())
```

![constraints](docs/gallery/constraints.png)

The same picture in plain matplotlib needs a mesh grid and a mask for each constraint:

```python
import numpy as np
import matplotlib.pyplot as plt

x = np.linspace(-2, 3, 200)
X, Y = np.meshgrid(x, x)
fig, ax = plt.subplots()
cs = ax.contour(X, Y, (X - 2) ** 2 + (Y - 1) ** 2, levels=12)
ax.clabel(cs, fmt="%.1f")
ax.contourf(X, Y, X**2 + Y**2, levels=[2, np.inf], colors="C1", alpha=0.3)
ax.contour(X, Y, X**2 + Y**2, levels=[2], colors="C1")
ax.contourf(X, Y, X + Y, levels=[-np.inf, 0.5], colors="none", hatches=["//"])
ax.scatter(*(np.sqrt(2 / 5) * np.array([2.0, 1.0])), color="k", zorder=3)
ax.set_aspect("equal")
plt.show()
```

### Chains are immutable

Every call returns a new plot and leaves the old one unchanged.
You can build a base once and branch from it.

<!-- gallery: immutable -->
```python
import numpy as np
from fplot import figure, plot

base = plot(np.sin, (0, 2 * np.pi), label=r"$\sin$").grid()

with_cos = base.line(np.cos, (0, 2 * np.pi), label=r"$\cos$").legend()
with_samples = base.scatter(np.arange(7), np.sin(np.arange(7)), zorder=3)

figure(base.title("base"), with_cos.title("base + cos"), with_samples.title("base + samples")).size(15, 4).show()
```

![immutable](docs/gallery/immutable.png)

`base` still holds one layer after both branches. Nothing is drawn until `.show()` or `.save()`.

### Subplots

`figure(...)` puts independent plots on one grid.

<!-- gallery: subplots -->
```python
import numpy as np
from fplot import figure, plot

g = lambda x, y: np.sin(x) * np.cos(y)
D = ((-3, 3), (-3, 3))

figure(plot().surface(g, D).title("surface"),
       plot().heatmap(g, D).title("from above"),
       plot().contour(g, D, filled=True, levels=15).title("level sets")).size(15, 4.5).show()
```

![subplots](docs/gallery/subplots.png)

---

## Gallery

### Histograms with a density on top

<!-- gallery: histogram -->
```python
import numpy as np
from fplot import plot

samples = np.random.default_rng(0).normal(0.0, 1.0, 5_000)
x = np.linspace(-4, 4, 200)

(plot()
    .hist(samples, bins=40, density=True, alpha=0.5, label="samples")
    .line(x, np.exp(-x**2 / 2) / np.sqrt(2 * np.pi), lw=2, label=r"$\mathcal{N}(0, 1)$")
    .labels(x=r"$x$", y="density")
    .legend()
    .show())
```

![histogram](docs/gallery/histogram.png)

### Heatmaps of matrices

<!-- gallery: heatmap -->
```python
import numpy as np
from fplot import plot

rng = np.random.default_rng(1)
corr = np.corrcoef((rng.normal(size=(200, 6)) @ rng.normal(size=(6, 6))).T)
names = [rf"$X_{{{i}}}$" for i in range(6)]

(plot()
    .heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, annotate=".2f", cbar_label="correlation", origin="upper")
    .xticks(names).yticks(names)
    .title("Correlation matrix")
    .show())
```

![heatmap](docs/gallery/heatmap.png)

### Feasible regions

<!-- gallery: feasible -->
```python
from fplot import plot

f = lambda x, y: (x - 2) ** 2 + (y - 1) ** 2
D = ((-2.5, 2.5), (-1, 3))

(plot()
    .contour(f, D, levels=12, colors="0.7")
    .feasible([lambda x, y: x**2 + y**2 - 4,          # x^2 + y^2 <= 4
               (lambda x, y: y - x**2, ">="),         # y >= x^2
               (lambda x, y: x, "<=", 1.0)],          # x <= 1
              D, label="feasible")
    .equal().legend()
    .show())
```

![feasible](docs/gallery/feasible.png)

### A path on a 3-D surface

<!-- gallery: surface -->
```python
import numpy as np
from fplot import plot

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
    .labels(x=r"$x$", y=r"$y$", z=r"$f$")
    .legend()
    .show())
```

![surface](docs/gallery/surface.png)

### Linear transformations, also animated

<!-- gallery: transform -->
```python
import numpy as np
from fplot import plot

A = np.array([[2.0, 1.0], [0.0, 0.5]])

(plot()
    .transform(A, det=True, eigen=True, width=0.6, color="#A9C4F5")   # a light grid, so the eigen lines stand out
    .xlim(-7, 7).ylim(-7, 7)
    .title(r"$\det A = 1,\ \lambda \in \{2, \frac{1}{2}\}$")
    .show())
```

![transform](docs/gallery/transform.png)

Replace `.show()` with `.animate(frames=60).save("shear.gif")` to watch the plane move from the identity to `A`:

![animated transform](docs/gallery/transform.gif)

### The complex plane

<!-- gallery: argand -->
```python
from fplot import plot

(plot()
    .argand(extent=2.0, ticks=0.5)
    .unit_circle(6, labels="exp")
    .phasor(1 + 1j, arc=True, label=r"$z$")
    .title("sixth roots of unity")
    .show())
```

![argand](docs/gallery/argand.png)

---

## More

- [`docs/DESIGN.md`](docs/DESIGN.md): how fplot works. It covers immutable specs, lazy rendering, the array contract, built-in help and how to add your own layer types.
- [`docs/REFERENCE.md`](docs/REFERENCE.md): every method and option, with examples.
- `fplot.help()` in a terminal: the API, generated from the code.

## Development

```bash
git clone https://github.com/tom-bakker-stack/fplot.git && cd fplot
python3.14 -m venv .venv
.venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest tests -q            # run the tests
.venv/bin/python docs/gallery.py               # re-render the images in this README
```
