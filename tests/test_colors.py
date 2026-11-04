""" Automatic colours for arrows and vectors: distinct, and visible over a colormap """
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb, to_rgba
from matplotlib.patches import FancyArrowPatch

from fplot import plot
from fplot._basic import Arrow
from fplot._colors import ARROW_COLORS, MIN_CONTRAST, _lab, auto_colors

D = ((-2.0, 2.0), (-2.0, 2.0))
XY = lambda x, y: x * y                    # noqa: E731
DISK = lambda x, y: x**2 + y**2 - 1        # noqa: E731


def arrows(p):
    """ The colour each arrow / vector will be drawn in """
    return [L.kw["color"] for L in auto_colors(p.spec.layers) if isinstance(L, Arrow)]


def contrast(c, cmap):
    back = _lab(matplotlib.colormaps[cmap](np.linspace(0, 1, 64)))
    return np.min(np.linalg.norm(back - _lab(to_rgb(c)), axis=1))


def test_a_lone_arrow_is_blue():
    from fplot import palette as P
    assert arrows(plot().arrow((0, 0), (1, 1))) == [P["blue"]]
    assert arrows(plot().vector(1.0, 2.0)) == [P["blue"]]


def test_every_automatic_colour_is_okabe_ito():
    from fplot import palette as P
    from fplot._colors import COLORS, FEASIBLE_COLOR
    assert set(COLORS) | set(ARROW_COLORS) | {FEASIBLE_COLOR} <= set(P.values())
    assert len(P) == 8


def test_arrows_and_vectors_share_one_cycle():
    p = plot().vector(1.0, 0.0).arrow((0, 0), (1, 1)).vector(0.0, 1.0)
    assert arrows(p) == list(ARROW_COLORS[:3])


def test_an_explicit_colour_is_kept_and_still_takes_its_turn():
    p = plot().vector(1.0, 0.0, color="k").vector(0.0, 1.0).vector(1.0, 1.0, fc="m", ec="m")
    got = auto_colors(p.spec.layers)
    assert got[0].kw == {"color": "k"} and got[1].kw == {"color": ARROW_COLORS[1]}
    assert "color" not in got[2].kw                         # fc/ec given: left alone


def test_arrows_avoid_the_constraints_colours():
    p = plot().constraint(DISK, D).constraint(DISK, D).vector(1.0, 0.0).vector(0.0, 1.0)
    regions = [L.color for L in auto_colors(p.spec.layers)[:2]]
    assert not set(arrows(p)) & set(regions)


def test_arrows_stand_out_from_the_heatmap_underneath():
    for cmap in ("viridis", "Blues", "coolwarm"):
        p = plot().heatmap(XY, D, cmap=cmap).vector(1.0, 0.0).vector(0.0, 1.0)
        got = arrows(p)
        assert len(set(got)) == 2 and all(contrast(c, cmap) >= MIN_CONTRAST for c in got), (cmap, got)


def test_the_drawn_arrow_and_its_label_use_the_chosen_colour():
    fig, _ = plot().fn(XY, D).vector(1.0, 1.0, label="$v$").figure()
    ax = fig.axes[0]
    (a,) = [p for p in ax.patches if isinstance(p, FancyArrowPatch)]
    (t,) = [t for t in ax.texts if t.get_text() == "$v$"]
    c = to_rgba(arrows(plot().fn(XY, D).vector(1.0, 1.0))[0])
    assert np.allclose(a.get_edgecolor(), c) and np.allclose(to_rgba(t.get_color()), c)
    assert not np.allclose(c, to_rgba(ARROW_COLORS[0]))    # blue would sink into viridis
    plt.close(fig)


def test_an_arrow_label_sits_beside_the_shaft_not_on_it():
    fig, _ = (plot().arrow((0, 0), (1, -1), label=r"$\nabla g$").arrow((0, 0), (0, 1), label="up")
              .equal().figure())
    fig.canvas.draw()
    ax, r = fig.axes[0], fig.canvas.get_renderer()
    for text, (x0, y0, x1, y1) in ((r"$\nabla g$", (0, 0, 1, -1)), ("up", (0, 0, 0, 1))):
        (t,) = [t for t in ax.texts if t.get_text() == text]
        box = t.get_window_extent(r)
        # sample the shaft in display space: no point of it may fall inside the label
        pts = ax.transData.transform(np.linspace((x0, y0), (x1, y1), 50))
        assert not any(box.contains(*p) for p in pts), text
    plt.close(fig)
