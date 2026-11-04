""" Level sets: contour maps, constraints with a shaded side, and feasible regions """
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.lines import Line2D
from matplotlib.patches import PathPatch, Rectangle

from fplot import figure, plot
from fplot._level import Constraint, Contour, Feasible

jnp = pytest.importorskip("jax.numpy")

D = ((-2.0, 2.0), (-2.0, 2.0))
DISK = lambda x, y: x**2 + y**2           # noqa: E731
Q = np.array([[2.0, 0.5], [0.5, 1.0]])


# -- helpers -----------------------------------------------------------------

def _fig(p):
    """ Render with every warning promoted to an error: no matplotlib spew allowed """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, _ = p.figure()
        fig.canvas.draw()
    return fig


def _contours(ax, *, filled: bool):
    return [c for c in ax.collections if getattr(c, "filled", None) is filled]


def _shaded(ax, pt) -> bool:
    """ Whether any filled contour set on ax covers the data point pt

    contourf hands back compound paths, outer rings plus holes, and Path.contains_point
    ignores the holes -- so count the rings around pt instead: odd means inside.
    """
    from matplotlib.path import Path
    for cs in _contours(ax, filled=True):
        for path in cs.get_paths():
            rings = path.to_polygons(closed_only=False)
            if sum(Path(r).contains_point(pt) for r in rings if len(r) > 2) % 2:
                return True
    return False


def _bands(ax) -> list[tuple[float, float]]:
    """ (lo, hi) of every axvspan band, sorted """
    out = []
    for p in ax.patches:
        if isinstance(p, Rectangle):
            x0 = p.get_x()
            out.append((x0, x0 + p.get_width()))
    return sorted(out)


def _vlines(ax) -> list[Line2D]:
    return [l for l in ax.lines if len(l.get_xdata()) == 2 and l.get_xdata()[0] == l.get_xdata()[1]]


def _legend_texts(ax) -> list[str]:
    leg = ax.get_legend()
    return [] if leg is None else [t.get_text() for t in leg.get_texts()]


def _proxy(ax, label):
    leg = ax.get_legend()
    i = [t.get_text() for t in leg.get_texts()].index(label)
    return leg.legend_handles[i]


# -- contour: inputs -----------------------------------------------------------

def test_contour_from_data_uses_index_coordinates():
    Z = np.arange(20.0).reshape(4, 5)
    fig = _fig(plot().contour(Z, levels=[3.0, 7.0, 11.0]))
    ax = fig.axes[0]
    (cs,) = _contours(ax, filled=False)
    assert list(cs.levels) == [3.0, 7.0, 11.0]
    assert ax.get_xlim() == (0.0, 4.0) and ax.get_ylim() == (0.0, 3.0)
    plt.close(fig)


def test_contour_from_data_on_user_axes_1d_and_2d():
    Z = np.add.outer(np.arange(3.0), np.arange(4.0))
    xs, ys = np.array([0.0, 1.0, 3.0, 7.0]), np.array([10.0, 11.0, 15.0])
    fig = _fig(plot().contour(Z, x=xs, y=ys))
    assert fig.axes[0].get_xlim() == (0.0, 7.0)
    assert fig.axes[0].get_ylim() == (10.0, 15.0)
    plt.close(fig)
    X, Y = np.meshgrid(xs, ys)
    fig = _fig(plot().contour(Z, x=X + 0.1 * Y, y=Y))      # curvilinear grid
    plt.close(fig)


def test_contour_from_function_frames_the_domain():
    p = plot().contour(lambda x, y: x * y, ((-1, 2), (0, 3)), res=50)
    (L,) = p.spec.layers
    assert isinstance(L, Contour) and L.values.shape == (50, 50)
    fig = _fig(p)
    assert fig.axes[0].get_xlim() == (-1.0, 2.0)
    assert fig.axes[0].get_ylim() == (0.0, 3.0)
    plt.close(fig)


def test_contour_point_form_matches_two_argument_form():
    a = plot().contour(lambda v: v @ Q @ v, D, res=40).spec.layers[0]
    b = plot().contour(lambda x, y: 2 * x**2 + x * y + y**2, D, res=40).spec.layers[0]
    np.testing.assert_allclose(a.values, b.values, rtol=1e-5)    # jax.vmap path: float32


def test_contour_jax_function():
    L = plot().contour(lambda v: jnp.sum(v**2), D, res=30).spec.layers[0]
    X, Y = np.meshgrid(L.x, L.y)
    np.testing.assert_allclose(L.values, X**2 + Y**2, rtol=1e-6)
    plt.close(_fig(plot().contour(lambda x, y: jnp.sin(x) * jnp.cos(y), D)))


def test_fn_kind_contour_routes_to_contour():
    p = plot().fn(lambda x, y: x - y, D, kind="contour", levels=[0.0])
    (L,) = p.spec.layers
    assert isinstance(L, Contour)
    fig = _fig(p)
    (cs,) = _contours(fig.axes[0], filled=False)
    assert list(cs.levels) == [0.0]
    plt.close(fig)


# -- contour: options ----------------------------------------------------------

def test_contour_level_count():
    fig = _fig(plot().contour(DISK, D, levels=4))
    (cs,) = _contours(fig.axes[0], filled=False)
    assert 2 <= len(cs.levels) <= 8            # matplotlib picks round values near 4
    plt.close(fig)


def test_contour_filled_draws_bands_and_edges():
    fig = _fig(plot().contour(DISK, D, filled=True, levels=[0, 1, 2, 4, 8]))
    ax = fig.axes[0]
    (fill,) = _contours(ax, filled=True)
    (edges,) = _contours(ax, filled=False)
    assert list(fill.levels) == [0, 1, 2, 4, 8]
    assert list(edges.levels) == [0, 1, 2, 4, 8]
    plt.close(fig)


def test_contour_filled_without_lines():
    fig = _fig(plot().contour(DISK, D, filled=True, lines=False))
    assert len(_contours(fig.axes[0], filled=True)) == 1
    assert _contours(fig.axes[0], filled=False) == []
    plt.close(fig)


def test_contour_clabel_true_and_format_spec():
    fig = _fig(plot().contour(DISK, D, levels=[1.0, 2.5], clabel=".2f"))
    texts = {t.get_text() for t in fig.axes[0].texts}
    assert {"1.00", "2.50"} <= texts
    plt.close(fig)
    fig = _fig(plot().contour(DISK, D, levels=[1.0, 2.5], clabel=True))
    assert {"1", "2.5"} <= {t.get_text() for t in fig.axes[0].texts}
    plt.close(fig)


def test_contour_clabel_on_filled_labels_the_edges():
    fig = _fig(plot().contour(DISK, D, filled=True, levels=[0, 1, 2, 4], clabel=".0f"))
    assert {"1", "2"} <= {t.get_text() for t in fig.axes[0].texts}
    plt.close(fig)


def test_contour_colorbar_and_label():
    fig = _fig(plot().contour(DISK, D, filled=True, colorbar=True, cbar_label=r"$|v|^2$"))
    assert len(fig.axes) == 2
    assert fig.axes[1].get_ylabel() == r"$|v|^2$"
    plt.close(fig)


def test_contour_colors_replace_the_cmap():
    fig = _fig(plot().contour(DISK, D, levels=[1.0, 2.0], colors="k"))
    (cs,) = _contours(fig.axes[0], filled=False)
    np.testing.assert_allclose(cs.get_edgecolor()[:, :3], 0.0)
    plt.close(fig)


def test_contour_legend_entry_via_proxy():
    fig = _fig(plot().contour(DISK, D, label=r"$f$").line([0, 1], [0, 1], label="l").legend())
    assert _legend_texts(fig.axes[0]) == [r"$f$", "l"]
    plt.close(fig)


def test_contour_with_nan_regions_renders_quietly():
    fig = _fig(plot().contour(lambda x, y: np.log(x) + y, D, filled=True, clabel=True,
                              colorbar=True))
    plt.close(fig)


def test_contour_constant_field_and_levels_outside_the_data_render_quietly():
    plt.close(_fig(plot().contour(lambda x, y: 0 * x + 1.0, D)))
    plt.close(_fig(plot().contour(lambda x, y: 0 * x + 1.0, D, filled=True)))
    plt.close(_fig(plot().contour(DISK, D, levels=[100.0, 200.0], clabel=True)))


def test_contour_is_not_warped_by_transform():
    A = np.array([[2.0, 1.0], [0.0, 0.5]])
    a = plot().contour(DISK, D, res=20).spec.layers[-1]
    b = plot().transform(A).contour(DISK, D, res=20).spec.layers[-1]
    np.testing.assert_array_equal(a.x, b.x)
    np.testing.assert_array_equal(a.values, b.values)
    plt.close(_fig(plot().transform(A).contour(DISK, D)))


@pytest.mark.parametrize("levels, exc, msg", [
    (0, ValueError, "at least 1"),
    (-3, ValueError, "at least 1"),
    (True, TypeError, "count or a sequence"),
    ([2.0, 1.0], ValueError, "strictly increasing"),
    ([1.0, 1.0], ValueError, "strictly increasing"),
    ([0.0, np.nan], ValueError, "finite"),
    ([[1.0, 2.0]], ValueError, "1-D"),
    ([], ValueError, "1-D"),
    ("abc", TypeError, "count or a sequence"),
])
def test_contour_bad_levels(levels, exc, msg):
    with pytest.raises(exc, match=msg):
        plot().contour(DISK, D, levels=levels)


def test_contour_validation():
    with pytest.raises(ValueError, match="at least 2"):
        plot().contour(DISK, D, filled=True, levels=[1.0])
    with pytest.raises(ValueError, match="not a valid format spec"):
        plot().contour(DISK, D, clabel=".2q")
    with pytest.raises(TypeError, match="format spec"):
        plot().contour(DISK, D, clabel=3)
    with pytest.raises(ValueError, match="nothing to draw"):
        plot().contour(DISK, D, lines=False)
    with pytest.raises(ValueError, match="lines=False draws none"):
        plot().contour(DISK, D, filled=True, lines=False, clabel=True)
    with pytest.raises(ValueError, match="not both"):
        plot().contour(DISK, D, colors="k", cmap="magma")
    with pytest.raises(ValueError, match="unknown colormap"):
        plot().contour(DISK, D, cmap="nope")
    with pytest.raises(ValueError, match="not a matplotlib colour"):
        plot().contour(DISK, D, colors=["k", "notacolour"])
    with pytest.raises(ValueError, match="nan everywhere"):
        plot().contour(np.full((3, 3), np.nan))
    with pytest.raises(ValueError, match="not valid mathtext"):
        plot().contour(DISK, D, label=r"$\tfrac{1}{2}$")
    with pytest.raises(ValueError, match="not valid mathtext"):
        plot().contour(DISK, D, colorbar=True, cbar_label=r"$\tfrac{1}{2}$")


def test_contour_is_2d_and_identity_equal():
    a = plot().contour(DISK, D, res=10).spec.layers[0]
    b = plot().contour(DISK, D, res=10).spec.layers[0]
    assert a.projection() == "2d"
    assert a != b and len({a, b}) == 2


# -- constraint, 2-D -----------------------------------------------------------

def test_constraint_shades_the_infeasible_side_by_default():
    fig = _fig(plot().constraint(DISK, D, rhs=1.0))
    ax = fig.axes[0]
    assert _shaded(ax, (1.5, 1.5))           # x^2 + y^2 = 4.5 > 1: infeasible, shaded
    assert not _shaded(ax, (0.0, 0.0))       # feasible, clean
    (boundary,) = _contours(ax, filled=False)
    assert list(boundary.levels) == [0.0]
    r = np.hypot(*boundary.get_paths()[0].vertices.T)
    np.testing.assert_allclose(r, 1.0, atol=5e-3)    # the circle g = rhs
    plt.close(fig)


def _colors(p):
    """ Each layer's colour as it will be drawn """
    from fplot._colors import auto_colors
    return [getattr(L, "color", None) for L in auto_colors(p.spec.layers)]


def _contrast(c, cmap):
    from matplotlib.colors import to_rgb
    from fplot._colors import _lab
    back = _lab(matplotlib.colormaps[cmap](np.linspace(0, 1, 64)))
    return np.min(np.linalg.norm(back - _lab(to_rgb(c)), axis=1))


def test_stacked_constraints_get_different_colours():
    from fplot._colors import COLORS, FEASIBLE_COLOR
    p = plot()
    for k in range(len(COLORS) + 1):
        p = p.constraint(DISK, D, rhs=1.0 + k)
    got = _colors(p)
    assert got[:len(COLORS)] == list(COLORS)              # no colormap: the plain order
    assert got[-1] == COLORS[0]                           # wraps round
    assert FEASIBLE_COLOR not in COLORS                   # .feasible()'s green stays its own


def test_an_explicit_colour_is_kept_and_still_counts():
    from fplot._colors import COLORS, FEASIBLE_COLOR
    p = plot().constraint(DISK, D, color="k").constraint(DISK, D).feasible(DISK, D).constraint(DISK, D)
    assert _colors(p) == ["k", COLORS[1], FEASIBLE_COLOR, COLORS[2]]


def test_branches_colour_independently():
    base = plot().constraint(DISK, D)
    a, b = base.constraint(DISK, D), base.constraint(DISK, D)
    assert _colors(a) == _colors(b) and len(set(_colors(a))) == 2


@pytest.mark.parametrize("cmap", ["viridis", "magma", "coolwarm", "Blues", "Reds", "cividis"])
def test_constraints_stand_out_from_the_heatmap_underneath(cmap):
    from fplot._colors import MIN_CONTRAST
    p = plot().heatmap(lambda x, y: x * y, D, cmap=cmap)
    for k in range(3):
        p = p.constraint(DISK, D, rhs=0.5 + k)
    got = _colors(p)[1:]
    assert len(set(got)) == 3
    assert all(_contrast(c, cmap) >= MIN_CONTRAST for c in got), got


def test_blue_is_skipped_over_viridis_and_vermillion_over_reds():
    from fplot import palette as P
    viridis = plot().fn(lambda x, y: x * y, D).constraint(DISK, D).constraint(DISK, D)
    assert _colors(viridis)[1:] == [P["vermillion"], P["orange"]]   # blue sinks into viridis
    reds = plot().heatmap(lambda x, y: x * y, D, cmap="Reds").constraint(DISK, D)
    assert _colors(reds)[1] != P["vermillion"]


def test_over_a_rainbow_the_best_colours_come_first():
    # turbo spans every hue, so few colours clear MIN_CONTRAST; the rest follow best-first.
    p = plot().heatmap(lambda x, y: x * y, D, cmap="turbo")
    for k in range(4):
        p = p.constraint(DISK, D, rhs=0.5 + k)
    scores = [_contrast(c, "turbo") for c in _colors(p)[1:]]
    assert scores[0] >= 30 and scores == sorted(scores, reverse=True)


def test_layer_order_does_not_matter():
    a = plot().heatmap(lambda x, y: x * y, D, cmap="Reds").constraint(DISK, D)
    b = plot().constraint(DISK, D).heatmap(lambda x, y: x * y, D, cmap="Reds")
    assert _colors(a)[1] == _colors(b)[0]


def test_contour_colormap_and_colours_count_as_backdrop():
    from fplot import palette as P
    p = plot().contour(lambda x, y: x * y, D, cmap="Blues").constraint(DISK, D).constraint(DISK, D)
    assert P["blue"] not in _colors(p)
    p = plot().contour(lambda x, y: x * y, D, colors=P["vermillion"]).constraint(DISK, D)
    assert _colors(p)[1] != P["vermillion"]


def test_feasible_leaves_green_when_it_blends_in():
    from fplot import palette as P
    assert _colors(plot().feasible(DISK, D)) == [P["green"]]
    got = _colors(plot().fn(lambda x, y: x * y, D).feasible(DISK, D))[1]
    assert got != P["green"] and _contrast(got, "viridis") >= 30


def test_the_drawn_boundary_uses_the_chosen_colour():
    from matplotlib.colors import to_rgba
    fig = _fig(plot().fn(lambda x, y: x * y, D).constraint(DISK, D, rhs=1.0)
               .constraint(DISK, D, rhs=2.0))
    lines = _contours(fig.axes[0], filled=False)
    got = [tuple(np.round(c.get_edgecolor()[0], 3)) for c in lines]
    from fplot import palette as P
    assert got == [tuple(np.round(to_rgba(P[c]), 3)) for c in ("vermillion", "orange")]
    plt.close(fig)


def test_constraint_ge_shades_the_other_side():
    fig = _fig(plot().constraint(DISK, D, op=">=", rhs=1.0))
    assert _shaded(fig.axes[0], (0.0, 0.0))
    assert not _shaded(fig.axes[0], (1.5, 1.5))
    plt.close(fig)


def test_constraint_shade_feasible_and_none():
    fig = _fig(plot().constraint(DISK, D, rhs=1.0, shade="feasible"))
    assert _shaded(fig.axes[0], (0.0, 0.0))
    assert not _shaded(fig.axes[0], (1.5, 1.5))
    plt.close(fig)
    fig = _fig(plot().constraint(DISK, D, rhs=1.0, shade=None))
    assert _contours(fig.axes[0], filled=True) == []
    assert len(_contours(fig.axes[0], filled=False)) == 1
    plt.close(fig)


def test_constraint_rhs_and_point_form():
    fig = _fig(plot().constraint(lambda v: v[0] + v[1], D, rhs=1.0))
    assert _shaded(fig.axes[0], (1.0, 1.0))
    assert not _shaded(fig.axes[0], (0.0, 0.0))
    plt.close(fig)


def test_constraint_jax_function():
    fig = _fig(plot().constraint(lambda v: jnp.dot(v, v), D, rhs=1.0))
    assert _shaded(fig.axes[0], (1.5, 1.5)) and not _shaded(fig.axes[0], (0.0, 0.0))
    plt.close(fig)


def test_strict_constraint_boundary_is_dashed():
    def dashes(op):
        fig = _fig(plot().constraint(DISK, D, op=op, rhs=1.0))
        (b,) = _contours(fig.axes[0], filled=False)
        out = b.get_linestyle()[0][1]
        plt.close(fig)
        return out
    assert dashes("<=") is None and dashes(">=") is None
    assert dashes("<") is not None and dashes(">") is not None


def test_equality_constraint_draws_only_the_curve():
    fig = _fig(plot().constraint(DISK, D, op="==", rhs=1.0, label="eq").legend())
    ax = fig.axes[0]
    assert _contours(ax, filled=True) == []
    (curve,) = _contours(ax, filled=False)
    np.testing.assert_allclose(np.hypot(*curve.get_paths()[0].vertices.T), 1.0, atol=5e-3)
    assert isinstance(_proxy(ax, "eq"), Line2D)
    plt.close(fig)


def test_constraint_legend_proxy_matches_the_fill():
    p = plot().constraint(DISK, D, rhs=1.0, color="C0", hatch="//", label=r"$g \leq 1$")
    fig = _fig(p.legend())
    ax = fig.axes[0]
    h = _proxy(ax, r"$g \leq 1$")
    assert h.get_hatch() == "//"
    assert h.get_facecolor()[3] == pytest.approx(0.25)
    (cs,) = _contours(ax, filled=True)
    assert list(cs.hatches) == ["//"]
    plt.close(fig)


def test_proxies_do_not_move_the_frame():
    fig = _fig(plot().constraint(DISK, ((1, 2), (3, 4)), rhs=10.0, label="g").legend())
    assert fig.axes[0].get_xlim() == (1.0, 2.0) and fig.axes[0].get_ylim() == (3.0, 4.0)
    plt.close(fig)


def test_constraint_satisfied_everywhere_shades_nothing_but_frames_the_domain():
    fig = _fig(plot().constraint(DISK, D, rhs=100.0, label="always").legend())
    ax = fig.axes[0]
    assert _contours(ax, filled=True) == [] and _contours(ax, filled=False) == []
    assert ax.get_xlim() == (-2.0, 2.0) and ax.get_ylim() == (-2.0, 2.0)
    assert _legend_texts(ax) == ["always"]
    plt.close(fig)


def test_constraint_satisfied_nowhere_shades_everything():
    fig = _fig(plot().constraint(DISK, D, rhs=-1.0))
    ax = fig.axes[0]
    for pt in [(0.0, 0.0), (1.9, -1.9), (-1.0, 1.5)]:
        assert _shaded(ax, pt)
    assert _contours(ax, filled=False) == []
    assert ax.get_xlim() == (-2.0, 2.0)
    plt.close(fig)


def test_constraint_nan_is_left_unshaded():
    # sqrt(x) is nan for x < 0: the constraint can't be judged there either way.
    fig = _fig(plot().constraint(lambda x, y: np.sqrt(x) + y, D, rhs=1.0))
    ax = fig.axes[0]
    assert _shaded(ax, (1.5, 1.5))
    assert not _shaded(ax, (-1.0, 1.5))
    plt.close(fig)


def test_constraint_res_and_default_res():
    assert plot().constraint(DISK, D, res=(50, 40)).spec.layers[0].v.shape == (40, 50)
    assert plot().constraint(DISK, D).spec.layers[0].v.shape == (300, 300)


def test_constraint_is_not_warped_by_transform():
    A = np.array([[2.0, 1.0], [0.0, 0.5]])
    fig = _fig(plot().transform(A).constraint(DISK, D, rhs=1.0))
    ax = fig.axes[0]
    assert _shaded(ax, (1.5, 1.5)) and not _shaded(ax, (0.9, 0.0))
    plt.close(fig)


@pytest.mark.parametrize("kw, exc, msg", [
    (dict(op="=<"), ValueError, "op must be one of"),
    (dict(op="="), ValueError, "op must be one of"),
    (dict(shade="outside"), ValueError, "shade must be"),
    (dict(op="==", shade="feasible"), ValueError, "no side"),
    (dict(op="==", shade="infeasible"), ValueError, "no side"),
    (dict(rhs=np.nan), ValueError, "rhs must be finite"),
    (dict(rhs="a"), TypeError, "rhs must be a real number"),
    (dict(alpha=1.5), ValueError, "alpha must be in"),
    (dict(hatch="q"), ValueError, "hatch"),
    (dict(color="notacolour"), ValueError, "not a matplotlib colour"),
    (dict(lw=-1), ValueError, "lw must be"),
    (dict(label=r"$\tfrac{1}{2}$"), ValueError, "not valid mathtext"),
    (dict(shade=None, boundary=False), ValueError, "nothing to draw"),
])
def test_constraint_validation(kw, exc, msg):
    with pytest.raises(exc, match=msg):
        plot().constraint(DISK, D, **kw)


def test_constraint_domain_and_callable_validation():
    with pytest.raises(ValueError, match="1-D"):
        plot().constraint(lambda x, y: x + y, (-1, 1))        # f(x, y) on an interval
    with pytest.raises(ValueError, match="takes 3 arguments"):
        plot().constraint(lambda x, y, z: x, D)
    with pytest.raises(TypeError, match="callable"):
        plot().constraint(3.0, D)
    with pytest.raises(TypeError, match="needs a domain"):
        plot().constraint(DISK, None)
    with pytest.raises(ValueError, match="nan everywhere"):
        plot().constraint(lambda x, y: np.sqrt(-1.0 - x**2) + y, D)
    with pytest.raises(ValueError, match="one res"):
        plot().constraint(lambda x: x, (-1, 1), res=(10, 10))


# -- constraint, 1-D -----------------------------------------------------------

def test_constraint_1d_bands_and_boundaries():
    fig = _fig(plot().constraint(lambda x: x**2, (-2, 2), rhs=1.0))
    ax = fig.axes[0]
    (a, b), (c, d) = _bands(ax)
    assert (a, d) == (-2.0, 2.0)
    assert b == pytest.approx(-1.0, abs=1e-4) and c == pytest.approx(1.0, abs=1e-4)
    xs = sorted(l.get_xdata()[0] for l in _vlines(ax))
    assert xs == pytest.approx([-1.0, 1.0], abs=1e-4)
    assert ax.get_xlim()[0] <= -2.0 and ax.get_xlim()[1] >= 2.0
    plt.close(fig)


def test_constraint_1d_ge_and_feasible_shading():
    for kw in (dict(op=">="), dict(shade="feasible")):
        fig = _fig(plot().constraint(lambda x: x**2, (-2, 2), rhs=1.0, **kw))
        ((lo, hi),) = _bands(fig.axes[0])
        assert (lo, hi) == pytest.approx((-1.0, 1.0), abs=1e-4)
        plt.close(fig)


def test_constraint_1d_strict_is_dashed_and_equality_has_no_bands():
    fig = _fig(plot().constraint(lambda x: x, (-1, 1), op="<", rhs=0.25))
    (v,) = _vlines(fig.axes[0])
    assert v.get_linestyle() == "--" and v.get_xdata()[0] == pytest.approx(0.25)
    plt.close(fig)
    fig = _fig(plot().constraint(lambda x: x**2, (-2, 2), op="==", rhs=1.0, label="eq").legend())
    ax = fig.axes[0]
    assert _bands(ax) == []
    assert sorted(l.get_xdata()[0] for l in _vlines(ax)) == pytest.approx([-1.0, 1.0], abs=1e-4)
    assert isinstance(_proxy(ax, "eq"), Line2D)
    plt.close(fig)


def test_constraint_1d_always_never_and_legend():
    fig = _fig(plot().constraint(lambda x: x**2, (-2, 2), rhs=10.0, label="always").legend())
    ax = fig.axes[0]
    assert _bands(ax) == [] and _vlines(ax) == []
    assert ax.get_xlim()[0] <= -2.0 and ax.get_xlim()[1] >= 2.0
    assert _legend_texts(ax) == ["always"]
    assert isinstance(_proxy(ax, "always"), Rectangle)
    plt.close(fig)
    fig = _fig(plot().constraint(lambda x: x**2, (-2, 2), rhs=-1.0))
    assert _bands(fig.axes[0]) == [(-2.0, 2.0)] and _vlines(fig.axes[0]) == []
    plt.close(fig)


def test_constraint_1d_nan_is_left_unshaded():
    fig = _fig(plot().constraint(lambda x: np.sqrt(x), (-1, 4), rhs=1.0))
    ((lo, hi),) = _bands(fig.axes[0])
    assert (lo, hi) == pytest.approx((1.0, 4.0), abs=1e-3)
    plt.close(fig)


def test_constraint_1d_hatch_is_drawn_in_the_constraint_colour():
    fig = _fig(plot().constraint(lambda x: x, (-1, 1), color="C1", hatch="xx"))
    (band,) = [p for p in fig.axes[0].patches if isinstance(p, Rectangle)]
    assert band.get_hatch() == "xx"
    plt.close(fig)


def test_constraint_1d_over_a_jax_line():
    x = jnp.linspace(-3.0, 3.0, 200)
    plt.close(_fig(plot(x, x**3 - 3 * x).constraint(lambda x: jnp.abs(x), (-3, 3), rhs=1.5)))


# -- feasible -----------------------------------------------------------------

def test_feasible_several_constraints_2d():
    gs = [lambda x, y: x**2 + y**2 - 4,           # inside the radius-2 disk
          (lambda x, y: y - x**2, ">="),          # above the parabola
          (lambda x, y: x, "<=", 1.0)]            # left of x = 1
    fig = _fig(plot().feasible(gs, ((-3, 3), (-3, 3)), label="F").legend())
    ax = fig.axes[0]
    assert _shaded(ax, (0.0, 1.0))
    assert not _shaded(ax, (0.0, 2.5))            # outside the disk
    assert not _shaded(ax, (1.0, 0.2))            # below the parabola
    assert not _shaded(ax, (1.2, 1.6))            # right of x = 1
    assert len(_contours(ax, filled=False)) == 1  # one outline, corners and all
    assert isinstance(_proxy(ax, "F"), PathPatch) or _legend_texts(ax) == ["F"]
    plt.close(fig)


def test_feasible_single_callable_and_single_tuple():
    fig = _fig(plot().feasible(lambda v: v @ v - 1.0, D))
    assert _shaded(fig.axes[0], (0.0, 0.0)) and not _shaded(fig.axes[0], (1.5, 1.5))
    plt.close(fig)
    fig = _fig(plot().feasible((DISK, ">=", 1.0), D))
    assert not _shaded(fig.axes[0], (0.0, 0.0)) and _shaded(fig.axes[0], (1.5, 1.5))
    plt.close(fig)


def test_feasible_empty_set_renders_quietly():
    fig = _fig(plot().feasible([lambda x, y: x - 1, lambda x, y: 1.5 - x], D, label="none").legend())
    ax = fig.axes[0]
    assert _contours(ax, filled=True) == []
    assert ax.get_xlim() == (-2.0, 2.0)
    assert _legend_texts(ax) == ["none"]
    plt.close(fig)


def test_feasible_with_an_equality_is_the_arc():
    gs = [(DISK, "==", 1.0), (lambda x, y: -y, "<=")]   # upper half of the unit circle
    fig = _fig(plot().feasible(gs, D, label="arc").legend())
    ax = fig.axes[0]
    assert _contours(ax, filled=True) == []
    (arc,) = _contours(ax, filled=False)
    v = np.concatenate([p.vertices for p in arc.get_paths()])
    np.testing.assert_allclose(np.hypot(*v.T), 1.0, atol=5e-3)
    assert v[:, 1].min() > -0.05 and v[:, 1].max() > 0.99
    assert isinstance(_proxy(ax, "arc"), Line2D)
    plt.close(fig)


def test_feasible_with_disjoint_domains_of_definition_renders_quietly():
    # sqrt(x) needs x >= 0 and sqrt(-x) needs x <= 0: nowhere can both be judged.
    gs = [lambda x, y: np.sqrt(x - 0.1) + y, lambda x, y: np.sqrt(-x - 0.1) + y]
    fig = _fig(plot().feasible(gs, D))
    assert _contours(fig.axes[0], filled=True) == []
    plt.close(fig)
    plt.close(_fig(plot().feasible([lambda x: np.sqrt(x - 0.1), lambda x: np.sqrt(-x - 0.1)], (-1, 1))))


def test_feasible_1d():
    gs = [lambda x: x**2 - 1, (lambda x: x, ">=", -0.5)]
    fig = _fig(plot().feasible(gs, (-2, 2)))
    ((lo, hi),) = _bands(fig.axes[0])
    assert (lo, hi) == pytest.approx((-0.5, 1.0), abs=1e-4)
    assert sorted(l.get_xdata()[0] for l in _vlines(fig.axes[0])) == pytest.approx([-0.5, 1.0], abs=1e-4)
    plt.close(fig)


def test_feasible_1d_equality_keeps_only_feasible_roots():
    gs = [(lambda x: x**2, "==", 1.0), (lambda x: x, ">=", 0.0)]
    fig = _fig(plot().feasible(gs, (-2, 2)))
    assert _bands(fig.axes[0]) == []
    assert [l.get_xdata()[0] for l in _vlines(fig.axes[0])] == pytest.approx([1.0], abs=1e-4)
    plt.close(fig)


def test_feasible_validation():
    with pytest.raises(ValueError, match="at most one equality"):
        plot().feasible([(DISK, "==", 1.0), (lambda x, y: x, "==")], D)
    with pytest.raises(ValueError, match="at least one"):
        plot().feasible([], D)
    with pytest.raises(ValueError, match="op must be one of"):
        plot().feasible([(DISK, "=>")], D)
    with pytest.raises(TypeError, match="expected a callable"):
        plot().feasible([DISK, 3.0], D)
    with pytest.raises(TypeError, match="constraint or a sequence"):
        plot().feasible(3.0, D)
    with pytest.raises(ValueError, match="constraint 1.*1-D"):
        plot().feasible([lambda x: x, lambda x, y: x], (-1, 1))
    with pytest.raises(ValueError, match="not valid mathtext"):
        plot().feasible(DISK, D, label=r"$\tfrac{1}{2}$")


# -- composition ---------------------------------------------------------------

def test_contour_constraint_scatter_chain():
    f = lambda x, y: (x - 2) ** 2 + (y - 1) ** 2               # noqa: E731
    p = (plot()
         .contour(f, D, levels=8, clabel=".1f")
         .constraint(DISK, D, rhs=2.0, label=r"$x^2 + y^2 \leq 2$")
         .feasible(DISK, D)
         .scatter([1.0], [1.0], color="k", label=r"$x^*$")
         .legend())
    assert repr(p) == "<fplot.Plot [Contour, Constraint, Feasible, Scatter]>"
    fig = _fig(p)
    assert _legend_texts(fig.axes[0]) == [r"$x^2 + y^2 \leq 2$", r"$x^*$"]
    plt.close(fig)


def test_in_a_figure_subplot():
    left = plot().contour(DISK, D, filled=True, colorbar=True).constraint(DISK, D, rhs=1.0)
    right = plot().constraint(lambda x: x, (-1, 1), rhs=0.0, label="g").legend()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, _ = figure(left, right).figure()
        fig.canvas.draw()
    assert len(fig.axes) == 3                         # two subplots and one colorbar
    assert _shaded(fig.axes[0], (1.5, 1.5))
    plt.close(fig)


def test_layers_are_frozen():
    L = plot().constraint(DISK, D, res=10).spec.layers[0]
    assert isinstance(L, Constraint)
    with pytest.raises(Exception):
        L.op = ">="
    F = plot().feasible(DISK, D, res=10).spec.layers[0]
    assert isinstance(F, Feasible) and F.count == 1


def test_save_png(tmp_path):
    out = tmp_path / "c.png"
    plot().contour(DISK, D).constraint(DISK, D, rhs=1.0).save(str(out))
    assert out.stat().st_size > 0


# -- README examples -------------------------------------------------------------

F = lambda x, y: (x - 2) ** 2 + (y - 1) ** 2      # noqa: E731
RD = ((-2, 3), (-2, 3))


def _readme(p):
    plt.close(_fig(p))


def test_readme_textbook_picture():
    xs = np.sqrt(2 / 5) * np.array([2.0, 1.0])
    _readme(plot()
            .contour(F, RD, levels=12, clabel=".1f")
            .constraint(lambda x, y: x**2 + y**2, RD, rhs=2.0, label=r"$x^2 + y^2 \leq 2$")
            .constraint(lambda x, y: x + y, RD, op=">=", rhs=0.5, color="C0", hatch="//",
                        label=r"$x + y \geq \frac{1}{2}$")
            .scatter([xs[0]], [xs[1]], color="k", zorder=3, label=r"$x^*$")
            .equal().legend())


def test_readme_contour_forms():
    Z = np.random.default_rng(0).random((5, 7))
    xs, ys = np.linspace(0, 1, 7), np.linspace(0, 2, 5)
    _readme(plot().contour(F, RD))
    _readme(plot().contour(Z))
    _readme(plot().contour(Z, x=xs, y=ys))
    _readme(plot().fn(F, RD, kind="contour"))


def test_readme_filled_quadratic_form():
    Q2 = np.array([[2.0, 0.5], [0.5, 1.0]])
    _readme(plot()
            .contour(lambda v: v @ Q2 @ v, RD, filled=True, levels=15, colorbar=True,
                     cbar_label=r"$v^\top Q v$")
            .equal())


def test_readme_equality_constraint():
    _readme(plot()
            .contour(lambda x, y: x + y, RD, levels=[-3, -2, -1, 0, 1, 2, 3], colors="0.6",
                     negative_linestyles="solid", clabel=".0f")
            .constraint(lambda x, y: x**2 + y**2, RD, op="==", rhs=2.0, label=r"$x^2 + y^2 = 2$")
            .scatter([-1.0], [-1.0], color="k", zorder=3, label=r"$x^*$")
            .equal().legend())


def test_readme_1d_constraint():
    x = np.linspace(-3, 3, 400)
    _readme(plot(x, x**3 - 3 * x, label=r"$f$")
            .constraint(lambda x: x**2, (-3, 3), rhs=2.0, label=r"$x^2 \leq 2$")
            .grid().legend())


def test_readme_feasible_region():
    _readme(plot()
            .contour(F, RD, levels=12, colors="0.7")
            .feasible([lambda x, y: x**2 + y**2 - 4,
                       (lambda x, y: y - x**2, ">="),
                       (lambda x, y: x, "<=", 1.0)],
                      RD, label="feasible")
            .equal().legend())
