""" Plotting functions over a domain: plot(f, D), .fn(), and (f, domain) on .line()/.heatmap() """
from __future__ import annotations

import math
import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import Heatmap, Line, plot
from fplot import _sample

jnp = pytest.importorskip("jax.numpy")

D2 = ((-2.0, 2.0), (-1.0, 1.0))


# -- domains -----------------------------------------------------------------

@pytest.mark.parametrize("domain, n", [
    ((0, 1), 1),
    ([0.0, 1.0], 1),
    (np.array([0.0, 1.0]), 1),                    # a 2-vector of numbers is an interval
    (np.linspace(0, 1, 7), 1),                    # more than two points: sample points
    (((0, 1), (0, 2)), 2),
    ((np.linspace(0, 1, 3), np.linspace(0, 2, 4)), 2),
    ([(0, 1), (0, 2)], 2),
])
def test_domain_dimension(domain, n):
    assert _sample.dims(domain, where="t") == n


@pytest.mark.parametrize("bad", [None, "abc", np.zeros((2, 2, 2))])
def test_domain_rejects_nonsense(bad):
    with pytest.raises((TypeError, ValueError)):
        _sample.dims(bad, where="t")


@pytest.mark.parametrize("bad", [(1, 1), (2, 1), (0, np.inf), (np.nan, 1)])
def test_interval_must_be_finite_and_increasing(bad):
    with pytest.raises(ValueError):
        _sample.sample1(np.sin, bad, where="t")


def test_explicit_points_must_increase():
    with pytest.raises(ValueError, match="strictly increasing"):
        _sample.sample1(np.sin, np.array([0.0, 2.0, 1.0]), where="t")


def test_explicit_points_are_used_as_given():
    xs = np.array([0.0, 0.1, 5.0])
    x, y = _sample.sample1(np.square, xs, where="t")
    assert np.array_equal(x, xs) and np.array_equal(y, xs ** 2)


# -- how f is called ---------------------------------------------------------

def test_arity():
    assert _sample.arity(lambda x: x) == 1
    assert _sample.arity(lambda x, y: x) == 2
    assert _sample.arity(lambda x, y=1: x) == 1          # defaults don't count
    assert _sample.arity(lambda *a: 0) is None           # can't tell
    assert _sample.arity(np.sin) == 1 or _sample.arity(np.sin) is None


def test_vectorised_numpy_is_called_once():
    calls = []

    def f(x):
        calls.append(np.shape(x))
        return np.sin(x)

    _sample.sample1(f, (0, 1), res=50, where="t")
    assert calls == [(50,)]


def test_scalar_only_function_falls_back_to_pointwise():
    x, y = _sample.sample1(math.sin, (0, 1), res=9, where="t")
    assert np.allclose(y, np.sin(x))


def test_branching_function_falls_back_to_pointwise():
    f = lambda x: x if x > 0 else -x                     # ambiguous truth value on arrays
    x, y = _sample.sample1(f, (-1, 1), res=11, where="t")
    assert np.allclose(y, np.abs(x))


def test_constant_function_broadcasts():
    x, y = _sample.sample1(lambda x: 3.0, (0, 1), res=5, where="t")
    assert np.array_equal(y, np.full(5, 3.0))
    _, _, Z = _sample.sample2(lambda x, y: 2, D2, res=4, where="t")
    assert np.array_equal(Z, np.full((4, 4), 2.0))


def test_whole_grid_reduction_is_not_mistaken_for_a_constant():
    # np.sum over a stacked grid returns ONE number; it must not be broadcast as if f
    # were constant -- the per-point answer differs from point to point.
    _, _, Z = _sample.sample2(lambda v: np.sum(v ** 2), ((0, 1), (0, 2)), res=3, where="t")
    xs, ys = np.meshgrid([0, 0.5, 1], [0, 1, 2])
    assert np.allclose(Z, xs ** 2 + ys ** 2)


def test_grid_rows_run_along_y():
    xs, ys, Z = _sample.sample2(lambda x, y: 10 * x + y, ((0, 2), (0, 1)), res=(3, 2), where="t")
    assert Z.shape == (2, 3)
    assert np.allclose(Z, 10 * xs[None, :] + ys[:, None])


def test_point_form_objective_on_a_2d_domain():
    Q = np.array([[2.0, 0.0], [0.0, 1.0]])
    _, _, Z1 = _sample.sample2(lambda v: v @ Q @ v, ((0, 1), (0, 2)), res=3, where="t")
    _, _, Z2 = _sample.sample2(lambda v: v[0] ** 2 * 2 + v[1] ** 2, ((0, 1), (0, 2)), res=3, where="t")
    _, _, Z3 = _sample.sample2(lambda x, y: 2 * x ** 2 + y ** 2, ((0, 1), (0, 2)), res=3, where="t")
    assert np.allclose(Z1, Z3) and np.allclose(Z2, Z3)


def test_jax_point_form_is_vmapped_not_looped():
    Q = jnp.array([[2.0, 0.0], [0.0, 1.0]])
    _, _, Z = _sample.sample2(lambda v: v @ Q @ v, ((0, 1), (0, 2)), res=200, where="t")
    xs, ys = np.meshgrid(np.linspace(0, 1, 200), np.linspace(0, 2, 200))
    assert np.allclose(Z, 2 * xs ** 2 + ys ** 2, atol=1e-5)


def test_jax_two_argument_function():
    _, _, Z = _sample.sample2(lambda x, y: jnp.sin(x) * jnp.cos(y), D2, res=20, where="t")
    xs, ys = np.linspace(-2, 2, 20), np.linspace(-1, 1, 20)
    assert np.allclose(Z, np.sin(xs)[None, :] * np.cos(ys)[:, None], atol=1e-6)


def test_poles_become_nan_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, y = _sample.sample1(lambda x: 1 / x, (-1, 1), res=5, where="t")
    assert np.isnan(y[2]) and np.isfinite(y[[0, 1, 3, 4]]).all()


def test_complex_output_is_rejected():
    with pytest.raises(ValueError, match="complex"):
        _sample.sample1(lambda x: x * 1j, (0, 1), where="t")
    with pytest.raises(ValueError, match="complex"):
        _sample.sample1(lambda x: complex(x, 1), (0, 1), res=3, where="t")


def test_function_that_raises_names_the_point():
    def f(x):
        if x > 0.5:
            raise ZeroDivisionError("boom")
        return x
    with pytest.raises(ValueError, match="raised at"):
        _sample.sample1(f, (0, 1), res=5, where="t")


def test_vector_valued_function_is_rejected():
    with pytest.raises(ValueError, match="one number per point"):
        _sample.sample1(lambda x: [x, x], (0, 1), res=3, where="t")


def test_arity_must_match_the_domain():
    with pytest.raises(ValueError, match="1-D"):
        _sample.sample1(lambda x, y: x, (0, 1), where="t")
    with pytest.raises(ValueError, match="2-D domain"):
        _sample.sample2(lambda x: x, (0, 1), where="t")
    with pytest.raises(ValueError, match="3 arguments"):
        _sample.sample2(lambda x, y, z: x, D2, where="t")


# -- plot(f, domain) and .fn() -----------------------------------------------

def test_plot_of_a_one_variable_function_is_a_line():
    p = plot(np.sin, (0, np.pi))
    (L,) = p.spec.layers
    assert isinstance(L, Line) and L.x.size == _sample.RES_LINE
    assert L.x[0] == 0 and L.x[-1] == np.pi
    assert np.allclose(L.y, np.sin(L.x))


def test_plot_of_a_two_variable_function_is_a_heatmap():
    (L,) = plot(lambda x, y: x * y, D2).spec.layers
    assert isinstance(L, Heatmap)
    assert L.extent == (-2.0, 2.0, -1.0, 1.0)
    assert L.values.shape == (_sample.RES_GRID, _sample.RES_GRID)


def test_plot_passes_style_through():
    (L,) = plot(np.cos, (0, 1), color="C3", lw=2).spec.layers
    assert L.kw == {"color": "C3", "lw": 2}


def test_plot_data_paths_are_unchanged():
    assert repr(plot([1.0, 2.0, 3.0])) == "<fplot.Plot [Line]>"
    assert repr(plot()) == "<fplot.Plot [empty]>"


def test_fn_res_controls_sampling():
    (L,) = plot().fn(np.sin, (0, 1), res=17).spec.layers
    assert L.x.size == 17
    (H,) = plot().fn(lambda x, y: x, D2, res=(8, 5)).spec.layers
    assert H.values.shape == (5, 8)


def test_fn_kind_dispatch_and_errors():
    with pytest.raises(ValueError, match="1-D domain draws a curve"):
        plot().fn(np.sin, (0, 1), kind="heatmap")
    with pytest.raises(ValueError, match="kind must be one of"):
        plot().fn(lambda x, y: x, D2, kind="pie")
    with pytest.raises(TypeError, match="plots a function"):
        plot().fn([1, 2, 3], (0, 1))


def test_fn_needs_a_domain():
    with pytest.raises(TypeError, match="needs a domain"):
        plot(np.sin)


def test_fn_renders(tmp_path):
    plot(lambda x: np.sin(3 * x) / x, (-5, 5)).grid().save(str(tmp_path / "a.png"))
    plot(lambda v: v[0] ** 2 + 3 * v[1] ** 2, D2).save(str(tmp_path / "b.png"))


# -- .line(f, domain) --------------------------------------------------------

def test_line_takes_a_function():
    (L,) = plot().line(np.exp, (0, 1), res=11, label="$e^x$").spec.layers
    assert L.x.size == 11 and np.allclose(L.y, np.exp(L.x))
    assert L.kw == {"label": "$e^x$"}


def test_line_res_is_only_for_functions():
    with pytest.raises(ValueError, match="already sampled"):
        plot().line([0, 1], [0, 1], res=10)


def test_line_function_cannot_take_z():
    with pytest.raises(ValueError, match="3-D curve takes data"):
        plot().line(np.sin, (0, 1), [0, 1])


def test_line_function_is_pushed_through_an_active_transform():
    A = np.array([[2.0, 0.0], [0.0, 1.0]])
    (*_, L) = plot().transform(A).line(lambda x: x, (0, 1), res=3).spec.layers
    assert np.allclose(L.x, [0, 1, 2]) and np.allclose(L.y, [0, 0.5, 1])


def test_pole_breaks_the_line_instead_of_spiking(tmp_path):
    fig, _ = plot(lambda x: 1 / x, (-1, 1), res=101).figure()
    (ln,) = fig.axes[0].get_lines()
    assert np.isnan(ln.get_ydata()).sum() == 1
    plt.close(fig)


# -- .heatmap(f, domain) -----------------------------------------------------

def test_heatmap_of_a_function_tiles_the_rectangle_exactly():
    fig, _ = plot().heatmap(lambda x, y: x + y, D2, res=10, colorbar=False).figure()
    ax = fig.axes[0]
    assert ax.get_xlim() == (-2.0, 2.0) and ax.get_ylim() == (-1.0, 1.0)
    plt.close(fig)


def test_heatmap_of_a_function_samples_cell_centres():
    (L,) = plot().heatmap(lambda x, y: x, ((0, 1), (0, 1)), res=4).spec.layers
    assert np.allclose(L.values[0], [0.125, 0.375, 0.625, 0.875])


def test_heatmap_of_a_function_is_y_up():
    (L,) = plot().heatmap(lambda x, y: y, ((0, 1), (0, 1)), res=4).spec.layers
    assert L.origin == "lower"
    assert L.values[0, 0] < L.values[-1, 0]


def test_heatmap_of_a_function_on_explicit_coordinates():
    xs, ys = np.array([0.0, 1.0, 3.0]), np.array([0.0, 2.0, 2.5, 4.0])
    (L,) = plot().heatmap(lambda x, y: x * y, (xs, ys)).spec.layers
    assert np.array_equal(L.x, xs) and np.array_equal(L.y, ys)
    assert np.allclose(L.values, np.outer(ys, xs))


def test_a_two_element_axis_is_an_interval_not_two_points():
    (L,) = plot().heatmap(lambda x, y: x * y, (np.array([0.0, 1.0, 3.0]), np.array([0.0, 2.0])),
                          res=4).spec.layers
    assert np.allclose(L.y, [0.25, 0.75, 1.25, 1.75])     # (0, 2) sampled at 4 cell centres


def test_heatmap_function_keeps_its_other_options():
    (L,) = plot().heatmap(lambda x, y: x, D2, res=3, cmap="magma", vmin=-1, vmax=1,
                          cbar_label="$f$").spec.layers
    assert (L.cmap, L.vmin, L.vmax, L.cbar_label) == ("magma", -1, 1, "$f$")


@pytest.mark.parametrize("kw", [{"x": [0, 1]}, {"extent": (0, 1, 0, 1)}, {"origin": "upper"}])
def test_heatmap_function_rejects_array_placement(kw):
    with pytest.raises(ValueError, match="takes its grid from the domain"):
        plot().heatmap(lambda x, y: x, D2, **kw)


def test_heatmap_array_rejects_a_domain_and_res():
    with pytest.raises(ValueError, match="a domain is for a function"):
        plot().heatmap(np.zeros((2, 2)), D2)
    with pytest.raises(ValueError, match="already sampled"):
        plot().heatmap(np.zeros((2, 2)), res=10)


def test_heatmap_function_with_poles_renders_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, _ = plot().heatmap(lambda x, y: 1 / (x * y), ((-1, 1), (-1, 1)), res=21).figure()
    plt.close(fig)


# -- 3-D axis settings on a plot with nothing 3-D ----------------------------

@pytest.mark.parametrize("chain", [
    lambda p: p.zlabel("$z$"), lambda p: p.zlim(0, 1), lambda p: p.view(10, 20),
])
def test_3d_settings_on_a_2d_plot_raise(chain):
    with pytest.raises(ValueError, match="only applies to a 3-D plot"):
        chain(plot([0, 1], [0, 1])).figure()


def test_3d_settings_are_recorded():
    a = plot().zlabel("$z$").zlim(-1, 1).view(15, 45).labels(z="$w$").spec.axes
    assert (a.zlabel, a.zlim, a.view) == ("$w$", (-1.0, 1.0), (15.0, 45.0))


def test_view_rejects_non_finite_angles():
    with pytest.raises(ValueError, match="finite"):
        plot().view(np.nan, 0)


def test_zlabel_math_is_checked():
    with pytest.raises(ValueError):
        plot().zlabel(r"$\tfrac{1}{2}$")


def test_z_must_match_x():
    with pytest.raises(ValueError, match="z must match"):
        plot().line([0, 1], [0, 1], [0, 1, 2])
    with pytest.raises(ValueError, match="z must match"):
        plot().scatter([0, 1], [0, 1], [0])


def test_a_3d_layer_beside_a_2d_only_layer_raises():
    with pytest.raises(ValueError, match="only draw"):
        plot().line([0, 1], [0, 1], [0, 1]).vline(0.5).figure()


def test_math_axes_on_3d_raises():
    with pytest.raises(ValueError, match="math_axes"):
        plot().line([0, 1], [0, 1], [0, 1]).math_axes().figure()


# -- README examples ---------------------------------------------------------

def test_readme_functions(tmp_path):
    f = lambda x, y: x**2 - y**2
    Q = jnp.array([[3.0, 1.0], [1.0, 2.0]])
    chains = [
        plot(lambda x: np.sin(3 * x) / x, (-5, 5)).grid(),
        plot(lambda x, y: np.sin(x) * np.cos(y), ((-3, 3), (-2, 2))),
        plot().fn(f, ((-1, 1), (-1, 1)), kind="surface"),
        plot().fn(f, ((-1, 1), (-1, 1)), kind="contour"),
        plot().heatmap(f, ((-1, 1), (-1, 1)), cmap="magma"),
        plot().line(np.exp, (0, 1), label=r"$e^x$"),
        plot(math.sin, (0, 2 * math.pi)),
        plot(lambda x: x if x > 0 else 0.0, (-1, 1)),
        plot(lambda v: v @ Q @ v, ((-1, 1), (-1, 1))),
        plot(lambda v: v[0]**2 + 3 * v[1]**2, ((-1, 1), (-1, 1))),
    ]
    for i, p in enumerate(chains):
        p.save(str(tmp_path / f"fn{i}.png"))


def test_an_unknown_colormap_fails_at_the_call_with_a_suggestion():
    with pytest.raises(ValueError, match=r"unknown colormap 'virvidis'.*'viridis'"):
        plot(lambda x, y: x * y, ((-1, 1), (-1, 1)), cmap="virvidis")
    with pytest.raises(ValueError, match="unknown colormap"):
        plot().heatmap(np.eye(3), cmap="nope")
