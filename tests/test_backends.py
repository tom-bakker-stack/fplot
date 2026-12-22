""" numpy, jax, mlx and plain iterables plot alike, as data and inside functions """
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import plot
from fplot import _sample
from fplot._spec import arr

jnp = pytest.importorskip("jax.numpy")
mx = pytest.importorskip("mlx.core")

LIBS = {"numpy": np, "jax": jnp, "mlx": mx}
D2 = ((-1.0, 1.0), (-1.0, 1.0))


def _draw(p):
    plt.close(p.figure()[0])


@pytest.mark.parametrize("lib", LIBS)
def test_data_layers_take_every_array_type(lib):
    L = LIBS[lib]
    x = L.linspace(-1, 1, 20)
    _draw(plot(x, L.sin(x)).scatter(x, L.cos(x)))
    _draw(plot().hist(L.sin(x)))
    _draw(plot().heatmap(L.ones((4, 5))))


@pytest.mark.parametrize("lib", LIBS)
def test_functions_written_in_each_library(lib):
    L = LIBS[lib]
    x, y = _sample.sample1(lambda u: L.sin(u), (-1, 1), 50, where="t")
    assert np.allclose(y, np.sin(x), atol=1e-6)
    xs, ys, Z = _sample.sample2(lambda a, b: L.exp(a) * b, D2, 20, where="t")
    assert np.allclose(Z, np.exp(xs)[None, :] * ys[:, None], atol=1e-5)


@pytest.mark.parametrize("lib", LIBS)
def test_point_objective_in_each_library_stays_vectorised(lib):
    # mx.sum rejects numpy input; the old code fell back to one call per point and failed.
    L, calls = LIBS[lib], [0]
    def f(v):
        calls[0] += 1
        return L.sum(v * v)
    xs, ys, Z = _sample.sample2(f, D2, 30, where="t")
    assert np.allclose(Z, xs[None, :] ** 2 + ys[:, None] ** 2, atol=1e-5)
    assert calls[0] < 10


@pytest.mark.parametrize("lib", LIBS)
def test_domain_array_type_is_what_f_sees(lib):
    seen = []
    x = LIBS[lib].linspace(-1, 1, 10)
    _sample.sample1(lambda u: seen.append(type(u)) or u, x, where="t")
    assert seen[0].__module__.split(".")[0] == type(x).__module__.split(".")[0]


def test_mlx_complex_function_domain_color():
    _draw(plot().domain_color(lambda z: mx.exp(z) / (z * z + 1), res=40))


@pytest.mark.parametrize("make", [
    lambda: (i * i for i in range(10)),
    lambda: map(float, range(10)),
    lambda: range(10),
    lambda: {k: float(k) for k in range(10)}.values(),
], ids=["generator", "map", "range", "dict_values"])
def test_any_iterable_is_data(make):
    _draw(plot(make()))
    _draw(plot(make(), make()).scatter(make(), make()))
    _draw(plot().hist(make()))


def test_generator_domains():
    x, y = _sample.sample1(lambda u: u, (i / 10 for i in range(10)), where="t")
    assert np.allclose(x, y) and x.size == 10
    _draw(plot(lambda u: u * u, (i / 10 for i in range(10))))
    _draw(plot().contour(lambda a, b: a + b, ((i / 9 for i in range(10)), (-1, 1))))


def test_arr_reads_mlx_bfloat16():
    assert np.allclose(arr(mx.ones(3, dtype=mx.bfloat16)), 1.0)
