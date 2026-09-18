""" Complex-plane tests: OKLAB conversion, roots of unity, singularities, phasor animation """
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot._registry import draw_fn
from fplot.complexplane import (
    abs_scale, argand, complex_srgb, domain_color, domain_rgb, oklab_to_srgb,
    phasor, roots_of_unity, unit_circle,
)

jnp = pytest.importorskip("jax.numpy")


@pytest.fixture
def ax():
    fig, a = plt.subplots()
    yield a
    plt.close(fig)


def tip(arrow) -> np.ndarray:
    """ Arrow endpoint in data coords; FancyArrowPatch has set_positions but no getter """
    return np.asarray(arrow._posA_posB[1], dtype=float)


# ---------------------------------------------------------------- OKLAB ----

def test_oklab_anchor_colours():
    assert np.allclose(oklab_to_srgb(1.0, 0.0, 0.0), 1.0, atol=1e-6)   # L=1 achromatic -> white
    assert np.allclose(oklab_to_srgb(0.0, 0.0, 0.0), 0.0, atol=1e-12)  # L=0 achromatic -> black


def test_oklab_midgrey_is_achromatic_and_ordered():
    g = oklab_to_srgb(0.5, 0.0, 0.0)
    assert np.allclose(g, g[0], atol=1e-9)                              # R == G == B
    assert 0.0 < g[0] < 1.0
    assert oklab_to_srgb(0.25, 0.0, 0.0)[0] < g[0] < oklab_to_srgb(0.75, 0.0, 0.0)[0]


def test_oklab_shape_and_range():
    L = np.linspace(0.0, 1.0, 7)
    rgb = oklab_to_srgb(L, 0.2 * np.cos(L), 0.2 * np.sin(L))
    assert rgb.shape == (7, 3)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0


def test_oklab_clips_out_of_gamut_without_nan():
    rgb = oklab_to_srgb(0.5, 0.9, -0.9)                                 # far outside sRGB
    assert np.all(np.isfinite(rgb))
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0


def test_chroma_actually_shifts_hue():
    a = complex_srgb(np.exp(0j), contours=False)
    b = complex_srgb(np.exp(2j), contours=False)
    assert not np.allclose(a, b)                                       # same modulus, different arg


# ------------------------------------------------------- domain colouring ----

def test_complex_srgb_shape_and_range():
    z = np.array([[0.5 + 0.5j, 1 + 0j], [-1 + 0j, 3 - 2j]])
    rgb = complex_srgb(z)
    assert rgb.shape == (2, 2, 3)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0


def test_zero_is_dark_and_large_modulus_is_light():
    dark = complex_srgb(0 + 0j, contours=False)
    mid = complex_srgb(1 + 0j, contours=False)
    light = complex_srgb(1e6 + 0j, contours=False)
    assert dark.max() < mid.max() < light.max()
    assert np.allclose(dark, 0.0, atol=1e-9)


def test_pole_renders_white_not_grey():
    rgb = complex_srgb(np.inf + 0j, contours=False)
    assert np.allclose(rgb, 1.0, atol=1e-6)


def test_nan_falls_back_to_the_sentinel_colour():
    rgb = complex_srgb(np.nan + 1j * np.nan, nan_rgb=(0.25, 0.25, 0.25))
    assert np.allclose(rgb, 0.25)


def test_mixed_array_keeps_every_sample_finite():
    z = np.array([0 + 0j, 1 + 0j, np.inf + 0j, np.nan + 0j, -2 - 2j])
    rgb = complex_srgb(z)
    assert rgb.shape == (5, 3)
    assert np.all(np.isfinite(rgb))


def test_abs_scale_endpoints():
    assert abs_scale(np.array(0.0)) == 0.0
    assert abs_scale(np.array(1.0)) == 0.5
    assert abs_scale(np.array(1e12)) > 0.999


def test_unit_contour_is_brighter_than_its_neighbourhood():
    on = complex_srgb(1.0 + 0j).mean()
    off = complex_srgb(1.35 + 0j).mean()
    assert on > off


def test_jax_input_is_accepted():
    z = jnp.array([1 + 0j, 0 + 1j, -1 + 0j])
    rgb = complex_srgb(z)
    assert isinstance(rgb, np.ndarray)
    assert rgb.shape == (3, 3)


def test_pole_at_origin_is_silent_and_finite():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rgb = domain_rgb(lambda z: 1.0 / z, (-2, 2), (-2, 2), 101)     # odd res samples z == 0
    assert not [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert rgb.shape == (101, 101, 3)
    assert np.all(np.isfinite(rgb))
    assert np.allclose(rgb[50, 50], 1.0, atol=1e-6)                    # the pole itself


def test_essential_singularity_is_silent_and_finite():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        rgb = domain_rgb(lambda z: np.exp(1.0 / z), (-1, 1), (-1, 1), 41)
    assert not [x for x in w if issubclass(x.category, RuntimeWarning)]
    assert np.all(np.isfinite(rgb))


def test_zeros_of_a_polynomial_are_dark():
    rgb = domain_rgb(lambda z: z ** 3 - 1.0, (-2, 2), (-2, 2), 201, contours=False)
    ny, nx = 201, 201
    j = int(round((1.0 - (-2)) / 4.0 * (nx - 1)))                      # z = 1 + 0i
    i = int(round((0.0 - (-2)) / 4.0 * (ny - 1)))
    assert rgb[i, j].max() < rgb[0, 0].max()


def test_non_complex_input_is_promoted():
    rgb = complex_srgb(np.array([1.0, 2.0]))
    assert rgb.shape == (2, 3)


# -------------------------------------------------------- roots of unity ----

def test_roots_of_unity_positions():
    w = roots_of_unity(4)
    assert np.allclose(w, [1 + 0j, 1j, -1 + 0j, -1j], atol=1e-12)


def test_roots_of_unity_lie_on_the_circle_and_sum_to_zero():
    for n in (2, 3, 5, 12):
        w = roots_of_unity(n)
        assert w.shape == (n,)
        assert np.allclose(np.abs(w), 1.0)
        assert abs(w.sum()) < 1e-12
        assert np.allclose(w ** n, 1.0, atol=1e-10)


def test_roots_of_unity_radius_scales():
    assert np.allclose(np.abs(roots_of_unity(6, 2.5)), 2.5)


def test_roots_of_unity_rejects_n_below_one():
    with pytest.raises(ValueError, match="needs n >= 1"):
        roots_of_unity(0)


# ------------------------------------------------------------- renderers ----

def test_argand_draws_rules_and_arrowed_variants(ax):
    for layer in (argand(), argand(2.0, ticks=0.5), argand(2.0, labels=False)):
        d = draw_fn(layer)(ax, layer)
        assert d.artists
        assert d.update is None


def test_unit_circle_with_each_label_style(ax):
    for kind in (None, "index", "power", "exp"):
        layer = unit_circle(5, labels=kind)
        d = draw_fn(layer)(ax, layer)
        assert d.artists


def test_domain_color_layer_draws_an_image(ax):
    layer = domain_color(lambda z: np.sin(z ** 3) / z, (-2, 2), (-2, 2), 64)
    d = draw_fn(layer)(ax, layer)
    assert len(d.artists) == 1
    assert d.artists[0].get_array().shape == (64, 64, 3)
    assert ax.get_aspect() == "auto"                                   # aspect left to the caller


def test_static_phasor_has_no_update(ax):
    layer = phasor(1 + 1j, arc=True, label=r"$z$")
    d = draw_fn(layer)(ax, layer)
    assert d.update is None
    assert len(d.artists) == 3                                          # arrow, arc, label


def test_spinning_phasor_update_moves_the_arrow(ax):
    layer = phasor(1 + 0j, arc=True, label=r"$e^{i\theta}$", spin=1.0)
    d = draw_fn(layer)(ax, layer)
    assert callable(d.update)

    arrow = d.artists[0]
    start = tip(arrow).copy()
    assert np.allclose(start, [1.0, 0.0])

    d.update(0.25)                                                      # quarter turn
    assert np.allclose(tip(arrow), [0.0, 1.0], atol=1e-9)

    d.update(1.0)                                                       # full turn returns home
    assert np.allclose(tip(arrow), start, atol=1e-9)


def test_spinning_phasor_preserves_modulus(ax):
    layer = phasor(2 - 1j, spin=0.5)
    d = draw_fn(layer)(ax, layer)
    r0 = abs(2 - 1j)
    for t in (0.0, 0.3, 0.7, 1.0):
        d.update(t)
        assert abs(np.hypot(*tip(d.artists[0])) - r0) < 1e-9


def test_zero_phasor_skips_the_arc(ax):
    layer = phasor(0 + 0j, arc=True)
    d = draw_fn(layer)(ax, layer)
    assert len(d.artists) == 1                                          # arrow only


# ----------------------------------------------------------- constructors ----

def test_constructors_validate_eagerly():
    with pytest.raises(ValueError, match="extent must be positive"):
        argand(-1.0)
    with pytest.raises(ValueError, match="ticks require an explicit extent"):
        argand(ticks=0.5)
    with pytest.raises(ValueError, match="radius must be positive"):
        unit_circle(4, radius=0.0)
    with pytest.raises(ValueError, match="labels must be"):
        unit_circle(4, labels="greek")
    with pytest.raises(ValueError, match="needs a finite tip"):
        phasor(complex(np.inf, 0.0))
    with pytest.raises(ValueError, match="arc_r must be positive"):
        phasor(1 + 0j, arc_r=0.0)
    with pytest.raises(TypeError, match="needs a callable"):
        domain_color("z**2")
    with pytest.raises(ValueError, match="res must be >= 2"):
        domain_color(lambda z: z, res=1)
    with pytest.raises(ValueError, match="increasing ranges"):
        domain_color(lambda z: z, re=(2.0, -2.0))


def test_zorder_is_carried_through_and_not_shadowed():
    assert phasor(1 + 0j, z=7).z == 7
    assert phasor(1 + 0j, z=7).w == 1 + 0j
    assert unit_circle(3, z=4).z == 4
    assert domain_color(lambda z: z, z=2).z == 2
