""" Heatmap coordinate fixes: y-up default, and placing cells on user-supplied axes """
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import plot

jnp = pytest.importorskip("jax.numpy")

M = np.arange(12, dtype=float).reshape(3, 4)          # 3 rows, 4 columns
XS = np.array([0.0, 1.0, 2.5, 6.0])                   # non-uniform, len 4 = columns
YS = np.array([0.0, 0.5, 3.0])                        # non-uniform, len 3 = rows


# -- y-axis orientation ------------------------------------------------------

def test_heatmap_default_is_y_up_and_the_axis_is_not_inverted():
    # matplotlib's imshow with the "upper" origin sets extents (2.5, -0.5), inverting the
    # y-axis so its labels descend from 0 at the top. fplot's default is the opposite.
    fig, _ = plot().heatmap(M).figure()
    assert not fig.axes[0].yaxis_inverted()
    assert fig.axes[0].get_ylim() == (-0.5, 2.5)
    assert fig.axes[0].get_xlim() == (-0.5, 3.5)      # cell (i,j) on (j,i), the same as before
    plt.close(fig)


def test_heatmap_origin_upper_is_still_available_for_matrix_style():
    # Row 0 at the top, y-labels descending -- the np.print look, on purpose.
    fig, _ = plot().heatmap(M, origin="upper").figure()
    assert fig.axes[0].yaxis_inverted()
    assert fig.axes[0].get_ylim() == (2.5, -0.5)
    plt.close(fig)


# -- user-supplied x and y axes ----------------------------------------------

def test_heatmap_places_cells_at_the_given_coordinates():
    fig, _ = plot().heatmap(M, x=XS, y=YS, colorbar=False).figure()
    ax = fig.axes[0]
    assert not ax.yaxis_inverted()
    # Cell edges: midpoints between neighbours, a half-gap at each end.
    assert ax.get_xlim() == pytest.approx((-0.5, 7.75))
    assert ax.get_ylim() == pytest.approx((-0.25, 4.25))
    plt.close(fig)


def test_heatmap_annotation_sits_on_the_user_coordinates():
    fig, _ = plot().heatmap(M, x=XS, y=YS, annotate=".0f", colorbar=False).figure()
    ax = fig.axes[0]
    labels = {tuple(np.round(np.asarray(t.get_position()), 6)): t.get_text()
              for t in ax.texts if not t.get_text().startswith("$")}
    assert labels[(0.0, 0.0)] == "0"                  # cell (0,0), bottom-left
    assert labels[(6.0, 3.0)] == "11"                 # cell (2,3), top-right
    plt.close(fig)


def test_heatmap_x_y_accept_jax_arrays(tmp_path):
    L = plot().heatmap(jnp.asarray(M), x=jnp.asarray(XS), y=jnp.asarray(YS)).spec.layers[0]
    assert isinstance(L.x, np.ndarray) and isinstance(L.values, np.ndarray)
    plot().heatmap(jnp.asarray(M), x=jnp.asarray(XS), y=jnp.asarray(YS)).save(str(tmp_path / "h.png"))


def test_heatmap_descending_coordinates_are_normalised_to_ascending():
    L = plot().heatmap(M, x=XS[::-1], y=YS[::-1]).spec.layers[0]
    np.testing.assert_array_equal(L.x, XS)            # stored ascending
    np.testing.assert_array_equal(L.y, YS)
    np.testing.assert_array_equal(L.values, M[::-1, ::-1])   # values follow their cells
    fig, _ = plot().heatmap(M, x=XS[::-1], y=YS[::-1]).figure()
    assert not fig.axes[0].yaxis_inverted()
    plt.close(fig)


def test_heatmap_xlim_ylim_chain_over_a_coordinate_heatmap():
    fig, _ = (plot().heatmap(M, x=XS, y=YS, colorbar=False)
              .xlim(-1, 8).ylim(-2, 5).figure())
    ax = fig.axes[0]
    assert ax.get_xlim() == (-1.0, 8.0)
    assert ax.get_ylim() == (-2.0, 5.0)
    assert not ax.yaxis_inverted()
    plt.close(fig)


def test_heatmap_single_row_and_single_column_work():
    fig, _ = (plot().heatmap(np.array([[1.0, 2.0]]), x=np.array([7.0, 9.0]),
                             y=np.array([4.0]), colorbar=False).figure())
    ax = fig.axes[0]
    assert ax.get_xlim() == (6.0, 10.0)
    assert ax.get_ylim() == (3.5, 4.5)
    plt.close(fig)


# -- call-site validation ----------------------------------------------------

def test_heatmap_requires_both_coordinate_vectors_or_neither():
    with pytest.raises(ValueError, match="both x= and y="):
        plot().heatmap(M, x=XS)
    with pytest.raises(ValueError, match="both x= and y="):
        plot().heatmap(M, y=YS)
    plot().heatmap(M)                                  # neither is fine


def test_heatmap_rejects_coordinates_of_the_wrong_length():
    with pytest.raises(ValueError, match=r"x has 3 coordinates but the grid has 4 columns"):
        plot().heatmap(M, x=XS[:3], y=YS)
    with pytest.raises(ValueError, match=r"y has 5 coordinates but the grid has 3 rows"):
        plot().heatmap(M, x=XS, y=np.arange(5.0))


def test_heatmap_rejects_non_monotonic_or_repeated_coordinates():
    with pytest.raises(ValueError, match="strictly monotonic"):
        plot().heatmap(M, x=np.array([0.0, 2.0, 1.0, 6.0]), y=YS)
    with pytest.raises(ValueError, match="strictly monotonic"):
        plot().heatmap(M, x=XS, y=np.repeat(1.0, 3))


def test_heatmap_x_y_and_extent_are_mutually_exclusive():
    with pytest.raises(ValueError, match="one-rectangle alternative"):
        plot().heatmap(M, x=XS, y=YS, extent=(0, 6, 0, 3))


def test_heatmap_x_y_and_origin_are_mutually_exclusive():
    with pytest.raises(ValueError, match="no origin="):
        plot().heatmap(M, x=XS, y=YS, origin="upper")


# -- the old unit-cell behaviour is unchanged -------------------------------

def test_heatmap_extent_path_still_works_both_ways():
    fig, _ = plot().heatmap(M, extent=(0, 4, 0, 3)).figure()
    assert not fig.axes[0].yaxis_inverted()            # default origin is now "lower"
    assert fig.axes[0].get_xlim() == (0.0, 4.0)
    assert fig.axes[0].get_ylim() == (0.0, 3.0)
    plt.close(fig)
