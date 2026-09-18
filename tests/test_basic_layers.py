""" Heatmap, Arrow and Vector: geometry, the Vector-is-an-Arrow contract, and validation """
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import Arrow, Heatmap, Vector, plot
from fplot._basic import _cell_centers, _draw_arrow
from fplot._registry import draw_fn, registered

jnp = pytest.importorskip("jax.numpy")

M = np.arange(12, dtype=float).reshape(3, 4)


# -- heatmap -----------------------------------------------------------------

def test_heatmap_renders_and_takes_jax(tmp_path):
    plot().heatmap(jnp.asarray(M)).save(str(tmp_path / "h.png"))
    assert isinstance(plot().heatmap(jnp.asarray(M)).spec.layers[0].values, np.ndarray)


def test_heatmap_rejects_wrong_rank_and_empty():
    with pytest.raises(ValueError, match="needs a 2-D array"):
        plot().heatmap(np.arange(5.0))
    with pytest.raises(ValueError, match="non-empty"):
        plot().heatmap(np.empty((0, 3)))


def test_heatmap_rejects_bad_origin_extent_and_format():
    with pytest.raises(ValueError, match="origin must be"):
        plot().heatmap(M, origin="middle")
    with pytest.raises(ValueError, match="extent must be"):
        plot().heatmap(M, extent=(0, 1, 2))
    # A bad format spec would otherwise raise once per cell, deep inside the draw.
    with pytest.raises(ValueError):
        plot().heatmap(M, annotate=".2q")


def test_heatmap_annotate_true_becomes_a_format_spec():
    assert plot().heatmap(M, annotate=True).spec.layers[0].annotate == ".2g"
    assert plot().heatmap(M, annotate=".3f").spec.layers[0].annotate == ".3f"
    assert plot().heatmap(M).spec.layers[0].annotate is None


def test_heatmap_cell_centres_follow_extent_and_origin():
    # Default extent: cell (i,j) sits on (j,i).
    xs, ys = _cell_centers(Heatmap(values=M))
    assert np.allclose(xs, [0, 1, 2, 3]) and np.allclose(ys, [0, 1, 2])

    # origin="upper" puts row 0 at the TOP of the extent, so y walks downwards.
    up = Heatmap(values=M, extent=(0.0, 4.0, 0.0, 3.0), origin="upper")
    xs, ys = _cell_centers(up)
    assert np.allclose(xs, [0.5, 1.5, 2.5, 3.5])
    assert np.allclose(ys, [2.5, 1.5, 0.5])

    lo = Heatmap(values=M, extent=(0.0, 4.0, 0.0, 3.0), origin="lower")
    assert np.allclose(_cell_centers(lo)[1], [0.5, 1.5, 2.5])


def test_heatmap_annotation_skips_non_finite_cells():
    V = M.copy()
    V[0, 0] = np.nan
    fig, _ = plot().heatmap(V, annotate=".0f", colorbar=False).figure()
    ax = fig.axes[0]
    assert len(ax.texts) == V.size - 1          # the NaN cell carries no label
    plt.close(fig)


def test_heatmap_does_not_hijack_the_callers_aspect():
    # imshow forces equal aspect unless told otherwise; .aspect() must still win.
    fig, _ = plot().heatmap(M, colorbar=False).aspect(2.0).figure()
    assert fig.axes[0].get_aspect() == 2.0
    plt.close(fig)


def test_heatmap_colorbar_is_optional():
    fig, _ = plot().heatmap(M, colorbar=True, cbar_label=r"$|z|$").figure()
    assert len(fig.axes) == 2                   # the colorbar is its own axes
    plt.close(fig)
    fig, _ = plot().heatmap(M, colorbar=False).figure()
    assert len(fig.axes) == 1
    plt.close(fig)


# -- vector is an arrow ------------------------------------------------------

def test_vector_is_an_arrow_pinned_to_the_origin():
    v = Vector(x=2.0, y=1.0)
    assert isinstance(v, Arrow)
    assert (v.x0, v.y0) == (0.0, 0.0)


def test_vector_needs_no_renderer_of_its_own():
    # The registry walks the MRO, so Vector resolves to Arrow's draw fn.
    assert "Vector" not in registered()
    assert draw_fn(Vector(x=1.0, y=1.0)) is _draw_arrow


def test_vector_rejects_a_free_tail():
    with pytest.raises(ValueError, match="anchored at the origin"):
        Vector(x0=1.0, x=2.0, y=1.0)


def test_label_sits_at_the_tip_for_a_vector_and_mid_shaft_for_an_arrow():
    assert Vector(x=2.0, y=1.0).label_xy() == pytest.approx((2.16, 1.08))
    assert Arrow(x0=0.0, y0=0.0, x=2.0, y=1.0).label_xy() == (1.0, 0.5)
    assert Arrow(x0=-1.0, y0=-1.0, x=1.0, y=3.0).label_xy() == (0.0, 1.0)


# -- builder surface ---------------------------------------------------------

def test_vector_accepts_a_pair_or_a_sequence():
    a = plot().vector(2.0, 1.0).spec.layers[0]
    b = plot().vector(jnp.array([2.0, 1.0])).spec.layers[0]
    c = plot().vector(np.array([2.0, 1.0])).spec.layers[0]
    assert (a.x, a.y) == (b.x, b.y) == (c.x, c.y) == (2.0, 1.0)


def test_arrow_accepts_two_points_or_four_scalars():
    a = plot().arrow((-1.0, -1.0), (1.0, 2.0)).spec.layers[0]
    b = plot().arrow(-1.0, -1.0, 1.0, 2.0).spec.layers[0]
    assert (a.x0, a.y0, a.x, a.y) == (b.x0, b.y0, b.x, b.y) == (-1.0, -1.0, 1.0, 2.0)


def test_arrow_rejects_a_wrong_number_of_positional_args():
    with pytest.raises(TypeError, match=r"\(tail, tip\) or \(x0, y0, x, y\)"):
        plot().arrow(1.0, 2.0, 3.0)
    with pytest.raises(TypeError, match="expected"):
        plot().arrow((1.0, 2.0))


def test_endpoints_must_be_finite_and_two_dimensional():
    with pytest.raises(ValueError, match="must be finite"):
        plot().vector(np.inf, 1.0)
    with pytest.raises(ValueError, match="must be finite"):
        plot().arrow((0.0, 0.0), (1.0, np.nan))
    with pytest.raises(ValueError, match="expected 2 components"):
        plot().vector(np.array([1.0, 2.0, 3.0]))


def test_labels_go_through_the_mathtext_guard():
    with pytest.raises(ValueError, match="not valid mathtext"):
        plot().vector(1.0, 1.0, label=r"$\tfrac{1}{2}$")
    plot().vector(1.0, 1.0, label=r"$\hat{v}$")


def test_arrow_forwards_kw_including_a_user_zorder(tmp_path):
    (plot()
     .vector(2.0, 1.0, label=r"$v$", color="C3", zorder=9)
     .arrow((0.0, 0.0), (2.0, 1.0), color="0.7", ls=":")
     .equal().xlim(-3, 3).ylim(-3, 3)
     .save(str(tmp_path / "a.png")))


# -- animation ---------------------------------------------------------------

def test_grow_animates_the_tip_out_along_the_shaft():
    fig, ax = plt.subplots()
    drawn = _draw_arrow(ax, Vector(x=2.0, y=1.0, grow=True, label=r"$v$"))
    assert drawn.update is not None

    drawn.update(1.0)
    assert drawn.artists[0]._posA_posB[1] == pytest.approx((2.0, 1.0))
    drawn.update(0.5)
    assert drawn.artists[0]._posA_posB[1] == pytest.approx((1.0, 0.5))

    # t=0 would be a zero-length arrow, which divides by its own norm.
    drawn.update(0.0)
    tip = drawn.artists[0]._posA_posB[1]
    assert tip != (0.0, 0.0) and np.hypot(*tip) < 0.01
    plt.close(fig)


def test_a_static_arrow_is_not_animatable():
    fig, ax = plt.subplots()
    assert _draw_arrow(ax, Vector(x=1.0, y=1.0)).update is None
    plt.close(fig)


def test_growing_vector_writes_an_animation(tmp_path):
    out = (plot().vector(2.0, 1.0, grow=True, label=r"$v$")
           .equal().xlim(-3, 3).ylim(-3, 3)
           .animate(frames=6, fps=12)
           .save(str(tmp_path / "grow.gif")))
    assert (tmp_path / "grow.gif").stat().st_size > 0
    assert out.endswith("grow.gif")


# -- immutability holds for the new layers -----------------------------------

def test_new_layers_clone_like_every_other():
    base = plot().heatmap(M)
    a = base.vector(1.0, 1.0)
    assert len(base.spec.layers) == 1 and len(a.spec.layers) == 2
    assert Vector(x=1.0, y=1.0) != Vector(x=1.0, y=1.0)      # eq=False -> identity
