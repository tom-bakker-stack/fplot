""" .xticks()/.yticks(): placement, naming, styling and the ordering they depend on """
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import plot

X = np.linspace(0.0, 6.0, 20)
M = np.arange(9.0).reshape(3, 3)
NAMES = ["a", "b", "c"]


def _labels(fig, axis="x"):
    ax = fig.axes[0]
    got = ax.get_xticklabels() if axis == "x" else ax.get_yticklabels()
    return [t.get_text() for t in got]


# -- placement and naming ----------------------------------------------------

def test_names_alone_land_on_the_cells_a_heatmap_already_uses():
    p = plot().heatmap(M, colorbar=False).xticks(NAMES).yticks(NAMES)
    assert p.spec.axes.xticks.pos == (0.0, 1.0, 2.0)
    assert p.spec.axes.xticks.labels == ("a", "b", "c")
    fig, _ = p.figure()
    assert _labels(fig) == NAMES and _labels(fig, "y") == NAMES
    plt.close(fig)


def test_positions_and_labels_can_be_given_separately():
    fig, _ = plot(X, X).xticks([0, 3, 6], ["lo", "mid", "hi"]).figure()
    ax = fig.axes[0]
    assert list(ax.get_xticks()) == [0.0, 3.0, 6.0]
    assert _labels(fig) == ["lo", "mid", "hi"]
    plt.close(fig)


def test_positions_alone_leave_matplotlib_to_format_them():
    p = plot(X, X).xticks([0, 2, 4])
    assert p.spec.axes.xticks.labels is None
    fig, _ = p.figure()
    assert list(fig.axes[0].get_xticks()) == [0.0, 2.0, 4.0]
    plt.close(fig)


def test_label_kwargs_reach_the_text():
    fig, _ = plot(X, X).xticks(NAMES, rotation=90, fontsize=7).figure()
    t = fig.axes[0].get_xticklabels()[0]
    assert t.get_rotation() == 90 and t.get_fontsize() == 7
    plt.close(fig)


def test_ticks_are_math_checked_like_every_other_label():
    plot(X, X).xticks([r"$\frac{1}{2}$"])            # fine
    with pytest.raises(ValueError, match="not valid mathtext"):
        plot(X, X).xticks([r"$\tfrac{1}{2}$"])       # outside the mathtext subset


def test_ticks_clone_rather_than_mutate():
    base = plot(X, X)
    named = base.xticks(NAMES)
    assert base.spec.axes.xticks is None
    assert named.spec.axes.xticks is not None


# -- the ordering this depends on --------------------------------------------

def test_ticks_survive_a_log_scale():
    # Regression: set_xscale installs a fresh locator and formatter, so ticks applied
    # before it are silently discarded. They have to be set after the scale.
    fig, _ = plot(X + 1, X + 1).logx().logy().xticks([1, 3, 5], NAMES).yticks([1, 3, 5], NAMES).figure()
    assert _labels(fig) == NAMES
    assert _labels(fig, "y") == NAMES
    plt.close(fig)


def test_ticks_survive_on_a_heatmap_whose_layer_sets_its_own():
    # imshow installs its own integer ticks while drawing; ours are applied afterwards.
    fig, _ = plot().heatmap(M, colorbar=False).xticks(NAMES).figure()
    assert _labels(fig) == NAMES
    plt.close(fig)


# -- validation --------------------------------------------------------------

def test_mismatched_positions_and_labels_are_rejected():
    with pytest.raises(ValueError, match="3 positions but 2 labels"):
        plot(X, X).xticks([0, 1, 2], ["a", "b"])


def test_styling_without_labels_is_rejected_here_not_inside_matplotlib():
    with pytest.raises(ValueError, match="styles the labels"):
        plot(X, X).xticks([0, 1, 2], rotation=45)


def test_non_finite_positions_are_rejected():
    with pytest.raises(ValueError, match="must be finite"):
        plot(X, X).xticks([0.0, np.nan])


def test_heatmap_names_in_x_point_at_the_tick_api():
    # Passing names to x= is a natural guess; without the guard numpy raises
    # "ufunc 'subtract' did not contain a loop", which names nothing the caller wrote.
    with pytest.raises(ValueError, match=r"numeric cell-centre coordinates.*\.xticks"):
        plot().heatmap(M, x=NAMES, y=NAMES)
    with pytest.raises(ValueError, match=r"numeric cell-centre coordinates.*\.yticks"):
        plot().heatmap(M, x=[0, 1, 2], y=NAMES)
