""" Hist: binning, density, orientation, kw passthrough, and up-front validation """
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import Hist, plot
from fplot._registry import draw_fn, registered

jnp = pytest.importorskip("jax.numpy")

V = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5])


# -- the basics --------------------------------------------------------------

def test_hist_is_registered_and_renders(tmp_path):
    assert "Hist" in registered()
    assert draw_fn(Hist(values=V)) is not None
    plot().hist(V).save(str(tmp_path / "h.png"))
    assert (tmp_path / "h.png").stat().st_size > 0


def test_hist_takes_jax_and_coerces_at_the_boundary():
    L = plot().hist(jnp.asarray(V)).spec.layers[0]
    assert isinstance(L.values, np.ndarray)


def test_hist_chain_clones_like_every_other_layer():
    base = plot().grid()
    a = base.hist(V)
    assert len(base.spec.layers) == 0 and len(a.spec.layers) == 1
    assert repr(a) == "<fplot.Plot [Hist]>"


# -- what actually lands in the bins -----------------------------------------

def test_hist_counts_are_the_real_bin_contents():
    # 8 evenly spaced points over [0, 3.5] into 2 bins -> 4 and 4.
    fig, _ = plot().hist(V, bins=2).figure()
    heights = [p.get_height() for p in fig.axes[0].patches]
    assert heights == [4.0, 4.0]
    plt.close(fig)


def test_hist_explicit_edges_are_honoured():
    fig, _ = plot().hist(V, bins=[0.0, 1.0, 4.0]).figure()
    # [0, 1) -> 0.0, 0.5 ; [1, 4] -> the remaining six
    assert [p.get_height() for p in fig.axes[0].patches] == [2.0, 6.0]
    plt.close(fig)


def test_hist_density_integrates_to_one():
    fig, _ = plot().hist(V, bins=4, density=True).figure()
    bars = fig.axes[0].patches
    area = sum(p.get_height() * p.get_width() for p in bars)
    assert area == pytest.approx(1.0)
    plt.close(fig)


def test_hist_cumulative_ends_at_the_sample_size():
    fig, _ = plot().hist(V, bins=4, cumulative=True).figure()
    assert max(p.get_height() for p in fig.axes[0].patches) == pytest.approx(V.size)
    plt.close(fig)


def test_hist_range_clips_the_span():
    fig, _ = plot().hist(V, bins=2, range=(0.0, 2.0)).figure()
    # Only 0.0 .. 2.0 is binned; 2.5, 3.0, 3.5 fall outside and are dropped.
    assert sum(p.get_height() for p in fig.axes[0].patches) == 5.0
    plt.close(fig)


def test_hist_weights_scale_the_bars():
    w = np.full(V.size, 2.0)
    fig, _ = plot().hist(V, bins=2, weights=w).figure()
    assert [p.get_height() for p in fig.axes[0].patches] == [8.0, 8.0]
    plt.close(fig)


def test_hist_horizontal_swaps_the_bar_axis():
    fig, _ = plot().hist(V, bins=2, orientation="horizontal").figure()
    # Vertical bars grow in height; horizontal ones grow in width.
    assert [p.get_width() for p in fig.axes[0].patches] == [4.0, 4.0]
    plt.close(fig)


def test_hist_bins_strategy_string_reaches_numpy():
    fig, _ = plot().hist(V, bins="sqrt").figure()
    assert len(fig.axes[0].patches) == len(np.histogram_bin_edges(V, bins="sqrt")) - 1
    plt.close(fig)


# -- kw passthrough ----------------------------------------------------------

def test_hist_forwards_kw_and_supports_legend():
    fig, _ = plot().hist(V, bins=2, color="C3", alpha=0.5, label="sample").legend().figure()
    ax = fig.axes[0]
    assert ax.patches[0].get_alpha() == 0.5
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["sample"]
    plt.close(fig)


def test_hist_step_histtype_still_yields_artists():
    d = draw_fn(Hist(values=V, bins=2, histtype="step"))
    fig, ax = plt.subplots()
    assert len(d(ax, Hist(values=V, bins=2, histtype="step")).artists) > 0
    plt.close(fig)


def test_two_hists_overlay_in_one_chain():
    p = plot().hist(V, alpha=0.5).hist(V + 1.0, alpha=0.5)
    assert [type(L).__name__ for L in p.spec.layers] == ["Hist", "Hist"]


# -- validation, all raised at the .hist() call ------------------------------

def test_hist_rejects_2d_because_matplotlib_would_read_it_as_many_datasets():
    with pytest.raises(ValueError, match="one 1-D sample"):
        plot().hist(np.arange(12.0).reshape(3, 4))


def test_hist_rejects_empty():
    with pytest.raises(ValueError, match="at least one value"):
        plot().hist(np.empty(0))


def test_hist_rejects_non_finite_rather_than_failing_inside_numpy():
    with pytest.raises(ValueError, match="non-finite"):
        plot().hist(np.array([1.0, np.nan, 2.0]))
    with pytest.raises(ValueError, match="non-finite"):
        plot().hist(np.array([1.0, np.inf]))


def test_hist_rejects_bad_bins():
    with pytest.raises(ValueError, match="bins >= 1"):
        plot().hist(V, bins=0)
    with pytest.raises(ValueError, match="strategy must be"):
        plot().hist(V, bins="ideal")
    with pytest.raises(ValueError, match="at least 2 entries"):
        plot().hist(V, bins=[1.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        plot().hist(V, bins=[0.0, 2.0, 1.0])


def test_hist_rejects_edges_and_range_together():
    with pytest.raises(ValueError, match="alternative to edges"):
        plot().hist(V, bins=[0.0, 1.0, 2.0], range=(0.0, 2.0))


def test_hist_rejects_bad_range():
    with pytest.raises(ValueError, match="lo < hi"):
        plot().hist(V, range=(2.0, 1.0))
    with pytest.raises(ValueError, match="lo < hi"):
        plot().hist(V, range=(1.0, 1.0))
    with pytest.raises(ValueError, match="must be finite"):
        plot().hist(V, range=(0.0, np.inf))


def test_hist_rejects_mismatched_weights():
    with pytest.raises(ValueError, match="weights must match"):
        plot().hist(V, weights=np.ones(3))


def test_hist_rejects_bad_orientation_and_histtype():
    with pytest.raises(ValueError, match="orientation must be"):
        plot().hist(V, orientation="sideways")
    with pytest.raises(ValueError, match="histtype must be"):
        plot().hist(V, histtype="outline")
