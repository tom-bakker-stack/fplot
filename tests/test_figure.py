""" Figure tests: grid layout, shared/independent subplots, animation, validation """
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import Figure, figure, plot

X = np.linspace(0.0, 6.0, 20)


def test_figure_defaults_to_a_single_row():
    f = figure(plot(X, X), plot(X, -X), plot(X, X ** 2))
    assert repr(f) == "<fplot.Figure [3 plots, 1x3]>"


def test_figure_add_matches_the_variadic_constructor():
    a = figure(plot(X, X), plot(X, -X))
    b = figure().add(plot(X, X)).add(plot(X, -X))
    assert repr(a) == repr(b)


def test_figure_is_immutable_like_plot():
    base = figure(plot(X, X))
    grown = base.add(plot(X, -X))
    assert len(base._plots) == 1
    assert len(grown._plots) == 2


def test_explicit_shape_lays_out_axes_and_hides_unused_cells(tmp_path):
    f = figure(plot(X, X), plot(X, -X), plot(X, X ** 2)).shape(2, 2)
    fig, anim = f.figure()
    axes = fig.axes
    assert len(axes) == 4
    assert anim is None
    assert axes[3].get_visible() is False   # the 4th cell has no subplot
    plt.close(fig)


def test_shape_with_only_rows_or_cols_infers_the_other():
    five = tuple(plot(X, X) for _ in range(5))
    assert figure(*five)._with(rows=2)._grid() == (2, 3)
    assert figure(*five)._with(cols=2)._grid() == (3, 2)


def test_shape_rejects_a_grid_too_small_for_the_plot_count():
    f = figure(plot(X, X), plot(X, -X), plot(X, X ** 2)).shape(1, 2)
    with pytest.raises(ValueError, match="has only 2 cells for 3 plots"):
        f.figure()


def test_shape_rejects_non_positive_dimensions():
    with pytest.raises(ValueError, match="rows >= 1 and cols >= 1"):
        figure(plot(X, X)).shape(0, 1)


def test_empty_figure_is_rejected():
    with pytest.raises(ValueError, match="no plots"):
        Figure().figure()


def test_each_subplot_keeps_its_own_axes_settings(tmp_path):
    f = (figure()
         .add(plot(X, X).title("A").xlim(0, 3))
         .add(plot(X, -X).title("B").xlim(-3, 0)))
    fig, _ = f.figure()
    assert fig.axes[0].get_title() == "A"
    assert fig.axes[1].get_title() == "B"
    assert fig.axes[0].get_xlim() == pytest.approx((0, 3))
    assert fig.axes[1].get_xlim() == pytest.approx((-3, 0))
    plt.close(fig)


def test_figure_size_and_dpi_override_the_canvas(tmp_path):
    f = figure(plot(X, X)).size(10, 4).dpi(150)
    fig, _ = f.figure()
    assert fig.get_size_inches() == pytest.approx((10, 4))
    assert fig.dpi == 150
    plt.close(fig)


def test_a_wholly_empty_trailing_row_is_dropped_not_drawn_blank():
    # 24 plots into 4 columns reach only 6 rows, so asking for 7 must not leave a blank
    # band a row high -- the grid that comes back is the grid that appears.
    f = figure(*[plot(X, X) for _ in range(24)]).shape(7, 4)
    assert f._grid() == (6, 4)
    fig, _ = f.figure()
    assert len(fig.axes) == 24 and all(a.get_visible() for a in fig.axes)
    assert fig.get_size_inches() == pytest.approx((4 * 6.4, 6 * 4.8))
    plt.close(fig)


def test_a_partly_filled_last_row_still_keeps_its_hidden_cells():
    # Trimming is per-row: 23 plots still need a 6th row, whose spare cell stays hidden.
    f = figure(*[plot(X, X) for _ in range(23)]).shape(7, 4)
    assert f._grid() == (6, 4)
    fig, _ = f.figure()
    assert sum(a.get_visible() for a in fig.axes) == 23
    assert len(fig.axes) == 24
    plt.close(fig)


def test_an_exactly_filled_grid_is_left_alone():
    f = figure(*[plot(X, X) for _ in range(28)]).shape(7, 4)
    assert f._grid() == (7, 4)
    plt.close(f.figure()[0])


# -- default canvas size and layout ------------------------------------------

def test_figure_canvas_grows_with_the_grid():
    # One cell per subplot, each the size a lone Plot would get -- otherwise a big grid
    # squeezes every subplot to a thumbnail.
    fig, _ = figure(*[plot(X, X) for _ in range(6)]).shape(2, 3).figure()
    assert fig.get_size_inches() == pytest.approx((3 * 6.4, 2 * 4.8))
    plt.close(fig)


def test_single_subplot_figure_keeps_the_plain_plot_default():
    # A 1x1 Figure must not change size just because auto-sizing exists.
    fig, _ = figure(plot(X, X)).figure()
    assert fig.get_size_inches() == pytest.approx((6.4, 4.8))
    plt.close(fig)


def test_explicit_size_still_beats_the_auto_canvas():
    fig, _ = figure(*[plot(X, X) for _ in range(6)]).shape(2, 3).size(9, 3).figure()
    assert fig.get_size_inches() == pytest.approx((9, 3))
    plt.close(fig)


def test_a_subplots_own_size_acts_as_the_cell_size():
    fig, _ = figure(plot(X, X).size(3.0, 2.0), plot(X, X)).shape(1, 2).figure()
    assert fig.get_size_inches() == pytest.approx((2 * 3.0, 1 * 2.0))
    plt.close(fig)


def test_auto_canvas_is_capped_so_a_huge_grid_stays_allocatable():
    from fplot._figure import _MAX_SIDE
    fig, _ = figure(*[plot(X, X) for _ in range(64)]).shape(8, 8).figure()
    w, h = fig.get_size_inches()
    assert w == pytest.approx(_MAX_SIDE) and h == pytest.approx(_MAX_SIDE)
    plt.close(fig)


def test_layout_keeps_stacked_subplots_from_colliding():
    # The promise of the default layout pass: a lower row's title does not land on top
    # of the row above it. The size here is deliberately tight for the grid -- matplotlib's
    # subplot gaps are a fixed FRACTION of the canvas, so this same figure overlaps by
    # ~50px with the pass removed, which is what makes this test worth having.
    f = figure(*[plot(X, X).title("a title").xlabel("an x label").ylabel("a y label")
                 for _ in range(6)]).shape(3, 2).size(6, 5)
    fig, _ = f.figure()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    for col in range(2):
        top = fig.axes[col].get_tightbbox(r)          # includes title, ticks and labels
        bottom = fig.axes[col + 2].get_tightbbox(r)   # the row directly underneath
        assert bottom.y1 <= top.y0, "stacked subplots overlap; the layout pass did not run"
    plt.close(fig)


def test_layout_swallows_matplotlibs_cannot_lay_out_warning():
    # A figure whose decorations cannot fit makes matplotlib warn and change nothing --
    # which is exactly the pre-layout behaviour, so there is nothing to report about a
    # default the caller never asked for. Built directly, because the sizes that provoke
    # this reliably are far outside what the fluent API would produce.
    from fplot._render import _layout
    fig, ax = plt.subplots(figsize=(1, 1))
    ax.set_title("T" * 10, fontsize=40)
    ax.set_xlabel("X" * 10, fontsize=40)
    ax.set_ylabel("Y" * 10, fontsize=40)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _layout(fig)
    assert not [w for w in caught if "Tight layout" in str(w.message)]

    # ...and matplotlib really would have warned here, so the assertion above has teeth.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fig.tight_layout()
    assert [w for w in caught if "Tight layout" in str(w.message)]
    plt.close(fig)


def test_figure_save_writes_a_file(tmp_path):
    out = figure(plot(X, X), plot(X, -X)).save(str(tmp_path / "grid.png"))
    assert (tmp_path / "grid.png").stat().st_size > 0
    assert out.endswith("grid.png")


def test_figure_animates_when_a_subplot_is_animated(tmp_path):
    f = (figure()
         .add(plot().vector(1.0, 0.0, grow=True).equal().xlim(-2, 2).ylim(-2, 2).animate(6, 12))
         .add(plot(X, X)))
    fig, anim = f.figure()
    assert anim is not None
    frames = [anim._func(i) for i in range(6)]
    assert all(frames)
    # Driving _func alone leaves _draw_was_started False, and matplotlib then warns from
    # __del__ -- surfacing in whichever test triggers the GC. Render it for real instead.
    assert "<script" in anim.to_jshtml(fps=12)
    plt.close(fig)


def test_figure_rejects_mismatched_animation_settings():
    f = (figure()
         .add(plot().vector(1.0, 0.0, grow=True).equal().animate(6, 12))
         .add(plot().vector(0.0, 1.0, grow=True).equal().animate(10, 24)))
    with pytest.raises(ValueError, match="same frames/fps/ease"):
        f.figure()


def test_add_rejects_a_non_plot():
    with pytest.raises(TypeError, match="expects a Plot"):
        Figure().add("not a plot")


def test_save_takes_savefig_dpi(tmp_path):
    from fplot import figure, plot
    out = tmp_path / "f.png"
    figure(plot([1.0, 2.0]), plot([2.0, 1.0])).save(str(out), dpi=50)
    assert out.stat().st_size > 0
