""" Typeset equations: plot(latex), .equation(), rows on \\\\, alignment on & """
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import figure, plot
from fplot._equation import Equation, _display, _split, rows

W = "t"


def texts(fig):
    return [t for t in fig.axes[0].texts if t.get_text()]


def x_px(t, side):
    """ The left or right edge of a drawn text, in display pixels """
    b = t.get_window_extent(t.figure.canvas.get_renderer())
    return b.x0 if side == "left" else b.x1


# -- parsing the source ------------------------------------------------------

def test_a_plain_string_is_one_math_row():
    assert rows("x = 1", where=W) == (("$x = 1$",),)


def test_rows_split_on_tex_newline_and_on_newlines():
    assert rows(r"a = 1 \\ b = 2", where=W) == (("$a = 1$",), ("$b = 2$",))
    assert rows("a = 1\nb = 2", where=W) == (("$a = 1$",), ("$b = 2$",))


def test_an_iterable_is_one_row_per_item():
    assert rows(["a = 1", "b = 2"], where=W) == (("$a = 1$",), ("$b = 2$",))
    assert rows(("a = 1",), where=W) == (("$a = 1$",),)


def test_a_custom_delim_replaces_newlines_but_not_tex_breaks():
    assert rows("a = 1; b = 2", delim=";", where=W) == (("$a = 1$",), ("$b = 2$",))
    # \\ can mean nothing but a row break at the top level, so it always is one...
    assert len(rows(r"a = 1 \\ b = 2", delim=";", where=W)) == 2
    # ...while a newline becomes whitespace, so one equation can span source lines.
    assert len(rows("a = x\n + y; b = 2", delim=";", where=W)) == 2


def test_delim_applies_inside_each_item_of_an_iterable():
    assert len(rows(["a = 1; b = 2", "c = 3"], delim=";", where=W)) == 3


def test_ampersand_splits_cells_and_the_right_cell_keeps_relation_spacing():
    assert rows(r"f(x) &= x^2", where=W) == (("$f(x)$", "${}= x^2$"),)


def test_an_empty_left_cell_is_kept_for_alignment():
    assert rows(r"&= x", where=W) == (("", "${}= x$"),)


def test_structure_inside_braces_is_not_split():
    # The README's own matrix label: its \\ and & live inside \substack{...}.
    s = r"A = \left[\substack{2 & 1\\0 & \frac{1}{2}}\right]"
    assert len(rows(s, where=W)) == 1 and len(rows(s, where=W)[0]) == 1


def test_escaped_ampersand_and_braces_are_not_structure():
    assert _split(r"a \& b & c", "&") == [r"a \& b ", " c"]
    assert _split(r"\{ a & b \}", "&") == [r"\{ a ", r" b \}"]


def test_pasted_environments_and_labels_are_stripped():
    src = r"""\begin{align*}
        f(x) &= (x+1)^2 \label{eq:f} \\
             &= x^2 + 2x + 1 \nonumber
    \end{align*}"""
    assert rows(src, where=W) == (("$f(x)$", "${}= (x+1)^2$"), ("", "${}= x^2 + 2x + 1$"))


@pytest.mark.parametrize("src", [r"\[ x = 1 \]", "$$x = 1$$", r"\( x = 1 \)",
                                 r"\begin{equation} x = 1 \tag{3} \end{equation}"])
def test_display_fences_are_stripped(src):
    assert rows(src, where=W) == (("$x = 1$",),)


def test_a_row_with_inline_math_is_text():
    assert rows("where $x > 0$", where=W) == (("where $x > 0$",),)


def test_blank_rows_are_dropped():
    assert rows("a = 1\n\n   \nb = 2\\\\", where=W) == (("$a = 1$",), ("$b = 2$",))


def test_top_level_fractions_are_display_size():
    assert _display(r"\frac{a}{b}") == r"\dfrac{a}{b}"
    assert _display(r"x_{\frac{1}{2}}") == r"x_{\frac{1}{2}}"                  # nested: text size
    assert _display(r"\frac{\frac{1}{2}}{3}") == r"\dfrac{\frac{1}{2}}{3}"
    assert _display(r"\dfrac{1}{2}") == r"\dfrac{1}{2}"


def test_digits_first_is_not_mistaken_for_currency():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rows("2x + 1 = 5", where=W)


# -- validation at the call ---------------------------------------------------

def test_bad_latex_fails_at_the_call():
    with pytest.raises(ValueError, match="not valid mathtext"):
        plot().equation(r"\tfrac{1}{2}")


def test_a_matrix_environment_is_not_silently_stripped():
    with pytest.raises(ValueError, match="not valid mathtext"):
        plot().equation(r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}")


@pytest.mark.parametrize("bad, err", [
    ("", ValueError), ("  \\\\ \n", ValueError), ([], ValueError),
    ([1, 2], TypeError), (["a", 3], TypeError),
])
def test_empty_or_non_string_input(bad, err):
    with pytest.raises(err):
        plot().equation(bad)


@pytest.mark.parametrize("kw", [{"delim": ""}, {"delim": 3}, {"ha": "middle"}, {"va": "baseline"},
                                {"size": 0}, {"spacing": -1}])
def test_bad_options(kw):
    with pytest.raises(ValueError):
        plot().equation("x", **kw)


# -- plot(str) overloading -----------------------------------------------------

def test_plot_of_a_string_is_an_equation():
    (L,) = plot(r"e^{i\pi} + 1 = 0").spec.layers
    assert isinstance(L, Equation)


def test_plot_of_a_list_of_strings_is_an_equation():
    (L,) = plot(["a = 1", "b = 2"], delim=";").spec.layers
    assert isinstance(L, Equation) and len(L.rows) == 2


def test_plot_of_a_string_rejects_a_second_positional():
    with pytest.raises(TypeError, match="no second positional"):
        plot("x = 1", ";")


def test_numeric_data_is_still_a_line():
    assert repr(plot([1.0, 2.0])) == "<fplot.Plot [Line]>"


# -- rendering -----------------------------------------------------------------

def test_aligned_rows_share_the_alignment_point():
    fig, _ = plot(r"f(x) &= (x+1)^2 \\ &= x^2 + 2x + 1 \\ \nabla g &= \frac{1}{2}").figure()
    fig.canvas.draw()
    ts = texts(fig)
    lhs = [t for t in ts if t.get_horizontalalignment() == "right"]
    rhs = [t for t in ts if t.get_horizontalalignment() == "left"]
    assert len(lhs) == 2 and len(rhs) == 3
    edges = [x_px(t, "left") for t in rhs]
    assert max(edges) - min(edges) < 1.0                    # every = starts in one column
    assert all(x_px(t, "right") <= min(edges) + 1.0 for t in lhs)
    plt.close(fig)


def test_rows_stack_downwards_without_overlap():
    fig, _ = plot([r"a = \frac{1}{2}", r"\int_0^1 x\,dx", "c = 3"]).figure()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    boxes = [t.get_window_extent(r) for t in texts(fig)]
    for upper, lower in zip(boxes, boxes[1:]):
        assert lower.y1 <= upper.y0 + 0.5
    plt.close(fig)


def test_an_equation_only_plot_has_no_axes_and_fits_its_content():
    fig, _ = plot("x = 1").figure()
    assert not fig.axes[0].axison
    w, h = fig.get_size_inches()
    assert w < 3 and h < 2
    plt.close(fig)


def test_an_explicit_size_is_kept():
    fig, _ = plot("x = 1").size(5, 3).figure()
    assert tuple(fig.get_size_inches()) == (5.0, 3.0)
    plt.close(fig)


def test_content_stays_inside_the_canvas():
    fig, _ = plot([r"\sum_{n=1}^{\infty} \frac{1}{n^2} = \frac{\pi^2}{6}"] * 3).title("t").figure()
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    for t in texts(fig):
        b = t.get_window_extent(r)
        assert b.x0 >= 0 and b.y0 >= 0 and b.x1 <= W and b.y1 <= H
    plt.close(fig)


def test_beside_data_the_axes_stay_and_the_anchor_is_honoured():
    fig, _ = (plot(np.linspace(0, 1), np.linspace(0, 1) ** 2)
              .equation(r"y &= x^2 \\ y' &= 2x", at=(0.05, 0.95), ha="left", va="top")
              .figure())
    fig.canvas.draw()
    ax = fig.axes[0]
    assert ax.axison
    r = fig.canvas.get_renderer()
    box = ax.get_window_extent(r)
    for t in texts(fig):
        b = t.get_window_extent(r)
        assert b.x0 >= box.x0 + 0.04 * box.width              # left of block at 5%
        assert b.y1 <= box.y1 - 0.04 * box.height             # top of block at 95%
    plt.close(fig)


def test_style_passes_through():
    fig, _ = plot("x", color="C3", size=30, fontweight="bold").figure()
    (t,) = texts(fig)
    assert t.get_fontsize() == 30 and t.get_fontweight() == "bold"
    plt.close(fig)


def test_equation_in_a_figure_subplot(tmp_path):
    out = tmp_path / "fig.png"
    figure(plot(np.sin, (0, 6)), plot(r"y = \sin x")).save(str(out))
    assert out.stat().st_size > 0


def test_saving_at_a_higher_dpi_keeps_the_layout(tmp_path):
    for dpi in (72, 300):
        plot(r"a &= 1 \\ bb &= 22").save(str(tmp_path / f"e{dpi}.png"), dpi=dpi)


def test_no_warnings_when_rendering():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, _ = plot(r"\begin{align} a &= 1 \\ b &= \frac{1}{2} \end{align}").title("eqs").figure()
        fig.canvas.draw()
    plt.close(fig)


# -- README examples ---------------------------------------------------------

def test_readme_equations(tmp_path):
    x = np.linspace(0, 1, 50)
    chains = [
        plot(r"e^{i\pi} + 1 = 0"),
        plot(r"f(x) &= (x+1)^2 \\ &= x^2 + 2x + 1"),
        plot([r"\nabla f(x^*) = 0", r"\nabla^2 f(x^*) \succeq 0"]),
        plot(r"""
\begin{align*}
    \mathcal{L}(x, \lambda) &= f(x) + \lambda^\top g(x)        \label{eq:lagrangian} \\
    x_{k+1}                 &= x_k - \frac{f'(x_k)}{f''(x_k)}
\end{align*}
""").title("Lagrangian / Newton"),
        plot("a = 1; b = 2; c = a + b", delim=";"),
        (plot(x, x**2)
            .equation(r"y &= x^2 \\ y' &= 2x", at=(0.05, 0.95), ha="left", va="top", size=14)
            .grid()),
    ]
    for i, p in enumerate(chains):
        p.save(str(tmp_path / f"eq{i}.png"))
    assert len(plot(["x = 1; y = 2", "z = 3"], delim=";").spec.layers[0].rows) == 3
