""" Core contract tests: immutability, array interop, label guards, terminals """
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")

import numpy as np
import pytest

ROOT = __import__("pathlib").Path(__file__).resolve().parents[2]

from fplot import plot
from fplot._spec import ease
from fplot._text import math_segments, resolve_usetex

jnp = pytest.importorskip("jax.numpy")


def test_chain_clones_and_does_not_mutate():
    base = plot([0, 1, 2], [0, 1, 4]).grid()
    var  = base.scatter([0, 1], [0, 1])
    assert len(base.spec.layers) == 1
    assert len(var.spec.layers)  == 2
    assert base.spec is not var.spec


def test_branching_from_a_partial_spec():
    base = plot().grid().equal()
    a = base.line([0, 1], [0, 1])
    b = base.line([0, 1], [1, 0])
    assert len(base.spec.layers) == 0
    assert len(a.spec.layers) == len(b.spec.layers) == 1


def test_jax_and_numpy_are_interchangeable():
    x = jnp.linspace(0.0, 1.0, 8)
    p = plot(x, jnp.sin(x)).scatter(np.linspace(0, 1, 8), np.zeros(8))
    for L in p.spec.layers:
        assert isinstance(L.x, np.ndarray)
        assert isinstance(L.y, np.ndarray)


def test_y_only_uses_index_as_x():
    p = plot(jnp.array([3.0, 1.0, 2.0]))
    assert np.allclose(p.spec.layers[0].x, [0, 1, 2])


def test_shape_mismatch_is_rejected_at_the_offending_link():
    with pytest.raises(ValueError, match="same shape"):
        plot([0, 1, 2], [0, 1])


def test_an_odd_dollar_is_plain_text_not_an_error():
    # matplotlib renders an unbalanced '$' verbatim, so a currency label is legal.
    assert math_segments("cost ($)") == []
    plot([0, 1]).xlabel("cost ($)")
    plot([0, 1]).ylabel("$/kg")
    plot([0, 1]).title("price in $ per unit")


def test_balanced_dollars_around_digits_warn_about_currency():
    # "from $5 to $10" is *valid* mathtext, so it typesets silently and wrongly.
    with pytest.warns(RuntimeWarning, match="typeset as math, not currency"):
        plot([0, 1]).xlabel("from $5 to $10")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot([0, 1]).xlabel(r"from \$5 to \$10")        # escaped is silent


def test_unsupported_commands_fail_at_the_offending_link_not_at_draw():
    # \tfrac parses as balanced math but is outside matplotlib's subset; natively it
    # raises during rendering, far from the call that introduced it.
    with pytest.raises(ValueError, match=r"not valid mathtext"):
        plot([0, 1]).title(r"$\tfrac{1}{2}$")
    with pytest.raises(ValueError, match=r"not valid mathtext"):
        plot([0, 1]).xlabel(r"$\notacommand$")
    plot([0, 1]).title(r"$\frac{1}{2}$")                # \frac is supported
    plot([0, 1]).xlabel(r"$\mathbb{R}^2$")              # so is \mathbb, on any fontset


def test_importing_fplot_does_not_import_matplotlib():
    import subprocess
    import sys
    out = subprocess.run(
        [sys.executable, "-c",
         "import sys, fplot; print('matplotlib' in sys.modules)"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert out.stdout.strip() == "False", out.stderr


def test_usetex_downgrades_with_a_warning_when_tex_is_absent():
    import shutil
    if shutil.which("latex") and shutil.which("dvipng"):
        pytest.skip("TeX is installed on this machine")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert resolve_usetex(True) is False
    assert any("falling back to mathtext" in str(x.message) for x in w)


def test_mathfont_rejects_unknown_fontset():
    with pytest.raises(ValueError, match="mathfont must be one of"):
        plot([0, 1]).mathfont("comic")


def test_animate_without_an_animatable_layer_is_an_error():
    with pytest.raises(ValueError, match="no layer in this spec is animatable"):
        plot([0, 1], [0, 1]).animate(10).figure()


def test_animate_validates_its_arguments():
    with pytest.raises(ValueError, match="frames >= 2"):
        plot([0, 1]).animate(1)
    with pytest.raises(ValueError, match="ease must be"):
        plot([0, 1]).animate(10, ease="bounce")


def test_ease_endpoints():
    assert ease(0.0, "smooth") == 0.0
    assert ease(1.0, "smooth") == 1.0
    assert ease(0.5, "linear") == 0.5


def test_save_and_notebook_reprs(tmp_path):
    x = jnp.linspace(0, 6.28, 64)
    p = (plot(x, jnp.sin(x), label=r"$\sin\theta$")
         .grid()
         .xlabel(r"$\theta$")
         .ylabel(r"$\sin\theta$")
         .title(r"$f(\theta)=\sin\theta$")
         .legend())
    out = p.save(str(tmp_path / "fig.png"))
    assert (tmp_path / "fig.png").stat().st_size > 0
    assert out.endswith("fig.png")
    assert p._repr_png_()[:4] == b"\x89PNG"
    assert p._repr_html_() is None                      # static spec -> no JS animation


def test_add_rejects_non_layers():
    with pytest.raises(TypeError, match="expects a Layer"):
        plot([0, 1]).add(object())
