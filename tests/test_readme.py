""" Every code path the README claims, run for real, so the docs cannot drift from the API """
from __future__ import annotations

import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import Arrow, Drawn, Figure, Layer, Vector, figure, plot, renders
from fplot import complexplane as cx
from fplot import transform as tf

jnp = pytest.importorskip("jax.numpy")

ROOT = Path(__file__).resolve().parents[2]

X = jnp.linspace(0.0, 2 * np.pi, 200)
Y = jnp.sin(X)
PX, PY = np.arange(7), np.zeros(7)

A = np.array([[2.0, 1.0], [0.0, 0.5]])
ROT90 = np.array([[0.0, -1.0], [1.0, 0.0]])


# -- quickstart --------------------------------------------------------------

def test_quickstart(tmp_path):
    plot(X, Y).grid().xlabel(r"$\theta$").title(r"$\sin\theta$").save(str(tmp_path / "q.png"))
    assert (tmp_path / "q.png").stat().st_size > 0


# -- the chain is immutable --------------------------------------------------

def test_immutable_chain_and_introspection(tmp_path):
    base = plot(X, Y, label=r"$f$").grid().xlabel(r"$t$")

    a = base.title("variant A").legend()
    b = base.scatter(PX, PY)

    assert len(base.spec.layers) == 1              # base is untouched
    assert len(b.spec.layers) == 2
    assert repr(base) == "<fplot.Plot [Line]>"
    assert base.spec.axes.xlabel == "$t$"

    a.save(str(tmp_path / "a.png"))
    b.save(str(tmp_path / "b.png"))


# -- jax and numpy are interchangeable ---------------------------------------

def test_jax_and_numpy_mix(tmp_path):
    plot(X, jnp.sin(X)).scatter(PX, PY).save(str(tmp_path / "mix.png"))


def test_y_only_uses_the_index_as_x():
    assert np.allclose(plot(jnp.array([3.0, 1.0, 2.0])).spec.layers[0].x, [0, 1, 2])


# -- data layers -------------------------------------------------------------

def test_data_layers_forward_arbitrary_kw(tmp_path):
    (plot()
     .line(X, Y, color="C0", lw=2, label=r"$f$")
     .scatter(PX, PY, s=30, zorder=3)              # a user zorder must not collide
     .text(1.0, 0.5, r"$x_0$", ha="center")
     .vline(0.0, ls="--", color="0.6")
     .hline(1.0, ls=":")
     .legend()
     .save(str(tmp_path / "layers.png")))


# -- histograms --------------------------------------------------------------

SAMPLES = np.linspace(0.0, 5.0, 200)
SAMPLES_B = SAMPLES + 1.0


def test_hist_readme_examples(tmp_path):
    plot().hist(SAMPLES, bins=30).xlabel(r"$x$").ylabel("count").save(str(tmp_path / "hist1.png"))
    plot().hist(SAMPLES, bins="auto").save(str(tmp_path / "hist2.png"))
    plot().hist(SAMPLES, bins=[0.0, 1.0, 2.0, 5.0]).save(str(tmp_path / "hist3.png"))

    pdf = np.exp(-SAMPLES)
    (plot()
     .hist(SAMPLES, bins=40, density=True, alpha=0.5, label="samples")
     .line(SAMPLES, pdf, lw=2, label=r"$p(x)$")
     .legend()
     .save(str(tmp_path / "hist4.png")))

    (plot()
     .hist(SAMPLES, alpha=0.5, label="a")
     .hist(SAMPLES_B, alpha=0.5, label="b")
     .legend()
     .save(str(tmp_path / "hist5.png")))


def test_hist_rejects_2d_and_non_finite_as_the_readme_claims():
    with pytest.raises(ValueError, match="one 1-D sample"):
        plot().hist(np.arange(12.0).reshape(3, 4))
    with pytest.raises(ValueError, match="non-finite"):
        plot().hist(np.array([1.0, np.nan]))


def test_hist_is_not_warped_by_an_active_transform():
    # The README's claim: like .heatmap(), a histogram is a summary, not a shape, so
    # .transform() leaves it alone -- the stored sample is exactly what went in.
    L = [x for x in plot().transform(A).hist(SAMPLES).spec.layers if type(x).__name__ == "Hist"][0]
    assert np.allclose(L.values, SAMPLES)


# -- heatmaps ----------------------------------------------------------------

M = np.arange(12.0).reshape(3, 4)


def test_heatmap_readme_examples(tmp_path):
    plot().heatmap(M, cmap="magma", cbar_label=r"$|z|$").title("a matrix").save(str(tmp_path / "h1.png"))
    plot().heatmap(M, annotate=".1f", colorbar=False).save(str(tmp_path / "h2.png"))
    plot().heatmap(M, extent=(0, 4, 0, 3), vmin=0, vmax=11).save(str(tmp_path / "h3.png"))
    # the matrix look, on purpose
    plot().heatmap(M, origin="upper").save(str(tmp_path / "h4.png"))
    xs = np.array([0.0, 1.0, 2.5, 6.0])
    ys = np.array([0.0, 0.5, 3.0])
    plot().heatmap(M, x=xs, y=ys, cbar_label=r"$z$", annotate=".0f").save(str(tmp_path / "h5.png"))


def test_heatmap_named_rows_and_columns(tmp_path):
    corr = np.corrcoef(np.random.default_rng(0).normal(size=(200, 4)), rowvar=False)
    names = [rf"$X_{{{i}}}$" for i in range(4)]
    fig, _ = (plot()
              .heatmap(corr, cmap="coolwarm", vmin=-1, vmax=1, cbar_label="correlation")
              .xticks(names, rotation=90).yticks(names)
              .title("Correlation matrix")
              .figure())
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == names
    plt.close(fig)

    # x= is coordinates, not names -- the README says so, and the error says where to go.
    with pytest.raises(ValueError, match=r"numeric cell-centre coordinates"):
        plot().heatmap(corr, x=names, y=names)


def test_heatmap_default_is_y_up(tmp_path):
    # The README's load-bearing claim: the default does NOT invert the y-axis.
    fig, _ = plot().heatmap(jnp.asarray(M)).figure()
    assert not fig.axes[0].yaxis_inverted()
    plt.close(fig)


def test_heatmap_places_cells_on_the_given_axes(tmp_path):
    xs = np.array([0.0, 1.0, 2.5, 6.0])
    ys = np.array([0.0, 0.5, 3.0])
    fig, _ = plot().heatmap(jnp.asarray(M), x=xs, y=ys, colorbar=False).figure()
    ax = fig.axes[0]
    assert ax.get_xlim() == pytest.approx((-0.5, 7.75))
    assert ax.get_ylim() == pytest.approx((-0.25, 4.25))
    plt.close(fig)


def test_heatmap_does_not_override_the_callers_aspect():
    fig, _ = plot().heatmap(M, colorbar=False).aspect(2.0).figure()
    assert fig.axes[0].get_aspect() == 2.0
    plt.close(fig)


def test_a_bad_annotate_format_fails_at_the_call():
    with pytest.raises(ValueError):
        plot().heatmap(M, annotate=".2q")


# -- arrows and vectors ------------------------------------------------------

def test_arrows_and_vectors_readme_example(tmp_path):
    (plot()
     .vector(2.0, 1.0, label=r"$v$")
     .vector(jnp.array([1.0, -1.5]), label=r"$w$", color="C3")
     .arrow((-1.0, -1.0), (1.0, 2.0), label="free")
     .arrow(0.0, 0.0, 2.0, 1.0, color="0.7", ls=":")
     .equal().xlim(-3, 3).ylim(-3, 3)
     .save(str(tmp_path / "arrows.png")))


def test_a_vector_is_an_arrow_pinned_to_the_origin():
    v = plot().vector(2.0, 1.0).spec.layers[0]
    assert isinstance(v, Vector) and isinstance(v, Arrow)
    assert (v.x0, v.y0) == (0.0, 0.0)


def test_both_arrow_endpoints_are_absolute_not_a_delta():
    # matplotlib's ax.arrow takes (x, y, dx, dy); this takes (x0, y0, x, y).
    a = plot().arrow(1.0, 1.0, 3.0, 2.0).spec.layers[0]
    assert (a.x, a.y) == (3.0, 2.0)          # the tip, not (1+3, 1+2)


def test_growing_vector_animates(tmp_path):
    out = (plot().vector(2.0, 1.0, grow=True, label=r"$v$")
           .equal().xlim(-3, 3).ylim(-3, 3)
           .animate(frames=6, fps=12)
           .save(str(tmp_path / "v.mp4")))
    assert Path(out).stat().st_size > 0


# -- subplots ------------------------------------------------------------

def test_subplots_readme_example(tmp_path):
    (figure()
     .add(plot(X, Y).title(r"$\sin$"))
     .add(plot(X, jnp.cos(X)).title(r"$\cos$"))
     .shape(1, 2)
     .size(10, 4)
     .save(str(tmp_path / "subplots.png")))


def test_figure_variadic_shorthand_matches_add():
    a = figure(plot(X, Y), plot(X, jnp.cos(X)))
    b = figure().add(plot(X, Y)).add(plot(X, jnp.cos(X)))
    assert repr(a) == repr(b)


def test_readme_shape_drops_wholly_empty_rows():
    p = [plot(X, Y) for _ in range(28)]
    assert figure(*p[:24]).shape(7, 4)._grid() == (6, 4)   # 24 fill 6 rows
    assert figure(*p[:23]).shape(7, 4)._grid() == (6, 4)   # 23 still need 6
    assert figure(*p).shape(7, 4)._grid() == (7, 4)        # 28 fill it exactly


def test_readme_show_fits_the_window_to_the_screen(monkeypatch):
    from fplot import _screen
    monkeypatch.setenv(_screen._ENV, "2560x1440")
    _screen._reset_cache()
    try:
        grabbed = {}
        monkeypatch.setattr(plt, "show", lambda *a, **k: grabbed.setdefault("f", plt.gcf()))
        figure(*[plot(X, Y) for _ in range(24)]).shape(7, 4).show()
        assert grabbed["f"].get_size_inches()[1] <= 1440 / 120     # fits the display
        plt.close(grabbed["f"])

        # ...while a lone plot, which already fits, is left exactly alone.
        grabbed.clear()
        plot(X, Y).show()
        assert grabbed["f"].get_size_inches() == pytest.approx((6.4, 4.8))
        plt.close(grabbed["f"])
    finally:
        _screen._reset_cache()


def test_readme_canvas_grows_with_the_grid_and_needs_no_pyplot():
    # The README's claim: no .size(), no matplotlib -- each cell gets the canvas a lone
    # Plot would get, capped at 30in a side.
    fig = figure().shape(7, 4)
    for i in range(23):
        fig = fig.add(plot().hist(np.linspace(0, 5, 50)).title(rf"$X_{{{i}}}$").grid())
    f, _ = fig.figure()
    # 23 plots into 4 columns fills 6 rows, so the 7th is dropped rather than drawn
    # blank -- the canvas is sized for the 6 rows that actually appear.
    assert f.get_size_inches() == pytest.approx((4 * 6.4, 6 * 4.8))
    plt.close(f)

    lone, _ = figure(plot(X, Y)).figure()
    assert lone.get_size_inches() == pytest.approx((6.4, 4.8))     # 1x1 is unchanged
    plt.close(lone)


def test_animated_subplots_share_one_funcanimation(tmp_path):
    out = (figure()
           .add(plot().transform(ROT90).animate(6, 12))
           .add(plot().transform(-ROT90).animate(6, 12))
           .shape(1, 2)
           .save(str(tmp_path / "both.mp4")))
    assert Path(out).stat().st_size > 0


# -- axes and theme ----------------------------------------------------------

def test_axes_and_theme(tmp_path):
    (plot(X, jnp.abs(Y) + 0.01)
     .labels(x=r"$t$", y=r"$v(t)$", title=r"$v = \frac{dx}{dt}$")
     .xlim(0, 6).ylim(0.01, 1)
     .grid(alpha=0.3)
     .logy()
     .equal()
     .math_axes()
     .size(8, 5).dpi(150)
     .mathfont("stix")
     .style("seaborn-v0_8")
     .save(str(tmp_path / "theme.png")))


# -- math labels -------------------------------------------------------------

def test_supported_commands_pass_unsupported_fail_here():
    plot(X, Y).title(r"$\frac{1}{2}$")
    with pytest.raises(ValueError, match="not valid mathtext"):
        plot(X, Y).title(r"$\tfrac{1}{2}$")


def test_begin_environments_are_not_in_the_subset():
    # Mathtext is a subset of TeX; \begin{pmatrix} does not exist in it.
    with pytest.raises(ValueError, match="not valid mathtext"):
        plot(X, Y).title(r"$A = \begin{pmatrix}2 & 1\\0 & 1\end{pmatrix}$")
    # The documented alternatives do work.
    plot(X, Y).title(r"$\left[\substack{2 & 1\\0 & \frac{1}{2}}\right]$")
    plot(X, Y).title(r"$\mathrm{diag}(2, \frac{1}{2})$")
    plot(X, Y).title(r"$\binom{2}{1}$")


def test_currency_rules():
    plot(X, Y).xlabel("cost ($)")                       # unbalanced -> literal, silent
    with pytest.warns(RuntimeWarning, match="not currency"):
        plot(X, Y).xlabel("from $5 to $10")             # balanced digits -> warns
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot(X, Y).xlabel(r"from \$5 to \$10")          # escaped -> silent


def test_usetex_probes_and_falls_back(tmp_path):
    import shutil
    if shutil.which("latex") and shutil.which("dvipng"):
        pytest.skip("TeX is installed on this machine")
    with pytest.warns(RuntimeWarning, match="falling back to mathtext"):
        plot(X, Y).usetex().save(str(tmp_path / "utex.pdf"))


# -- linear transformations --------------------------------------------------

def test_transform_static(tmp_path):
    (plot()
     .transform(A, det=True, eigen=True)
     .xlim(-4, 4).ylim(-4, 4)
     .title(r"$A = \left[\substack{2 & 1\\0 & \frac{1}{2}}\right]$")
     .save(str(tmp_path / "tf.png")))


def test_transform_animation_writes_mp4(tmp_path):
    out = (plot()
           .transform(ROT90)
           .xlim(-3, 3).ylim(-3, 3)
           .animate(frames=8, fps=12)
           .save(str(tmp_path / "rotate.mp4")))
    assert Path(out).stat().st_size > 0


def test_entrywise_mode_is_available(tmp_path):
    plot().transform(-np.eye(2), mode="entrywise").animate(8, 12).save(str(tmp_path / "e.mp4"))


def test_layers_after_transform_are_pushed_through_it(tmp_path):
    (plot()
     .transform(A, det=False)
     .vector(1.0, 0.0, label=r"$v$")
     .unit_circle()
     .equal().save(str(tmp_path / "tf_layers.png")))


def test_transform_low_level_surface(tmp_path):
    U, P = tf.polar(A)
    assert np.allclose(U @ P, A)

    M = tf.interpolator(A, "polar")
    assert np.allclose(M(0.0), np.eye(2))
    assert np.allclose(M(1.0), A)

    assert tf.eigen_rays(A) is not None
    assert tf.eigen_rays(ROT90) is None             # complex spectrum -> no invariant ray
    assert tf.is_singular(np.array([[1.0, 2.0], [2.0, 4.0]]))
    tf.rot(np.pi / 3)

    plot().add(tf.grid(A)).add(tf.basis(A)).equal().save(str(tmp_path / "manual.png"))


# -- the complex plane -------------------------------------------------------

def test_argand_roots_and_phasor(tmp_path):
    (plot()
     .argand(extent=2.0, ticks=0.5)
     .unit_circle(6, labels="exp")
     .phasor(1 + 1j, arc=True, label=r"$z$")
     .title("sixth roots of unity")
     .save(str(tmp_path / "argand.png")))


def test_spinning_phasor(tmp_path):
    (plot().argand(extent=1.5).unit_circle().phasor(1 + 0j, spin=1.0)
     .animate(8, 12).save(str(tmp_path / "spin.gif")))


def test_domain_colour(tmp_path):
    (plot().domain_color(lambda z: (z ** 3 - 1) / z, re=(-2, 2), im=(-2, 2), res=200)
     .title(r"$\frac{z^3-1}{z}$").save(str(tmp_path / "dc.png")))


def test_complexplane_low_level_surface():
    z = np.array([0.0 + 0j, 1 + 0j, np.inf + 0j, np.nan + 0j])
    rgb = cx.complex_srgb(z)
    assert rgb.shape == (4, 3)
    assert np.all((rgb >= 0.0) & (rgb <= 1.0))

    cx.oklab_to_srgb(0.5, 0.0, 0.0)
    assert cx.domain_rgb(lambda w: w, (-2, 2), (-2, 2), 64).shape == (64, 64, 3)
    assert cx.roots_of_unity(5).shape == (5,)


# -- terminals ---------------------------------------------------------------

def test_terminals_and_notebook_reprs(tmp_path):
    p = plot(X, Y).grid().title(r"$\sin\theta$")
    p.save(str(tmp_path / "term.png"), dpi=200)

    fig, anim = p.figure()
    assert anim is None
    plt.close(fig)

    assert p._repr_png_()[:4] == b"\x89PNG"
    assert p._repr_html_() is None                  # static -> no JS animation

    q = plot().transform(ROT90).animate(6, 12)
    assert q._repr_png_() is None                   # animated -> no still
    assert "<script" in q._repr_html_()


# -- extending it ------------------------------------------------------------

def test_a_third_party_layer_registers_and_animates(tmp_path):
    @dataclass(frozen=True, eq=False)
    class Ring(Layer):
        r  : float = 1.0
        kw : dict  = field(default_factory=dict)

    @renders(Ring)
    def _draw_ring(ax, L):
        c = plt.Circle((0, 0), L.r, fill=False, zorder=L.z, **L.kw)
        ax.add_patch(c)
        return Drawn(artists=(c,), update=lambda t: c.set_radius(L.r * t))

    plot().add(Ring(r=2.0)).equal().save(str(tmp_path / "ring.png"))
    plot().add(Ring(r=2.0)).equal().animate(6, 12).save(str(tmp_path / "ring.gif"))
    assert Ring(r=1.0) != Ring(r=1.0)               # eq=False -> identity semantics


# -- notes -------------------------------------------------------------------

def test_importing_fplot_does_not_import_matplotlib():
    out = subprocess.run(
        [sys.executable, "-c", "import sys, fplot; print('matplotlib' in sys.modules)"],
        capture_output=True, text=True, cwd=str(ROOT))
    assert out.stdout.strip() == "False", out.stdout + out.stderr
