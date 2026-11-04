""" 3-D surfaces with a mesh, and the 3-D forms of line / scatter / text """
from __future__ import annotations

import warnings

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import _sample, figure, plot
from fplot._surface import MESH_LINES, Surface, mesh_index

D = ((-2.0, 2.0), (-1.0, 3.0))
bowl = lambda x, y: x**2 + y**2


def _layer(p) -> Surface:
    (L,) = [L for L in p.spec.layers if isinstance(L, Surface)]
    return L


def _render(p):
    """ Build, draw once with every warning an error, and hand back (fig, ax) """
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig, _ = p.figure()
        fig.canvas.draw()
    return fig, fig.axes[0]


def _coll(ax):
    (pc,) = [c for c in ax.collections if hasattr(c, "_fplot_nf")]
    return pc


# -- inputs ------------------------------------------------------------------

def test_surface_from_a_function_samples_the_default_grid():
    L = _layer(plot().surface(bowl, D))
    assert L.Z.shape == (_sample.RES_SURFACE, _sample.RES_SURFACE) == (61, 61)
    assert L.X.shape == L.Y.shape == L.Z.shape          # 1-D axes are meshgridded
    assert L.X[0, 0] == -2.0 and L.Y[-1, 0] == 3.0
    assert np.allclose(L.Z, L.X**2 + L.Y**2)
    assert L.projection() == "3d"


def test_surface_from_data_uses_index_coordinates():
    Z = np.arange(12.0).reshape(3, 4)
    L = _layer(plot().surface(Z))
    assert L.X[0].tolist() == [0, 1, 2, 3] and L.Y[:, 0].tolist() == [0, 1, 2]
    fig, ax = _render(plot().surface(Z))
    assert ax.name == "3d"
    plt.close(fig)


def test_surface_from_data_on_1d_axes():
    xs, ys = np.linspace(0, 1, 5), np.linspace(0, 2, 4)
    L = _layer(plot().surface(np.ones((4, 5)), x=xs, y=ys))
    assert L.X.shape == (4, 5) and L.Y[:, 0].tolist() == ys.tolist()


def test_surface_on_a_curvilinear_grid_draws_a_sphere():
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 41), np.linspace(0, np.pi, 21))
    p = plot().surface(np.cos(v), x=np.cos(u) * np.sin(v), y=np.sin(u) * np.sin(v)).equal()
    fig, ax = _render(p)
    for lo, hi in (ax.get_xlim(), ax.get_ylim(), ax.get_zlim()):
        assert lo == pytest.approx(-hi) and 1 <= hi < 1.2     # the unit sphere, plus margin
    plt.close(fig)


def test_sphere_shading_does_not_depend_on_the_parametrisation_direction():
    from fplot._surface import _faces, _normals
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 41), np.linspace(0, np.pi, 21))
    P = np.stack([np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v)], axis=-1)
    for G in (P, P[::-1]):                              # flipped rows flip the raw normals
        F = _faces(G).reshape(-1, 4, 3)
        N = _normals(F)
        c = F.mean(axis=1)
        assert ((N * c).sum(axis=1) >= -1e-9).all()     # every normal points outward


def test_graph_normals_point_up_even_on_descending_axes():
    from fplot._surface import _faces, _normals
    x = np.linspace(2, -2, 9)                           # descending flips the cross product
    X, Y = np.meshgrid(x, np.linspace(-1, 1, 7))
    F = _faces(np.stack([X, Y, X * Y], axis=-1)).reshape(-1, 4, 3)
    assert (_normals(F)[:, 2] > 0).all()


def test_surface_of_a_point_form_objective():
    L = _layer(plot().surface(lambda v: v[0] ** 2 + v[1] ** 2, D, res=11))
    assert np.allclose(L.Z, L.X**2 + L.Y**2)


def test_surface_of_a_jax_function():
    jnp = pytest.importorskip("jax.numpy")
    L = _layer(plot().surface(lambda x, y: jnp.sin(x) * jnp.cos(y), D, res=15))
    assert np.allclose(L.Z, np.sin(L.X) * np.cos(L.Y), atol=1e-6)
    Q = jnp.array([[2.0, 0.5], [0.5, 1.0]])
    L = _layer(plot().surface(lambda v: v @ Q @ v, D, res=9))
    assert L.Z[0, 0] == pytest.approx(2 * 4 + 2 * 0.5 * (-2) * (-1) + 1)


def test_fn_kind_surface_routes_here_and_plot_f_is_still_a_heatmap():
    assert isinstance(plot().fn(bowl, D, kind="surface").spec.layers[0], Surface)
    from fplot import Heatmap
    assert isinstance(plot(bowl, D).spec.layers[0], Heatmap)
    fig, ax = _render(plot(bowl, D))
    assert ax.name == "rectilinear"
    plt.close(fig)


# -- mesh ----------------------------------------------------------------------

def test_mesh_index_spreads_lines_evenly_and_keeps_both_edges():
    idx = mesh_index(60, 16)
    assert len(idx) == 16 and idx[0] == 0 and idx[-1] == 59
    assert set(np.diff(idx)) <= {3, 4}
    assert mesh_index(61, 16).tolist() == list(range(0, 61, 4))
    assert mesh_index(5, 16).tolist() == [0, 1, 2, 3, 4]     # small grid: every line


def _n_segments(p) -> int:
    fig, ax = _render(p)
    pc = _coll(ax)
    n = len(pc._faces) - pc._fplot_nf
    plt.close(fig)
    return n


def test_mesh_default_count_and_explicit_count():
    assert _layer(plot().surface(bowl, D)).mesh == MESH_LINES
    # k lines across, each cut into (n-1) segments between neighbouring samples
    assert _n_segments(plot().surface(bowl, D, res=21, mesh=5)) == 2 * 5 * 20
    assert _n_segments(plot().surface(bowl, D, res=21, mesh=False)) == 0
    assert _n_segments(plot().surface(bowl, D, res=21)) == 2 * MESH_LINES * 20


def test_mesh_count_does_not_grow_with_res():
    assert _layer(plot().surface(bowl, D, res=200)).mesh == MESH_LINES


def test_mesh_segments_are_drawn_just_in_front_of_their_faces():
    # The point of one shared collection: a segment must sort after every face it
    # touches (so no neighbour paints over it) -- and still behind nearer faces.
    fig, ax = _render(plot().surface(bowl, D, res=21, mesh=5))
    pc = _coll(ax)
    nf = pc._fplot_nf
    pzs = np.random.default_rng(0).random((len(pc._faces), 4))
    key = pc._zsortfunc(pzs)
    face = key[:nf]
    for s, t in zip(key[nf:], pc._fplot_touch):
        near = face[t[t >= 0]].min()
        assert s < near                                  # drawn after (larger key = first)
        assert s == np.nextafter(near, -np.inf)
    plt.close(fig)


def test_wireframe_draws_only_the_mesh_coloured_by_height():
    fig, ax = _render(plot().surface(bowl, D, res=21, wireframe=True))
    pc = _coll(ax)
    assert pc._fplot_nf == 0
    assert np.all(pc._facecolor3d[:, 3] == 0)
    ec = pc._edgecolor3d
    assert len(np.unique(ec.round(3), axis=0)) > 5      # the cmap moved onto the lines
    plt.close(fig)


def test_solid_colour_instead_of_a_colormap():
    fig, ax = _render(plot().surface(bowl, D, res=11, color="C3", shade=False, mesh=False))
    pc = _coll(ax)
    assert np.allclose(pc._facecolor3d, matplotlib.colors.to_rgba("C3"))
    plt.close(fig)


def test_cmap_and_vmin_vmax_set_the_face_colours():
    p = plot().surface(bowl, D, res=11, cmap="magma", vmin=0, vmax=100, shade=False, mesh=False)
    fig, ax = _render(p)
    fc = _coll(ax)._facecolor3d
    assert np.allclose(fc.max(axis=0)[:3], matplotlib.colormaps["magma"](0.13)[:3], atol=0.1)
    plt.close(fig)


def test_alpha_makes_faces_translucent():
    fig, ax = _render(plot().surface(bowl, D, res=11, alpha=0.4))
    pc = _coll(ax)
    assert np.allclose(pc._facecolor3d[: pc._fplot_nf, 3], 0.4)
    plt.close(fig)


def test_mesh_color_and_width():
    fig, ax = _render(plot().surface(bowl, D, res=11, mesh=3, mesh_color="w", mesh_lw=1.5))
    pc = _coll(ax)
    assert np.allclose(pc._edgecolor3d[pc._fplot_nf:], (1, 1, 1, 1))
    assert pc.get_linewidth()[0] == 1.5
    plt.close(fig)


# -- colorbar, legend, nan ------------------------------------------------------

def test_colorbar_gets_its_own_axes_with_a_label():
    fig, ax = _render(plot().surface(bowl, D, colorbar=True, cbar_label=r"$f$"))
    assert len(fig.axes) == 2
    assert fig.axes[1].get_ylabel() == r"$f$"
    plt.close(fig)


def test_label_produces_a_legend_entry():
    p = (plot().surface(bowl, D, label=r"$f$")
               .line([0, 1], [0, 1], [0, 2], label="path").legend())
    fig, ax = _render(p)
    leg = ax.get_legend()
    assert [t.get_text() for t in leg.get_texts()] == [r"$f$", "path"]
    swatch = leg.legend_handles[0]
    assert swatch.get_facecolor()[:3] == pytest.approx(matplotlib.colormaps["viridis"](0.6)[:3])
    plt.close(fig)


def test_nan_holes_render_without_warnings():
    f = lambda x, y: np.log(x**2 + y**2)                 # -inf at the origin
    p = plot().surface(f, ((-1, 1), (-1, 1)), res=21, colorbar=True)
    assert np.isnan(_layer(p).Z).sum() == 1
    fig, ax = _render(p)
    assert _coll(ax)._fplot_nf == 20 * 20 - 4           # the four faces at the pole go
    plt.close(fig)


def test_autoscale_fits_the_data_not_the_unit_box():
    fig, ax = _render(plot().surface(lambda x, y: 10 + x * y, ((2, 3), (2, 3))))
    assert ax.get_xlim()[0] > 1.9 and ax.get_zlim()[0] > 13
    plt.close(fig)


def test_outside_the_domain_as_nan():
    disc = lambda x, y: np.where(x**2 + y**2 <= 1, np.sqrt(np.clip(1 - x**2 - y**2, 0, None)), np.nan)
    fig, ax = _render(plot().surface(disc, ((-1.5, 1.5), (-1.5, 1.5))))
    assert ax.get_xlim()[0] > -1.2                      # autoscale saw only the finite part
    plt.close(fig)


def test_all_nan_surface_still_renders():
    fig, ax = _render(plot().surface(np.full((3, 3), np.nan)))
    plt.close(fig)


# -- 3-D line / scatter / text ------------------------------------------------------

def test_3d_line_scatter_text_draw_on_3d_axes():
    t = np.linspace(0, 4 * np.pi, 50)
    p = (plot().line(np.cos(t), np.sin(t), t, color="r")
               .scatter(np.cos(t), np.sin(t), t, s=5)
               .text(0, 0, r"$\gamma$", z=6))
    fig, ax = _render(p)
    assert ax.name == "3d"
    (ln,) = ax.lines
    xs, ys, zs = ln.get_data_3d()
    assert np.allclose(zs, t)
    assert np.allclose(ax.collections[0]._offsets3d[2], t)
    (txt,) = ax.texts
    assert txt.get_text() == r"$\gamma$" and txt.get_position_3d()[2] == 6
    plt.close(fig)


def test_2d_line_scatter_text_unchanged():
    fig, ax = _render(plot([0, 1], [1, 2]).scatter([0], [1]).text(0, 1, "a"))
    assert ax.name == "rectilinear"
    assert ax.lines[0].get_xydata().tolist() == [[0, 1], [1, 2]]
    plt.close(fig)


def test_path_is_drawn_on_top_of_the_surface():
    xs = np.linspace(-1, 1, 10)
    p = plot().surface(bowl, D).line(xs, xs, bowl(xs, xs), color="r")
    fig, ax = _render(p)
    # matplotlib's own depth sort ranks whole artists and would bury the path; fplot
    # draws 3-D layers in layer order instead, the same rule as in 2-D.
    assert ax.computed_zorder is False
    order = sorted(ax.get_children(), key=lambda a: a.get_zorder())
    assert order.index(ax.lines[0]) > order.index(_coll(ax))
    plt.close(fig)


# -- axes settings ----------------------------------------------------------------

def test_zlabel_zlim_view_are_applied():
    p = (plot().surface(bowl, D).labels(x="$x$", y="$y$", z="$f$")
               .zlim(0, 5).view(45, 30).title("bowl").grid().size(5, 4))
    fig, ax = _render(p)
    assert ax.get_zlabel() == "$f$" and ax.get_xlabel() == "$x$"
    assert ax.get_zlim() == pytest.approx((0, 5))
    assert (ax.elev, ax.azim) == (45, 30)
    assert ax.get_title() == "bowl"
    assert tuple(fig.get_size_inches()) == (5, 4)
    plt.close(fig)


def test_equal_aspect_on_3d():
    fig, ax = _render(plot().surface(bowl, D).equal())
    assert ax.get_aspect() == "equal"
    plt.close(fig)


def test_zlim_clips_the_surface_cleanly_at_the_box():
    fig, ax = _render(plot().surface(bowl, D, res=11, mesh=3).zlim(0, 2))
    pc = _coll(ax)
    shown = (pc._facecolor3d[:, 3] > 0) | (pc._edgecolor3d[:, 3] > 0)
    z = np.ma.masked_array(pc._faces[..., 2], pc._invalid_vertices
                           if np.ndim(pc._invalid_vertices) else False)
    assert z[shown].max() <= 2 + 1e-9                    # nothing visible pokes out
    assert (~shown).any()                                # some faces wholly outside
    # Crossing faces are cut AT the limit -- matplotlib's axlim_clip would just drop
    # their outlying vertices and leave spikes.
    assert np.isclose(z[shown], 2).any()
    plt.close(fig)


def test_clip_polygon():
    from fplot._surface import _clip_polygon
    sq = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 2], [0, 2, 2]], dtype=float)
    lo, hi = np.array([-5, -5, -5.0]), np.array([5, 5, 1.0])
    P = _clip_polygon(sq, lo, hi)
    assert P[:, 2].max() == pytest.approx(1) and P[:, 1].max() == pytest.approx(1)
    assert _clip_polygon(sq + 10, lo, hi) is None
    seg = np.array([[0, 0, 0], [0, 0, 4], [0, 0, 4], [0, 0, 0]], dtype=float)
    assert _clip_polygon(seg, lo, hi)[:, 2].max() == pytest.approx(1)


def test_nothing_is_hidden_under_autoscaled_limits():
    fig, ax = _render(plot().surface(bowl, D, res=11))
    pc = _coll(ax)
    assert (pc._facecolor3d[: pc._fplot_nf, 3] > 0).all()
    plt.close(fig)


def test_mixing_2d_and_3d_layers_raises():
    with pytest.raises(ValueError, match="only draw"):
        plot().surface(bowl, D).line([0, 1], [0, 1]).figure()
    with pytest.raises(ValueError, match="only applies to a 3-D plot"):
        plot([0, 1], [0, 1]).zlim(0, 1).figure()


def test_figure_mixes_a_3d_surface_with_a_2d_heatmap():
    g = lambda x, y: np.sin(x) * np.cos(y)
    fig, _ = (figure(plot().surface(g, D, colorbar=True).title("surface"),
                     plot().heatmap(g, D).title("heatmap"))
              .figure())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig.canvas.draw()
    names = [a.name for a in fig.axes]
    assert names.count("3d") == 1 and names.count("rectilinear") == 3   # + 2 colorbars
    plt.close(fig)


def test_save_png(tmp_path):
    out = plot().surface(bowl, D).save(str(tmp_path / "s.png"))
    assert (tmp_path / "s.png").stat().st_size > 1000 and out.endswith("s.png")


def test_animating_a_static_surface_raises():
    with pytest.raises(ValueError, match="no layer in this spec is animatable"):
        plot().surface(bowl, D).animate(5).figure()


def test_grow_animates_the_surface_up_from_flat():
    fig, anim = plot().surface(bowl, ((-1, 1), (-1, 1)), res=11, grow=True).animate(4).figure()
    pc = _coll(fig.axes[0])
    anim._func(0)
    assert np.allclose(pc._faces[..., 2], 0)            # flat on z = 0, inside the range
    anim._func(3)
    assert pc._faces[..., 2].max() == pytest.approx(2.0)
    # Render for real: driving _func alone makes matplotlib warn from __del__ later.
    assert "<script" in anim.to_jshtml(fps=4)
    plt.close(fig)
    # A range that excludes 0 rises from its nearer end instead of from outside the box.
    fig, anim = plot().surface(lambda x, y: 10 + x * y, D, res=11, grow=True).animate(4).figure()
    pc = _coll(fig.axes[0])
    anim._func(0)
    assert np.allclose(pc._faces[..., 2], 10 - 6)
    assert "<script" in anim.to_jshtml(fps=4)
    plt.close(fig)


def test_building_a_surface_spec_leaves_pyplot_and_mplot3d_unloaded():
    # The cmap/colour check imports matplotlib itself at the call (like a math label
    # does), but the backend, pyplot and the 3-D toolkit wait for the first draw.
    import subprocess, sys
    code = ("import sys, fplot; fplot.plot().surface(lambda x, y: x*y, ((-1, 1), (-1, 1)), "
            "label='f').zlabel('z'); "
            "print(any(m in sys.modules for m in ('matplotlib.pyplot', 'mpl_toolkits.mplot3d')))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False", out.stderr


# -- validation -----------------------------------------------------------------------

@pytest.mark.parametrize("kw, msg", [
    (dict(cmap="viridiss"), "unknown colormap"),
    (dict(cmap="Viridis"), "did you mean 'viridis'"),
    (dict(color="notacolour"), "not a matplotlib colour"),
    (dict(mesh_color="nope"), "not a matplotlib colour"),
    (dict(mesh=1), "at least 2"),
    (dict(mesh="dense"), "line count"),
    (dict(mesh_lw=0), "positive"),
    (dict(alpha=2), r"\[0, 1\]"),
    (dict(vmin=1, vmax=0), "vmin < vmax"),
    (dict(cbar_label="f"), "colorbar=True"),
    (dict(color="r", colorbar=True), "no scale"),
    (dict(wireframe=True, mesh=False), "wireframe"),
    (dict(label=r"$\tfrac{1}{2}$"), "not valid mathtext"),
])
def test_validation_errors_at_the_call(kw, msg):
    with pytest.raises((ValueError, TypeError), match=msg):
        plot().surface(bowl, D, **kw)


def test_field_validation_comes_from_sampling():
    with pytest.raises(ValueError, match="2-D"):
        plot().surface(np.arange(3.0))
    with pytest.raises(ValueError, match="at least a 2x2"):
        plot().surface(np.ones((1, 4)))


# -- README examples ---------------------------------------------------------------------
# Each example in the README's "3-D surfaces" section, verbatim except .show() -> .save().

f_rd = lambda x, y: np.sin(x) * np.cos(y)
D_rd = ((-3, 3), (-3, 3))


def test_readme_surface_basic(tmp_path):
    f = f_rd
    plot().surface(f, ((-3, 3), (-3, 3))).labels(x=r"$x$", y=r"$y$", z=r"$f$").save(str(tmp_path / "a.png"))


def test_readme_surface_inputs(tmp_path):
    Z = np.add.outer(np.arange(4.0), np.arange(5.0)) ** 0.5
    xs, ys = np.linspace(0, 1, 5), np.array([0.0, 0.5, 2.0, 3.0])
    Q = np.array([[2.0, 0.5], [0.5, 1.0]])
    D = D_rd
    plot().surface(Z).save(str(tmp_path / "a.png"))
    plot().surface(Z, x=xs, y=ys).save(str(tmp_path / "b.png"))
    plot().surface(lambda v: v @ Q @ v, D).save(str(tmp_path / "c.png"))


def test_readme_surface_sphere(tmp_path):
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 61), np.linspace(0, np.pi, 31))

    (plot()
        .surface(np.cos(v), x=np.cos(u) * np.sin(v), y=np.sin(u) * np.sin(v), color="C0")
        .equal()
        .save(str(tmp_path / "sphere.png")))


def test_readme_surface_mesh_variants(tmp_path):
    f, D = f_rd, D_rd
    plot().surface(f, D, mesh=8).save(str(tmp_path / "a.png"))
    plot().surface(f, D, mesh=False).save(str(tmp_path / "b.png"))
    plot().surface(f, D, wireframe=True).save(str(tmp_path / "c.png"))


def test_readme_surface_colorbar_view(tmp_path):
    f, D = f_rd, D_rd
    (plot()
        .surface(f, D, cmap="magma", colorbar=True, cbar_label=r"$f(x, y)$")
        .view(40, -120)
        .save(str(tmp_path / "a.png")))


def test_readme_surface_holes(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        plot().surface(lambda x, y: np.log(x**2 + y**2), ((-1, 1), (-1, 1)), res=61).save(str(tmp_path / "a.png"))


def test_readme_surface_optimiser_path(tmp_path):
    f = lambda x, y: (1 - x)**2 + 5 * (y - x**2)**2

    xs, ys = [-1.5], [2.0]
    for _ in range(500):
        x, y = xs[-1], ys[-1]
        xs.append(x - 0.02 * (-2 * (1 - x) - 20 * x * (y - x**2)))
        ys.append(y - 0.02 * (10 * (y - x**2)))
    xs, ys = np.array(xs), np.array(ys)

    (plot()
        .surface(f, ((-2, 2), (-1, 3)), label=r"$f$")
        .line(xs, ys, f(xs, ys), color="r", lw=2, label="gradient descent")
        .scatter(xs[::50], ys[::50], f(xs[::50], ys[::50]), color="r", s=12)
        .text(1.0, 1.0, r"$x^*$", z=12, ha="center")
        .labels(x=r"$x$", y=r"$y$", z=r"$f$")
        .legend()
        .save(str(tmp_path / "path.png")))
    assert abs(xs[-1] - 1) < 0.1 and abs(ys[-1] - 1) < 0.1     # it does converge


def test_readme_surface_camera(tmp_path):
    saddle = lambda x, y: x**2 - y**2

    (plot()
        .surface(saddle, ((-1.5, 1.5), (-1.5, 1.5)), vmin=-1, vmax=1)
        .labels(x=r"$x$", y=r"$y$", z=r"$x^2 - y^2$", title="saddle")
        .zlim(-1, 1)          # also cuts the surface off at the box, as 2-D limits do
        .view(30, -60)        # elevation, azimuth in degrees -- matplotlib's defaults
        .size(7, 6)
        .save(str(tmp_path / "saddle.png")))


def test_readme_surface_figure(tmp_path):
    g = lambda x, y: np.sin(x) * np.cos(y)
    D = ((-3, 3), (-3, 3))

    figure(plot().surface(g, D).title("surface"),
           plot().heatmap(g, D).title("from above")).size(11, 4.5).save(str(tmp_path / "a.png"))


def test_readme_surface_fn_and_plot():
    f, D = f_rd, D_rd
    from fplot import Heatmap
    assert isinstance(plot(f, D).spec.layers[0], Heatmap)
    assert isinstance(plot().fn(f, D, kind="surface").spec.layers[0], Surface)


def test_readme_surface_grow(tmp_path):
    pytest.importorskip("PIL")
    f, D = f_rd, D_rd
    plot().surface(f, D, res=20, grow=True).animate(4).save(str(tmp_path / "rise.gif"))
    assert (tmp_path / "rise.gif").stat().st_size > 0
