""" Transform layer tests: interpolation paths, degenerate matrices, overlays, animation """
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import plot
from fplot import transform as tf
from fplot._registry import draw_fn

ROT90 = np.array([[0.0, -1.0], [1.0, 0.0]])
REFLECT = np.array([[1.0, 0.0], [0.0, -1.0]])
SHEAR = np.array([[1.0, 1.0], [0.0, 1.0]])
SINGULAR = np.array([[1.0, 2.0], [2.0, 4.0]])
SQUEEZE = np.array([[2.0, 0.0], [0.0, 0.5]])


@pytest.fixture
def ax():
    fig, a = plt.subplots()
    yield a
    plt.close(fig)


def _draw(ax, layer):
    return draw_fn(layer)(ax, layer)


# ------------------------------------------------------------ decomposition

@pytest.mark.parametrize("A", [ROT90, REFLECT, SHEAR, SQUEEZE, SINGULAR, -np.eye(2), np.zeros((2, 2))])
def test_polar_factors_reconstruct_and_are_well_formed(A):
    U, P = tf.polar(A)
    assert np.allclose(U @ P, A, atol=1e-12)
    assert np.allclose(U @ U.T, np.eye(2), atol=1e-12)     # orthogonal
    assert np.allclose(P, P.T, atol=1e-12)                 # symmetric
    assert np.min(np.linalg.eigvalsh(P)) > -1e-12          # positive semidefinite


def test_polar_of_a_singular_matrix_picks_a_rotation_not_a_reflection():
    # The polar factor of a rank-deficient matrix is not unique; the free sign must be
    # spent on keeping U a rotation so the animation does not acquire a phantom flip.
    U, _ = tf.polar(SINGULAR)
    assert np.linalg.det(U) > 0.0


@pytest.mark.parametrize("th", [0.0, 0.7, -1.3, np.pi])
def test_angle_of_round_trips_through_rot(th):
    assert np.isclose(tf.angle_of(tf.rot(th)), np.arctan2(np.sin(th), np.cos(th)))


# ------------------------------------------------------------ interpolation

@pytest.mark.parametrize("mode", ["polar", "entrywise"])
@pytest.mark.parametrize("A", [ROT90, REFLECT, SHEAR, SQUEEZE, SINGULAR, -np.eye(2)])
def test_every_path_starts_at_identity_and_ends_at_A(A, mode):
    M = tf.interpolator(A, mode)
    assert np.allclose(M(0.0), np.eye(2), atol=1e-12)
    assert np.allclose(M(1.0), A, atol=1e-12)


def test_minus_identity_is_where_entrywise_fails_and_polar_does_not():
    A = -np.eye(2)
    ts = np.linspace(0.0, 1.0, 21)

    # Polar reads A = -I as what it is, a rotation by pi: the determinant never budges.
    pol = tf.interpolator(A, "polar")
    dets = np.array([np.linalg.det(pol(t)) for t in ts])
    assert np.allclose(dets, 1.0, atol=1e-12)
    assert np.isclose(np.linalg.det(pol(0.5)), 1.0)
    assert np.allclose(pol(0.5), tf.rot(np.pi / 2), atol=1e-12)

    # Entrywise degenerates to (1-2t)I: singular at t=0.5, det sweeping +1 -> 0 -> +1,
    # so the plane implodes to a point and stages an orientation reversal that A never
    # performs. This is exactly why it is not the default.
    ent = tf.interpolator(A, "entrywise")
    assert np.allclose(ent(0.5), np.zeros((2, 2)), atol=1e-12)
    assert np.isclose(np.linalg.det(ent(0.5)), 0.0, atol=1e-12)
    assert np.linalg.matrix_rank(ent(0.5)) == 0
    assert np.linalg.matrix_rank(pol(0.5)) == 2


def test_polar_keeps_the_determinant_positive_for_orientation_preserving_maps():
    for A in (ROT90, SHEAR, SQUEEZE):
        M = tf.interpolator(A, "polar")
        dets = [np.linalg.det(M(t)) for t in np.linspace(0.0, 1.0, 25)]
        assert min(dets) > 1e-9, f"{A} collapsed mid-path"


@pytest.mark.parametrize("A", [REFLECT, np.array([[2.0, 1.0], [1.0, -1.0]])])
def test_det_negative_collapses_onto_a_line_exactly_once(A):
    # det(I) = +1 and det(A) < 0, so by the intermediate value theorem every continuous
    # path must cross det == 0. The design choice is that the crossing is a rank-1
    # collapse onto a line at a single t, not a rank-0 implosion to a point.
    assert np.linalg.det(A) < 0.0
    M = tf.interpolator(A, "polar")
    ts = np.linspace(0.0, 1.0, 101)
    dets = np.array([np.linalg.det(M(t)) for t in ts])

    assert np.isclose(np.linalg.det(M(0.5)), 0.0, atol=1e-12)
    assert np.linalg.matrix_rank(M(0.5)) == 1          # a line, not a point
    assert np.count_nonzero(np.abs(dets) < 1e-9) == 1  # degenerate at one t only
    assert dets[0] > 0.0 and dets[-1] < 0.0            # sign changes once, at the crossing


def test_singular_matrix_path_is_continuous_and_never_inverts(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("np.linalg.inv must never be called on a singular path")

    monkeypatch.setattr(np.linalg, "inv", boom)
    M = tf.interpolator(SINGULAR, "polar")
    assert np.allclose(M(1.0), SINGULAR, atol=1e-12)
    assert np.linalg.matrix_rank(M(1.0)) == 1
    assert np.linalg.matrix_rank(M(0.0)) == 2


def test_interpolator_rejects_bad_mode_and_bad_shape():
    with pytest.raises(ValueError, match="mode must be"):
        tf.interpolator(np.eye(2), "lerp")
    with pytest.raises(ValueError, match="expected a 2x2"):
        tf.interpolator(np.eye(3))
    with pytest.raises(ValueError, match="non-finite"):
        tf.interpolator(np.array([[1.0, np.nan], [0.0, 1.0]]))


def test_jax_arrays_pass_through_the_array_protocol():
    jnp = pytest.importorskip("jax.numpy")
    A = jnp.array([[0.0, -1.0], [1.0, 0.0]])
    M = tf.interpolator(A, "polar")
    assert isinstance(M(0.5), np.ndarray)
    assert np.allclose(M(1.0), ROT90, atol=1e-6)
    assert isinstance(tf.grid(A).A, np.ndarray)


def test_is_singular_uses_singular_values_not_det():
    assert tf.is_singular(SINGULAR)
    assert tf.is_singular(np.zeros((2, 2)))
    assert not tf.is_singular(np.eye(2))
    # A badly scaled but invertible matrix has a tiny det yet full rank; det alone lies.
    assert not tf.is_singular(np.diag([1e-4, 1e-4]))


# ------------------------------------------------------------------ eigen

def test_real_eigenpairs_are_returned_as_unit_columns():
    found = tf.eigen_rays(SQUEEZE)
    assert found is not None
    w, V = found
    assert sorted(np.round(w, 9)) == [0.5, 2.0]
    assert np.allclose(np.linalg.norm(V, axis=0), 1.0)
    for k in range(V.shape[1]):
        assert np.allclose(SQUEEZE @ V[:, k], w[k] * V[:, k], atol=1e-12)


def test_defective_shear_reports_its_single_invariant_ray_once():
    w, V = tf.eigen_rays(SHEAR)
    assert V.shape[1] == 1
    assert np.isclose(w[0], 1.0)
    assert np.allclose(np.abs(V[:, 0]), [1.0, 0.0], atol=1e-7)


@pytest.mark.parametrize("A", [ROT90, np.array([[1.0, -2.0], [1.0, 1.0]])])
def test_complex_spectrum_has_no_invariant_real_line(A):
    assert tf.eigen_rays(A) is None


def test_eigen_layer_annotates_rotation_instead_of_drawing_a_false_ray(ax):
    d = _draw(ax, tf.eigen(ROT90))
    assert len(d.artists) == 1
    assert "complex" in d.artists[0].get_text()
    assert "90.0" in d.artists[0].get_text()      # the polar rotation angle
    assert not ax.lines                           # no rays drawn


def test_eigen_layer_draws_one_ray_per_real_eigenpair(ax):
    _draw(ax, tf.eigen(SQUEEZE, span=4.0))
    assert len(ax.lines) == 2
    for line in ax.lines:
        x, y = line.get_data()
        assert np.allclose([x[0] + x[1], y[0] + y[1]], 0.0, atol=1e-9)   # through the origin


# ------------------------------------------------------------------- grid

def test_grid_lines_are_sampled_densely_not_corner_mapped(ax):
    L = tf.grid(SHEAR, span=2.0, step=1.0, samples=33, background=False)
    d = _draw(ax, L)
    assert d.artists, "grid drew nothing"
    for line in d.artists:
        assert len(line.get_xdata()) == 33


def test_grid_spans_far_beyond_the_visible_frame(ax):
    assert tf.Grid().span >= 12.0
    d = _draw(ax, tf.grid(SHEAR, span=10.0, step=1.0, samples=8, background=False))
    reach = max(np.abs(np.concatenate([l.get_xdata() for l in d.artists])).max(),
                np.abs(np.concatenate([l.get_ydata() for l in d.artists])).max())
    assert reach > 10.0, "a shear must not drag the grid ends into frame"


def test_grid_background_is_forced_on_for_a_singular_map(ax):
    off = _draw(ax, tf.grid(SQUEEZE, span=2.0, step=1.0, samples=4, background=False))
    sing = _draw(ax, tf.grid(SINGULAR, span=2.0, step=1.0, samples=4, background=False))
    assert len(sing.artists) == 2 * len(off.artists), "pre-image ghosts must survive a collapse"


def test_grid_update_moves_the_foreground_and_is_identity_at_t_zero(ax):
    L = tf.grid(SQUEEZE, span=2.0, step=1.0, samples=5, background=False)
    d = _draw(ax, L)
    at_one = [np.array(l.get_data()) for l in d.artists]

    d.update(0.0)
    at_zero = [np.array(l.get_data()) for l in d.artists]
    src = tf._grid_points(2.0, 1.0, 5)
    for got, want in zip(at_zero, src):
        assert np.allclose(got, want.T, atol=1e-12)

    d.update(1.0)
    for got, want in zip((np.array(l.get_data()) for l in d.artists), at_one):
        assert np.allclose(got, want, atol=1e-12)


def test_grid_rejects_a_degenerate_sampling_request():
    with pytest.raises(ValueError, match="samples >= 2"):
        tf._grid_points(2.0, 1.0, 1)
    with pytest.raises(ValueError, match="span > 0"):
        tf._grid_points(0.0, 1.0, 8)


# ------------------------------------------------------------------ basis

def test_basis_draws_two_arrows_plus_ghosts_and_labels(ax):
    d = _draw(ax, tf.basis(SQUEEZE))
    assert len(d.artists) == 6            # 2 ghosts + 2 arrows + 2 labels
    plain = _draw(ax, tf.basis(SQUEEZE, ghost=False, label=False))
    assert len(plain.artists) == 2


def test_basis_arrowheads_shrink_as_a_vector_collapses(ax):
    L = tf.basis(np.zeros((2, 2)), ghost=False, label=False)
    d = _draw(ax, L)
    d.update(0.0)
    assert d.artists[0].get_mutation_scale() == pytest.approx(L.head)
    d.update(1.0)
    assert d.artists[0].get_mutation_scale() == pytest.approx(0.0)


def test_basis_columns_are_the_images_of_the_basis_vectors(ax):
    d = _draw(ax, tf.basis(SHEAR, ghost=False, label=False))
    d.update(1.0)
    # _posA_posB, not get_path(): the rendered path is the arrow outline in the patch's
    # own frame, so its vertices are not the endpoints in data coordinates.
    tips = np.array([a._posA_posB[1] for a in d.artists[:2]])
    assert np.allclose(tips[0], SHEAR @ [1.0, 0.0], atol=1e-6)
    assert np.allclose(tips[1], SHEAR @ [0.0, 1.0], atol=1e-6)


# -------------------------------------------------------------------- det

def test_det_overlay_labels_the_absolute_determinant(ax):
    d = _draw(ax, tf.det(SQUEEZE))
    poly, label = d.artists
    assert "1.00" in label.get_text()                      # |det diag(2, 1/2)| == 1
    assert np.allclose(poly.get_xy()[:4], np.array([[0, 0], [2, 0], [2, .5], [0, .5]]), atol=1e-12)


def test_det_fill_flips_colour_when_orientation_reverses(ax):
    pos = _draw(ax, tf.det(SQUEEZE)).artists[0]
    neg = _draw(ax, tf.det(REFLECT)).artists[0]
    assert pos.get_facecolor() != neg.get_facecolor()
    assert "flipped" in _draw(ax, tf.det(REFLECT)).artists[1].get_text()


def test_det_overlay_recolours_mid_animation_at_the_crossing(ax):
    d = _draw(ax, tf.det(REFLECT))
    poly = d.artists[0]
    d.update(0.1)
    before = poly.get_facecolor()
    d.update(0.9)
    after = poly.get_facecolor()
    assert before != after, "the fill must announce the orientation reversal"


def test_det_overlay_of_a_singular_map_has_zero_area(ax):
    d = _draw(ax, tf.det(SINGULAR, label=True))
    assert "0.00" in d.artists[1].get_text()


# -------------------------------------------------------- spec integration

def test_plane_bundles_the_usual_layers():
    assert [type(L).__name__ for L in tf.plane(SHEAR)] == ["Grid", "Basis", "Det"]
    assert len(tf.plane(SHEAR, show_eigen=True)) == 4
    assert len(tf.plane(SHEAR, show_det=False)) == 2


def test_an_animated_spec_builds_a_working_animation():
    p = plot().equal().xlim(-3, 3).ylim(-3, 3)
    for L in tf.plane(ROT90):
        p = p.add(L)
    fig, anim = p.animate(frames=6, fps=12).figure()
    assert anim is not None
    frames = [anim._func(i) for i in range(6)]        # drive the FuncAnimation callback
    assert all(f for f in frames)
    # Render it for real too. Driving _func alone leaves _draw_was_started False, and
    # matplotlib then warns from __del__ -- surfacing in whichever test triggers the GC.
    assert "<script" in anim.to_jshtml(fps=12)
    plt.close(fig)


def test_a_static_transform_spec_renders_without_an_animation(tmp_path):
    p = plot().equal()
    for L in tf.plane(SQUEEZE, show_eigen=True):
        p = p.add(L)
    # \tfrac is outside matplotlib's mathtext subset; _text.check_math now parses each
    # $...$ span eagerly and rejects it at the .title() call. \frac is supported.
    out = p.title(r"$A = \mathrm{diag}(2, \frac{1}{2})$").save(str(tmp_path / "t.png"))
    assert (tmp_path / "t.png").stat().st_size > 0
    assert out.endswith("t.png")


def test_transform_layers_are_frozen_and_hashable_by_identity():
    g = tf.grid(SHEAR)
    with pytest.raises(Exception):
        g.A = np.eye(2)
    assert {g, tf.grid(SHEAR)}.__len__() == 2      # eq=False -> identity semantics


# ------------------------------------------------------- active warp on later layers

def test_vector_added_after_transform_is_warped():
    v = plot().transform(SQUEEZE, det=False).vector(1.0, 1.0).spec.layers[-1]
    assert np.allclose([v.x, v.y], SQUEEZE @ [1.0, 1.0])


def test_arrow_added_after_transform_warps_both_endpoints():
    a = plot().transform(SHEAR, det=False).arrow((1.0, 0.0), (2.0, 1.0)).spec.layers[-1]
    assert np.allclose([a.x0, a.y0], SHEAR @ [1.0, 0.0])
    assert np.allclose([a.x, a.y], SHEAR @ [2.0, 1.0])


def test_line_and_scatter_added_after_transform_are_warped():
    x = np.array([1.0, 2.0, 3.0])
    y = np.array([0.0, 1.0, 0.0])
    pts = np.stack([x, y], axis=-1) @ SQUEEZE.T

    line = plot().transform(SQUEEZE, det=False).line(x, y).spec.layers[-1]
    assert np.allclose(line.x, pts[:, 0]) and np.allclose(line.y, pts[:, 1])

    scat = plot().transform(SQUEEZE, det=False).scatter(x, y).spec.layers[-1]
    assert np.allclose(scat.x, pts[:, 0]) and np.allclose(scat.y, pts[:, 1])


def test_layers_added_before_transform_are_unaffected():
    p = plot().vector(1.0, 0.0).transform(SQUEEZE, det=False)
    v = p.spec.layers[0]
    assert (v.x, v.y) == (1.0, 0.0)


def test_layers_without_any_transform_are_unwarped():
    v = plot().vector(1.0, 0.0).spec.layers[0]
    assert (v.x, v.y) == (1.0, 0.0)


def test_unit_circle_after_transform_carries_the_warp_and_draws_an_ellipse(ax):
    from fplot._registry import draw_fn

    uc = plot().transform(SQUEEZE, det=False).unit_circle().spec.layers[-1]
    assert np.allclose(uc.warp, SQUEEZE)

    d = draw_fn(uc)(ax, uc)
    xdata, ydata = d.artists[0].get_data()
    th = np.linspace(0.0, 2.0 * np.pi, 512)
    pts = np.stack([np.cos(th), np.sin(th)], axis=-1) @ SQUEEZE.T
    assert np.allclose(xdata, pts[:, 0], atol=1e-9)
    assert np.allclose(ydata, pts[:, 1], atol=1e-9)


def test_phasor_after_transform_warps_the_tip(ax):
    from fplot._registry import draw_fn

    ph = plot().transform(SQUEEZE, det=False).phasor(1 + 1j).spec.layers[-1]
    d = draw_fn(ph)(ax, ph)
    tip = np.asarray(d.artists[0]._posA_posB[1])
    assert np.allclose(tip, SQUEEZE @ [1.0, 1.0])


def test_phasor_arc_and_active_transform_are_rejected():
    from fplot import complexplane as cx
    with pytest.raises(ValueError, match="arc="):
        cx.phasor(1 + 1j, arc=True, warp=SQUEEZE)
