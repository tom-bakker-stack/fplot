""" Screen probing, screen-fit sizing and font scaling -- all pinned via FPLOT_SCREEN """
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pytest

from fplot import _screen, figure, plot
from fplot._render import _MIN_FONT_SCALE, _SCREEN_MARGIN, _screen_fit

X = np.linspace(0.0, 6.0, 20)


@pytest.fixture
def screen(monkeypatch):
    """ Pin the reported screen size, and make sure nothing leaks into other tests """
    def use(spec: str | None):
        if spec is None:
            monkeypatch.delenv(_screen._ENV, raising=False)
            monkeypatch.setattr(_screen, "_probe", lambda: None)
        else:
            monkeypatch.setenv(_screen._ENV, spec)
        _screen._reset_cache()
    yield use
    _screen._reset_cache()


# -- the probe ---------------------------------------------------------------

def test_env_override_is_parsed(screen):
    screen("1920x1080")
    assert _screen.screen_px() == (1920, 1080)


def test_env_override_tolerates_spacing_and_commas(screen, monkeypatch):
    for raw in ("1920 x 1080", "1920,1080", " 1920X1080 "):
        monkeypatch.setenv(_screen._ENV, raw)
        _screen._reset_cache()
        assert _screen.screen_px() == (1920, 1080)


def test_probe_is_cached_not_repeated(screen, monkeypatch):
    screen("800x600")
    calls = []
    real = _screen._probe
    monkeypatch.setattr(_screen, "_probe", lambda: (calls.append(1), real())[1])
    _screen._reset_cache()
    assert _screen.screen_px() == _screen.screen_px() == (800, 600)
    assert len(calls) == 1, "screen_px() re-probed instead of using the cache"


def test_no_display_yields_none_rather_than_a_guess(screen):
    screen(None)
    assert _screen.screen_px() is None


def test_a_probe_that_raises_is_skipped_not_propagated(monkeypatch):
    def boom():
        raise OSError("no display")
    monkeypatch.delenv(_screen._ENV, raising=False)
    monkeypatch.setattr(_screen, "_from_env", boom)
    monkeypatch.setattr(_screen, "_from_tk", boom)
    monkeypatch.setattr(_screen, "_from_platform", boom)
    _screen._reset_cache()
    assert _screen.screen_px() is None      # no exception escapes
    _screen._reset_cache()


def test_nonsense_env_falls_through_to_the_real_probe(screen, monkeypatch):
    monkeypatch.setenv(_screen._ENV, "not-a-size")
    monkeypatch.setattr(_screen, "_from_tk", lambda: None)
    monkeypatch.setattr(_screen, "_from_platform", lambda: (1024, 768))
    _screen._reset_cache()
    assert _screen.screen_px() == (1024, 768)


# -- fitting -----------------------------------------------------------------

def test_a_canvas_that_already_fits_is_left_alone(screen):
    screen("2560x1440")
    assert _screen_fit((6.4, 4.8), 120) == ((6.4, 4.8), 1.0)


def test_an_oversized_canvas_is_shrunk_to_the_display(screen):
    screen("2560x1440")
    (w, h), scale = _screen_fit((25.6, 30.0), 120)
    assert w <= 2560 / 120 * _SCREEN_MARGIN + 1e-9
    assert h <= 1440 / 120 * _SCREEN_MARGIN + 1e-9
    assert scale < 1.0


def test_fitting_preserves_aspect_so_nothing_is_distorted(screen):
    screen("2560x1440")
    (w, h), _ = _screen_fit((25.6, 30.0), 120)
    assert w / h == pytest.approx(25.6 / 30.0)


def test_font_scale_never_drops_below_the_legible_floor(screen):
    screen("640x480")      # absurdly small, so the raw ratio is far under the floor
    _, scale = _screen_fit((25.6, 30.0), 120)
    assert scale == pytest.approx(_MIN_FONT_SCALE)


def test_without_a_display_the_canvas_is_untouched(screen):
    screen(None)
    assert _screen_fit((25.6, 30.0), 120) == ((25.6, 30.0), 1.0)


def test_fitting_never_inflates_a_small_figure(screen):
    screen("3840x2160")
    assert _screen_fit((4.0, 3.0), 120) == ((4.0, 3.0), 1.0)


# -- wiring ------------------------------------------------------------------

def _shown(monkeypatch, target):
    """ Run .show() with the GUI stubbed out, and hand back the figure it built """
    grabbed = {}
    monkeypatch.setattr(plt, "show", lambda *a, **k: grabbed.setdefault("fig", plt.gcf()))
    target.show()
    fig = grabbed["fig"]
    return fig


def test_show_fits_the_window_to_the_screen(screen, monkeypatch):
    screen("2560x1440")
    big = figure(*[plot(X, X) for _ in range(28)]).shape(7, 4)
    fig = _shown(monkeypatch, big)
    assert fig.get_size_inches()[1] <= 1440 / 120 * _SCREEN_MARGIN + 1e-9
    plt.close(fig)


def test_saving_ignores_the_screen_entirely(screen, tmp_path):
    # A file must not come out a different size depending on the attached monitor.
    screen("640x480")
    big = figure(*[plot(X, X) for _ in range(28)]).shape(7, 4)
    fig, _ = big.figure()
    assert fig.get_size_inches() == pytest.approx(big._size())
    plt.close(fig)
    big.save(str(tmp_path / "g.png"))
    assert (tmp_path / "g.png").stat().st_size > 0


def test_fit_screen_false_opts_out(screen, monkeypatch):
    screen("640x480")
    opted_out = figure(*[plot(X, X).fit_screen(False) for _ in range(28)]).shape(7, 4)
    fig = _shown(monkeypatch, opted_out)
    assert fig.get_size_inches() == pytest.approx(opted_out._size())
    plt.close(fig)


def test_show_scales_the_font_down_with_the_canvas(screen, monkeypatch):
    screen("800x600")
    before = mpl.rcParams["font.size"]
    big = figure(*[plot(X, X).title("t") for _ in range(28)]).shape(7, 4)
    fig = _shown(monkeypatch, big)
    # The scaling happens inside an rc_context, so it must be gone again afterwards...
    assert mpl.rcParams["font.size"] == before
    # ...but it did apply while drawing: the title was rendered at the reduced size.
    assert fig.axes[0].title.get_fontsize() < before
    plt.close(fig)


def test_a_lone_plot_is_untouched_because_it_already_fits(screen, monkeypatch):
    screen("2560x1440")
    fig = _shown(monkeypatch, plot(X, X).title("t"))
    assert fig.get_size_inches() == pytest.approx((6.4, 4.8))
    assert fig.axes[0].title.get_fontsize() == mpl.rcParams["font.size"] * 1.2  # "large"
    plt.close(fig)
