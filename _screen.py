""" Best-effort screen geometry, so a window can be sized to the display it opens on

matplotlib has no screen-size API, so this asks the platform. Every probe is wrapped:
a headless box, a missing toolkit or a slow shell-out all end in None, and the caller
falls back to a fixed default. The answer is cached for the life of the process --
probing costs a subprocess on macOS, and monitors do not change often enough to care.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys

_UNPROBED = object()
_CACHE: object | tuple[int, int] | None = _UNPROBED

# Environment override, e.g. FPLOT_SCREEN=2560x1440. Set it to pin a size in CI, on a
# headless box, or when a probe guesses wrong about a scaled display.
_ENV = "FPLOT_SCREEN"


def screen_px() -> tuple[int, int] | None:
    """ Logical screen size in pixels, or None when there is no display to ask

    "Logical", not native: on a Retina/HiDPI display the panel may be 3024x1964 while
    windows are laid out in 1512x982 points. A window sized to the native count would
    come out twice the screen, so the point count is the one worth having.
    """
    global _CACHE
    if _CACHE is _UNPROBED:
        _CACHE = _probe()
    return _CACHE            # type: ignore[return-value]


def _probe() -> tuple[int, int] | None:
    for source in (_from_env, _from_tk, _from_platform):
        try:
            got = source()
        except Exception:
            continue         # a probe that fails is a probe that has no answer
        if got and got[0] > 0 and got[1] > 0:
            return int(got[0]), int(got[1])
    return None


def _from_env() -> tuple[int, int] | None:
    raw = os.environ.get(_ENV, "").strip().lower()
    m = re.fullmatch(r"(\d+)\s*[x,]\s*(\d+)", raw)
    return (int(m.group(1)), int(m.group(2))) if m else None


def _from_tk() -> tuple[int, int] | None:
    """ tkinter ships with CPython and knows the logical size on every platform """
    import tkinter                       # not always built (no _tkinter), hence the guard
    root = tkinter.Tk()
    try:
        return root.winfo_screenwidth(), root.winfo_screenheight()
    finally:
        root.destroy()


def _from_platform() -> tuple[int, int] | None:
    if sys.platform == "darwin":
        return _from_system_profiler()
    if sys.platform == "win32":
        import ctypes
        u = ctypes.windll.user32           # type: ignore[attr-defined]
        u.SetProcessDPIAware()
        return u.GetSystemMetrics(0), u.GetSystemMetrics(1)
    return _from_xrandr()


def _from_system_profiler() -> tuple[int, int] | None:
    out = subprocess.run(["system_profiler", "SPDisplaysDataType"],
                         capture_output=True, text=True, timeout=5).stdout
    # "UI Looks like" is the logical size and is what we want; "Resolution" is the panel,
    # which on a Retina display is a multiple of it. Prefer the former, accept the latter.
    for pattern in (r"UI Looks like:\s*(\d+)\s*x\s*(\d+)", r"Resolution:\s*(\d+)\s*x\s*(\d+)"):
        found = re.findall(pattern, out)
        if found:
            # Several displays: take the largest, which is the one worth filling.
            w, h = max(((int(a), int(b)) for a, b in found), key=lambda p: p[0] * p[1])
            return w, h
    return None


def _from_xrandr() -> tuple[int, int] | None:
    if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
        return None          # genuinely headless; do not shell out at all
    out = subprocess.run(["xrandr", "--current"], capture_output=True, text=True,
                         timeout=5).stdout
    found = re.findall(r"current\s+(\d+)\s*x\s*(\d+)", out)
    if found:
        return int(found[0][0]), int(found[0][1])
    found = re.findall(r"\b(\d+)x(\d+)\+\d+\+\d+", out)   # per-output geometry
    if found:
        return max(((int(a), int(b)) for a, b in found), key=lambda p: p[0] * p[1])
    return None


def _reset_cache() -> None:
    """ Testing hook: forget the probed value so the next call probes again """
    global _CACHE
    _CACHE = _UNPROBED
