""" fplot.help(): generated from the code, so it must cover every public method """
from __future__ import annotations

import inspect
import subprocess
import sys

import pytest

import fplot
from fplot import Figure, Plot, _help


def public(cls):
    return {n for n, m in vars(cls).items() if not n.startswith("_") and callable(m)}


def test_every_public_method_is_listed():
    listed_plot = {e[1:] for _, es in _help.SECTIONS for e in es if e.startswith(".")}
    listed_fig = {e.split(".")[1] for _, es in _help.SECTIONS for e in es if e.startswith("Figure.")}
    assert public(Plot) - listed_plot == set(), "add new Plot methods to _help.SECTIONS"
    assert public(Figure) - listed_fig == set(), "add new Figure methods to _help.SECTIONS"
    assert listed_plot - public(Plot) == set() and listed_fig - public(Figure) == set()


def test_every_entry_has_a_description():
    for _, entries in _help.SECTIONS:
        for e in entries:
            _, fn, _ = _help._resolve(e)
            assert _help._summary(fn), f"{e} has no docstring"


def test_help_prints_everything(capsys):
    fplot.help()
    out = capsys.readouterr().out
    for name in (".line(", ".surface(", ".constraint(", ".equation(", "plot(", ".shape("):
        assert name in out
    assert "self" not in out


def test_forwarded_options_are_inlined():
    out = _help.text("surface")
    assert "mesh=True" in out and "wireframe=False" in out
    assert out.index("mesh=True") < out.index("**kw")           # **kw still last
    assert "op='<='" in _help.text("constraint")
    assert "shade=auto" in _help.text("constraint")             # a sentinel, not an address
    assert "0x" not in _help.text()


def test_signatures_drop_annotations_and_keep_the_star():
    (line,) = _help.signature(Plot.scatter, "scatter", ".scatter")
    assert line == ".scatter(x, y=None, z=None, **kw)"
    assert _help.signature(Plot.text, "text")[0] == "text(x, y, s, *, z=None, **kw)"
    assert _help.signature(Plot.arrow, "arrow")[0] == "arrow(*points, label=None, grow=False, **kw)"
    assert _help.signature(Plot.equal, "equal") == ["equal()"]


@pytest.mark.parametrize("width", [60, 80, 100])
def test_lines_fit_the_width_and_break_between_parameters(width):
    for line in _help.text(width=width).splitlines():
        assert len(line) <= width, line
    sig = _help.signature(Plot.equation, "equation", ".equation", 50)
    assert len(sig) > 1
    assert all(ln.rstrip().endswith((",", ")")) for ln in sig)          # never mid-default


def test_topic_filters_by_method_or_section():
    out = _help.text("3-d")
    assert ".zlim(" in out and ".line(" not in out
    assert _help.text(".hist").count("\n  .") == 1


def test_a_single_match_shows_its_full_docstring():
    assert "delim=\";\"" in _help.text("equation")
    assert "delim=\";\"" not in _help.text()


def test_no_match_says_so():
    assert "nothing matches" in _help.text("zzz")


def test_help_imports_no_matplotlib_and_star_import_keeps_builtin_help():
    code = ("import sys, builtins; from fplot import *; import fplot; fplot.help(); "
            "assert help is builtins.help; assert 'matplotlib' not in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)
