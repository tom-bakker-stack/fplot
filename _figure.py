""" Figures: an immutable grid of independent Plot chains rendered onto one canvas """
from __future__ import annotations

from typing import Self

from ._builder import Plot

# No single canvas usefully holds an arbitrary number of subplots, so a grid past this
# many inches a side stops growing and leans on the layout pass instead. At the default
# dpi this is already a ~3600px image.
_MAX_SIDE = 30.0


class Figure:
    """ Grid of subplots; every method clones and returns a new Figure, like Plot """

    __slots__ = ("_plots", "_rows", "_cols", "_figsize", "_dpi")

    def __init__(self, plots: tuple[Plot, ...] = (), *, rows: int | None = None,
                 cols: int | None = None, figsize: tuple[float, float] | None = None,
                 dpi: int | None = None) -> None:
        self._plots = plots
        self._rows = rows
        self._cols = cols
        self._figsize = figsize
        self._dpi = dpi

    def _with(self, **kw) -> Self:
        state = dict(plots=self._plots, rows=self._rows, cols=self._cols,
                     figsize=self._figsize, dpi=self._dpi)
        state.update(kw)
        return type(self)(**state)

    def add(self, p: Plot) -> Self:
        """ Append one Plot chain as the next subplot, in reading order """
        if not isinstance(p, Plot):
            raise TypeError(f"Figure.add() expects a Plot, got {type(p).__name__}")
        return self._with(plots=self._plots + (p,))

    def shape(self, rows: int, cols: int) -> Self:
        """ Fix the grid explicitly; with neither set, subplots lay out in a single row """
        if rows < 1 or cols < 1:
            raise ValueError(f"Figure.shape() needs rows >= 1 and cols >= 1, got ({rows}, {cols})")
        return self._with(rows=rows, cols=cols)

    def size(self, w: float, h: float) -> Self:
        """ Whole-figure size in inches; overrides any subplot's own .size() """
        return self._with(figsize=(float(w), float(h)))

    def dpi(self, value: int) -> Self:
        """ Whole-figure dpi; overrides any subplot's own .dpi() """
        return self._with(dpi=int(value))

    def _grid(self) -> tuple[int, int]:
        n = len(self._plots)
        if n == 0:
            raise ValueError("Figure has no plots; call .add(plot()...) at least once")
        if self._rows is not None and self._cols is not None:
            if self._rows * self._cols < n:
                raise ValueError(
                    f"Figure.shape({self._rows}, {self._cols}) has only "
                    f"{self._rows * self._cols} cells for {n} plots"
                )
            # Rows past the ones the plots reach are dropped, not drawn empty. A grid
            # asked for 7 rows but filled to 6 would otherwise render a blank band the
            # height of a whole row, and size its canvas for it -- so the shape that
            # comes back is the shape that actually appears.
            return min(self._rows, -(-n // self._cols)), self._cols
        if self._rows is not None:
            return self._rows, -(-n // self._rows)     # ceil division
        if self._cols is not None:
            return -(-n // self._cols), self._cols
        return 1, n                                     # default: a single row

    def _size(self) -> tuple[float, float]:
        """ Canvas to draw on: an explicit .size(), else one cell per subplot

        A grid on one standalone-plot-sized canvas squeezes every subplot to a
        thumbnail, so the default scales with the grid: each cell gets the room a
        lone Plot would get. For a 1x1 Figure that is exactly the Plot default, so
        a single-subplot figure is unchanged.
        """
        if self._figsize is not None:
            return self._figsize
        rows, cols = self._grid()
        w, h = self._plots[0].spec.theme.figsize
        return min(cols * w, _MAX_SIDE), min(rows * h, _MAX_SIDE)

    def figure(self):
        """ Realise and return (figure, animation) without displaying """
        from . import _render
        specs = tuple(p.spec for p in self._plots)
        return _render.build_figure(specs, self._grid(), self._size(), self._dpi)

    def show(self) -> None:
        """ Draw and open a window, fitted to the screen """
        from . import _render
        specs = tuple(p.spec for p in self._plots)
        _render.show_figure(specs, self._grid(), self._size(), self._dpi)

    def save(self, path: str, **kw) -> str:
        """ Write to path; .mp4/.gif/.webm animate, anything else is a still """
        from . import _render
        specs = tuple(p.spec for p in self._plots)
        return _render.save_figure(specs, self._grid(), self._size(), self._dpi, path, **kw)

    def __repr__(self) -> str:
        rows, cols = self._grid() if self._plots else (0, 0)
        return f"<fplot.Figure [{len(self._plots)} plots, {rows}x{cols}]>"
