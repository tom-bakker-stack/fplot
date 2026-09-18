""" Math-label handling: $...$ segment validation and the usetex probe """
from __future__ import annotations

import re
import shutil
import warnings

_DOLLAR = re.compile(r"(?<!\\)\$")

# A segment opening on a digit with no backslash in it is almost certainly a price,
# not an expression -- "from $5 to $10" parses as valid math and renders silently wrong.
_CURRENCY = re.compile(r"^\d")


def math_segments(s: str) -> list[str]:
    """ The $...$ spans matplotlib will treat as math; empty when the $ count is odd """
    pos = [m.start() for m in _DOLLAR.finditer(s)]
    if len(pos) % 2:
        # An odd count is rendered verbatim as plain text -- "cost ($)" is fine as-is.
        return []
    return [s[a + 1:b] for a, b in zip(pos[0::2], pos[1::2])]


def check_math(s: str | None, *, where: str) -> str | None:
    """ Parse every math span eagerly, so a bad command fails at this link in the chain """
    if s is None:
        return None
    segs = math_segments(s)
    if not segs:
        return s

    for seg in segs:
        if _CURRENCY.match(seg) and "\\" not in seg:
            warnings.warn(
                f"{where}: {s!r} contains $...$ spans that matplotlib will typeset as "
                f"math, not currency. Escape the dollars as '\\$' to keep them literal.",
                RuntimeWarning,
                stacklevel=3,
            )
            continue
        _parse(seg, s=s, where=where)
    return s


def _parse(seg: str, *, s: str, where: str) -> None:
    """ Run matplotlib's own mathtext parser; it is the only authority on the subset """
    # NOTE: imported here, not at module scope, so `import fplot` stays matplotlib-free.
    # Only a label actually containing math pays for the import.
    from matplotlib import mathtext
    from matplotlib.font_manager import FontProperties

    try:
        mathtext.MathTextParser("path").parse(f"${seg}$", dpi=72, prop=FontProperties())
    except ValueError as e:
        head = str(e).strip().splitlines()
        detail = head[-1].strip() if head else str(e)
        raise ValueError(
            f"{where}: {s!r} is not valid mathtext -- matplotlib rejects '${seg}$'. "
            f"It would otherwise raise at draw time, far from this call. ({detail})"
        ) from None


def resolve_usetex(requested: bool) -> bool:
    """ Probe for the TeX toolchain up front; usetex otherwise fails mid-draw """
    if not requested:
        return False
    missing = [b for b in ("latex", "dvipng") if shutil.which(b) is None]
    if missing:
        warnings.warn(
            f"usetex=True requested but {', '.join(missing)} not found on PATH; "
            f"falling back to mathtext. Install a TeX distribution to enable it.",
            RuntimeWarning,
            stacklevel=3,
        )
        return False
    return True
