""" Render the README gallery: run each marked code block with .show() swapped for .save() """
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "gallery"
# A block to render: <!-- gallery: name --> directly above a ```python fence
BLOCK = re.compile(r"<!-- gallery: (\w+) -->\n```python\n(.*?)```", re.S)
# Blocks that are also rendered as an animation
ANIMATED = {"transform": ".animate(frames=60).save({path!r})"}


# Execute one README block, saving where it would show
def render(name: str, code: str, ending: str) -> Path:
    path = OUT / f"{name}.{'gif' if 'animate' in ending else 'png'}"
    assert code.rstrip().endswith(".show())") or code.rstrip().endswith(".show()"), f"{name}: block must end in .show()"
    exec(code.replace(".show()", ending.format(path=str(path)), 1), {"__name__": f"gallery_{name}"})
    return path


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    only = set(sys.argv[1:])
    for name, code in BLOCK.findall((ROOT / "README.md").read_text()):
        if only and name not in only:
            continue
        print(render(name, code, ".save({path!r}, dpi=150)").relative_to(ROOT))
        if name in ANIMATED:
            print(render(name, code, ANIMATED[name]).relative_to(ROOT))
