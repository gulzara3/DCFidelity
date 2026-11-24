"""Rebuild notebooks/DCFidelity_experiment.ipynb from the cell sources in src/notebook_cells/.

The notebook is generated from these plain-Python files (VS Code "percent" format, cells marked
with `# %%`). Edit the .py files, then run:

    python scripts/build_notebook.py
"""
import re
import sys
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

REPO = Path(__file__).resolve().parents[1]
CELLS = REPO / "src" / "notebook_cells"
OUT = REPO / "notebooks" / "DCFidelity_experiment.ipynb"


def split_cells(text):
    cells, cur, kind = [], [], None
    for line in text.splitlines():
        m = re.match(r"^# %%( \[markdown\])?\s*$", line)
        if m:
            if kind is not None:
                cells.append((kind, cur))
            kind, cur = ("md" if m.group(1) else "code"), []
        else:
            cur.append(line)
    if kind is not None:
        cells.append((kind, cur))
    return cells


def build(out=OUT):
    nb = new_notebook()
    for part in sorted(CELLS.glob("[0-9][0-9]_*.py")):
        for kind, lines in split_cells(part.read_text(encoding="utf-8")):
            while lines and not lines[-1].strip():
                lines.pop()
            while lines and not lines[0].strip():
                lines.pop(0)
            if not lines:
                continue
            if kind == "md":
                nb.cells.append(new_markdown_cell("\n".join(re.sub(r"^# ?", "", l) for l in lines)))
            else:
                nb.cells.append(new_code_cell("\n".join(lines)))
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {"gpuType": "L4", "machine_shape": "hm", "provenance": [], "toc_visible": True,
                  "name": "DCFidelity_experiment.ipynb"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    nbformat.validate(nb)
    nbformat.write(nb, str(out))
    print(f"wrote {out}: {len(nb.cells)} cells")


if __name__ == "__main__":
    build(Path(sys.argv[1]) if len(sys.argv) > 1 else OUT)
