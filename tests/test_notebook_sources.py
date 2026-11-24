"""The notebook is exactly what the cell sources in src/notebook_cells/ produce."""
import importlib.util
from pathlib import Path

import nbformat

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("bn", REPO / "scripts" / "build_notebook.py")
bn = importlib.util.module_from_spec(spec); spec.loader.exec_module(bn)


def test_notebook_matches_sources(tmp_path):
    out = tmp_path / "rebuilt.ipynb"
    bn.build(out)
    a = nbformat.read(str(out), as_version=4)
    b = nbformat.read(str(REPO / "notebooks" / "DCFidelity_experiment.ipynb"), as_version=4)
    assert [c.source for c in a.cells] == [c.source for c in b.cells]


def test_code_version():
    src = (REPO / "src" / "notebook_cells" / "01_setup.py").read_text(encoding="utf-8")
    assert 'CODE_VERSION="2026-11-24-final"' in src
