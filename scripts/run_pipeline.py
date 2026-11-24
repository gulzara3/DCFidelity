"""Run the full DCFidelity experiment headless, outside Colab (local machine, server or VS Code).

Examples
    python scripts/run_pipeline.py --mode quick            # about 5-15 min, checks the whole pipeline
    python scripts/run_pipeline.py --mode full             # the paper configuration (30 seeds)
    python scripts/run_pipeline.py --mode full --out D:/dcf_run

The script executes the code cells of notebooks/DCFidelity_experiment.ipynb in order, in one
namespace, exactly as Colab would. Outputs (raw data, tables, figures, evidence graph, logs) go to
--out. Finished stages are checkpointed: re-running the same command resumes where it stopped.
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "notebooks" / "DCFidelity_experiment.ipynb"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["quick", "full"], default="quick", help="quick = smoke test, full = paper run")
    ap.add_argument("--out", default=None, help="output folder (default: ./runs/<mode>)")
    ap.add_argument("--esif", choices=["auto", "exclude", "require"], default="exclude",
                    help="NLR ESIF data handling (the paper excluded ESIF)")
    ap.add_argument("--year", type=int, default=2023, help="weather / grid / simulation year (paper: 2023)")
    ap.add_argument("--force", nargs="*", default=[], help="stages to recompute even if checkpointed, e.g. grid")
    a = ap.parse_args()

    try:
        import torch  # noqa: F401  (the population study needs PyTorch; a CPU build is enough)
    except ImportError:
        print("PyTorch is required to re-run the experiment. Install it with\n"
              "    pip install -r requirements-pipeline.txt\n"
              "or, for a smaller CPU-only build:\n"
              "    pip install torch --index-url https://download.pytorch.org/whl/cpu")
        return 1
    import matplotlib
    matplotlib.use("Agg")
    import nbformat

    out = Path(a.out or REPO / "runs" / a.mode).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["DCF_ROOT"] = str(out)

    overrides = {
        r'^RUN_MODE\s*=.*$': f'RUN_MODE = "{a.mode}"',
        r'^ESIF_MODE\s*=.*$': f'ESIF_MODE = "{a.esif}"',
        r'^YEAR\s*=.*$': f'YEAR = {a.year}',
        r'^FORCE_RERUN_STAGES\s*=.*$': f'FORCE_RERUN_STAGES = {a.force!r}',
    }
    nb = nbformat.read(str(NOTEBOOK), as_version=4)
    cells = [c for c in nb.cells if c.cell_type == "code"]
    ns = {"__name__": "__main__", "display": print}
    cell_dir = out / "logs" / "cells"
    cell_dir.mkdir(parents=True, exist_ok=True)
    print(f"DCFidelity pipeline | mode={a.mode} | esif={a.esif} | year={a.year} | out={out}")
    t0 = time.time()
    for i, cell in enumerate(cells, 1):
        src = cell.source
        for pat, rep in overrides.items():
            src = re.sub(pat, rep, src, flags=re.M)
        src = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith(("!", "%")))
        title = next((l.split("@title", 1)[1].strip() for l in src.splitlines() if "@title" in l), f"cell {i}")
        print(f"\n=== [{i}/{len(cells)}] {title} ===", flush=True)
        # write the cell to a real file so that inspect.getsource() works (used for code hashes)
        cell_file = cell_dir / f"cell_{i:02d}.py"
        cell_file.write_text(src, encoding="utf-8")
        exec(compile(src, str(cell_file), "exec"), ns)
    print(f"\nFinished in {(time.time() - t0) / 60:.1f} min. Outputs: {out}")
    summary = out / "summary.json"
    if summary.exists() and '"SURROGATE_DATA_USED": true' in summary.read_text():
        print("WARNING: at least one dataset could not be downloaded; surrogate data were used and figures are watermarked.")


if __name__ == "__main__":
    sys.exit(main())
