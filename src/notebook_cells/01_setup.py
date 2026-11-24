# %% [markdown]
# # Measurement uncertainty and decision-sufficient metering for data-centre sustainability ratings
# ## A provenance-aware digital twin for PUE, WUE and CUE: full end-to-end experiment
#
# This notebook runs the complete experiment behind the paper, from data download to publication figures and tables.
#
# | Stage | What it does | Output folder on Drive |
# |---|---|---|
# | 1. Data | Downloads NLR (formerly NREL) ESIF and ORNL Frontier facility data, Open-Meteo weather, and Energy-Charts hourly generation (for grid carbon intensity) | `raw/` |
# | 2. Facilities | Cleans the real facilities (Frontier, plus ESIF when available) and simulates five EU reference facilities with known truth (energy, heat, water), one placed just above a WUE class limit | `interim/` |
# | 3. Theory | Verifies Results 1 to 4 (topology sensitivity, shared-denominator correlation, emission-factor covariance, misgrade probability) | `figures/`, `tables/` |
# | 4. Grid | Injects controlled faults and runs 10 estimators (2 baselines, electrical twin, proposed twin, 6 ablations) | `results/shards/` |
# | 5. Analysis | Accuracy, calibration, response curves, statistical tests | `figures/`, `tables/` |
# | 6. Conformity | EU A to G grades under uncertainty: decision rules, population headline, decision-sufficient metering | `figures/`, `tables/` |
# | 7. Attribution | Shapley games U (uncertainty), M (metering value per euro), E (error, validated against injected faults) | `figures/`, `tables/` |
# | 8. Provenance | W3C PROV-O evidence graph, competency queries, re-execution check | `prov/` |
#
# **Runtime:** Colab with an L4 GPU runtime. `RUN_MODE="full"` (30 seeds, up to 13,860 facility-years × 10 estimators) takes roughly 30 to 90 minutes, mostly on CPU cores; the GPU runs the 2-million-draw Monte Carlo of Result 2 and the 400,000-facility population study. `"quick"` takes about 5 minutes and is for checking that everything works.
#
# **Resuming after a disconnect:** everything is saved to Google Drive. Re-run all cells from the top: finished stages are skipped, and the experiment grid continues from the last saved shard.
#
# **Data honesty:** if a download fails, the notebook falls back to a clearly labelled *surrogate* dataset so that the pipeline still runs. Every figure produced from surrogate data carries a red "SURROGATE DATA" watermark, and `summary.json` records the source of every dataset. Do not publish results while any watermark is present.

# %%
#@title 0. Install dependencies (Colab)
import sys, subprocess, importlib
IN_COLAB = "google.colab" in sys.modules
def _ensure(pkg, pip_name=None):
    try:
        importlib.import_module(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_name or pkg], check=False)
for _p, _pip in [("rdflib", "rdflib>=7"), ("openpyxl", None), ("pyarrow", None), ("joblib", None), ("requests", None)]:
    _ensure(_p, _pip)
print("Running in Colab:", IN_COLAB)

# %%
#@title 1. Configuration
RUN_MODE = "full"  #@param ["full", "quick"]
DRIVE_ROOT = "/content/drive/MyDrive/DCFidelity"  #@param {type:"string"}
#@markdown Stages listed here are recomputed even if a checkpoint exists, e.g. `["grid"]`.
FORCE_RERUN_STAGES = []
#@markdown NLR ESIF data: `auto` uses it if the files are in `raw/` or downloadable, and otherwise leaves ESIF out (no stand-in data); `exclude` always leaves it out; `require` stops if it is missing.
ESIF_MODE = "auto"  #@param ["auto", "exclude", "require"]
#@markdown Year used for weather, grid carbon intensity and simulated facilities.
YEAR = 2023  #@param {type:"integer"}

import os, json, time, math, hashlib, pickle, logging, warnings, itertools, platform, shutil, re, io, zipfile
from pathlib import Path
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from scipy import stats
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

QUICK = RUN_MODE == "quick"
CFG = dict(
    RUN_MODE=RUN_MODE,
    YEAR=YEAR,
    FREQ="15min",
    DT_H=0.25,                       # hours per interval
    N_SEEDS=2 if QUICK else 30,      # seeds per (facility, topology, fault, severity)
    N_MC=1000 if QUICK else 4000,    # Monte Carlo samples per estimate
    N_POP=20000 if QUICK else 400000,  # synthetic facility population for the headline result
    N_JOBS=None,                     # None = all CPU cores
    SHARD_SIZE=100 if QUICK else 300,
    METER_CLASS={"INC": 0.5, "UPS_IN": 1.0, "IT": 1.0, "MECH": 1.0, "AUX": 2.0, "HEAT": 3.0, "WATER": 2.0},  # accuracy class, %
    DRIFT_PCT_PER_YR=0.25,           # 1-sigma drift rate of a meter gain, % per year
    READ_NOISE=0.003,                # relative noise per reading
    EF_REL_UNC_HOURLY=0.05,          # relative 1-sigma systematic uncertainty of hourly grid EF
    EF_REL_UNC_ANNUAL=0.10,          # ... of a single annual-average EF
    PUE_EDGES=[1.15, 1.25, 1.35, 1.5, 1.7, 1.9],   # proposed EU label, Annex I Table 1 (Council doc ST 13444/26 ADD 1)
    WUE_EDGES=[0.1, 0.2, 0.4, 0.6, 0.8, 1.0],      # Annex I Table 2; unit assumed L/kWh (= m3/MWh)
    GRADES=list("ABCDEFG"),
    MASTER_SEED=20261122,
    CODE_VERSION="2026-11-24-final",      # bump to invalidate checkpoints after a code change
)

# ---------------- paths & Drive ----------------
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    ROOT = Path(DRIVE_ROOT)
else:
    ROOT = Path(os.environ.get("DCF_ROOT", "./DCFidelity")).resolve()
DIRS = {k: ROOT / k for k in ["raw", "interim", "results", "results/shards", "figures", "tables", "prov", "logs"]}
for d in DIRS.values():
    d.mkdir(parents=True, exist_ok=True)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s",
                    handlers=[logging.FileHandler(DIRS["logs"] / "run.log"), logging.StreamHandler(sys.stdout)], force=True)
log = logging.getLogger("dcf")
for _noisy in ("fontTools", "matplotlib", "urllib3", "PIL"):
    logging.getLogger(_noisy).setLevel(logging.WARNING)

try:
    import torch
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
except Exception:
    torch, DEVICE = None, "cpu"
N_JOBS = CFG["N_JOBS"] or max(1, (os.cpu_count() or 2))
log.info(f"ROOT={ROOT} | mode={RUN_MODE} | device={DEVICE} | cpu jobs={N_JOBS}")
GPU = torch is not None and getattr(DEVICE, "type", "cpu") == "cuda"
if GPU:
    log.info(f"GPU: {torch.cuda.get_device_name(0)}")
CFG_HASH = hashlib.sha256(json.dumps(CFG, sort_keys=True, default=str).encode()).hexdigest()[:12]

# %%
#@title 2. Checkpointing, provenance log and I/O helpers
MANIFEST_PATH = ROOT / "manifest.json"
PROV_EVENTS = DIRS["prov"] / "events.jsonl"

def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")

def atomic_write_bytes(path, data: bytes):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)

def save_json(obj, path):
    atomic_write_bytes(path, json.dumps(obj, indent=2, default=str).encode())

def load_json(path, default=None):
    p = Path(path)
    if not p.exists():
        return default
    return json.loads(p.read_text())

def save_pickle(obj, path):
    atomic_write_bytes(path, pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))

def load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)

def save_parquet(df, path):
    path = Path(path); tmp = path.with_suffix(".tmp.parquet")
    df.to_parquet(tmp, index=True); os.replace(tmp, path)

def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def prov_event(kind, **kw):
    """Append-only provenance event log (survives disconnects); turned into PROV-O at the end."""
    rec = dict(kind=kind, time=now_iso(), cfg_hash=CFG_HASH, **kw)
    with open(PROV_EVENTS, "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")

def manifest():
    return load_json(MANIFEST_PATH, {})

def data_sig():
    """Fingerprint of which data sources are real vs surrogate; checkpoints made under another signature are recomputed."""
    st = {k: v.get("status") for k, v in sorted(DATA_SOURCES.items())}
    return hashlib.sha256(json.dumps(st).encode()).hexdigest()[:10]

def stage_done(name):
    m = manifest().get(name)
    if name in FORCE_RERUN_STAGES or not m:
        return False
    if m.get("data_sig") not in (None, data_sig()):
        log.info(f"stage '{name}' was computed with different data sources; recomputing")
        return False
    if m.get("cfg_hash") != CFG_HASH:
        log.info(f"stage '{name}' was computed with a different configuration or code version; recomputing")
        return False
    return all((ROOT / o).exists() for o in m.get("outputs", []))

def run_stage(name, fn, outputs, used=(), params=None, mark_done_if=None):
    """Run a stage once; skip on resume if its outputs exist. Records a PROV activity."""
    if stage_done(name):
        log.info(f"[skip] stage '{name}' already complete")
        return
    t0 = now_iso(); tic = time.time()
    log.info(f"[run ] stage '{name}' ...")
    meta = fn()
    meta = meta if isinstance(meta, dict) else {}
    m = manifest()
    outs = [str(o) for o in outputs]
    if mark_done_if is None or mark_done_if():
        m[name] = dict(outputs=outs, finished=now_iso(), seconds=round(time.time() - tic, 1), meta=meta, data_sig=data_sig() if name != "data" else None, cfg_hash=CFG_HASH)
    else:
        m.pop(name, None); log.warning(f"stage '{name}' finished but is not marked complete (it will be retried on the next run)")
    save_json(m, MANIFEST_PATH)
    gen = [dict(path=o, sha256=sha256_file(ROOT / o)) for o in outs if (ROOT / o).is_file()]
    prov_event("activity", name=name, started=t0, ended=now_iso(), used=list(used), generated=gen, params=params or {}, meta=meta)
    log.info(f"[done] stage '{name}' in {time.time() - tic:.1f}s")

def rng_for(*keys):
    """Deterministic RNG from any keys: identical numbers after a resume."""
    h = hashlib.sha256(("|".join(map(str, keys)) + str(CFG["MASTER_SEED"])).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))

DATA_SOURCES = load_json(DIRS["interim"] / "data_sources.json", {})
def set_source(key, status, **kw):
    DATA_SOURCES[key] = dict(status=status, **kw)
    save_json(DATA_SOURCES, DIRS["interim"] / "data_sources.json")

def any_surrogate():
    return any(v.get("status") == "surrogate" for v in DATA_SOURCES.values())

# %%
#@title 3. Publication figure style
OKABE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]
METHOD_STYLE = {
    "B0": dict(label="B0 naive", color="#7f7f7f"),
    "B1": dict(label="B1 GUM nameplate", color="#E69F00"),
    "B2": dict(label="B2 twin, electrical only", color="#56B4E9"),
    "P": dict(label="Proposed twin", color="#0072B2"),
    "P-flat": dict(label="Proposed, flat priors", color="#CC79A7"),
    "P-noalign": dict(label="Proposed, no alignment", color="#009E73"),
    "P-norobust": dict(label="Proposed, no gross-error test", color="#D55E00"),
    "P-cert": dict(label="Proposed, certificates trusted", color="#882255"),
    "P-heat": dict(label="Proposed, thermal balance always on", color="#000000"),
    "P-water": dict(label="Proposed + water balance", color="#44AA99"),
}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "legend.fontsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.grid": True, "grid.alpha": 0.25, "grid.linewidth": 0.5,
    "figure.dpi": 130, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
    "axes.prop_cycle": matplotlib.cycler(color=OKABE), "lines.linewidth": 1.4, "pdf.fonttype": 42, "ps.fonttype": 42,
})
W1, W2 = 3.54, 7.48   # single / double column width in inches (90 mm / 190 mm)

def savefig(fig, name, show=True):
    if any_surrogate():
        fig.text(0.5, 0.5, "SURROGATE DATA", color="red", alpha=0.18, fontsize=34, ha="center", va="center",
                 rotation=25, transform=fig.transFigure, zorder=100)
    for ext in ("pdf", "png"):
        fig.savefig(DIRS["figures"] / f"{name}.{ext}")
    prov_event("figure", name=name, path=f"figures/{name}.pdf")
    if show:
        plt.show()
    plt.close(fig)

def save_table(df, name, caption="", float_fmt="%.3f", index=False):
    df.to_csv(DIRS["tables"] / f"{name}.csv", index=index)
    try:
        tex = df.to_latex(index=index, float_format=lambda x: float_fmt % x, escape=True, caption=caption, label=f"tab:{name}")
        tex = tex.replace("\\toprule", "\\toprule").replace("\\begin{table}", "\\begin{table}[t]\n\\centering\\small")
        (DIRS["tables"] / f"{name}.tex").write_text(tex)
    except Exception as e:
        log.warning(f"LaTeX export failed for {name}: {e}")
    prov_event("table", name=name, path=f"tables/{name}.csv")
    return df

def grade_of(x, edges):
    """EU label grade index 0..6 (A..G); a value equal to an upper limit stays in the better class."""
    return np.searchsorted(np.asarray(edges), np.asarray(x), side="left")

def grade_letter(i):
    return np.asarray(CFG["GRADES"])[np.asarray(i)]
