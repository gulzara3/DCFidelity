# %% [markdown]
# ## Stage 4: The fault-injection experiment grid (resumable)
# 6 or 7 facilities (with ESIF) × 2 metering topologies × 33 fault/severity cells × `N_SEEDS` seeds, each scored for 10 estimators and up to 3 metrics. Every chunk of tasks is written to its own Parquet shard on Drive as soon as it finishes. After a disconnect, re-running this cell skips the shards that exist. Every task's random numbers derive from its keys, so a resumed run gives identical results.

# %%
#@title 15. Run the grid (parallel over CPU cores, checkpointed per chunk)
from joblib import Parallel, delayed

def build_tasks():
    return [(fac, topo, fault, float(sev), seed) for fac in FAC for topo in ("A", "B")
            for fault, sevs in FAULTS.items() for sev in sevs for seed in range(CFG["N_SEEDS"])]

def _chunk_path(i):
    d = DIRS["results/shards"] / f"data_{data_sig()}_cfg_{CFG_HASH}"; d.mkdir(exist_ok=True)   # shards are tied to the data sources AND code/config version
    return d / f"chunk_{i:05d}.parquet"

def run_chunk(i, chunk, fac_path, out_path, methods=None, method_kw=None):
    fac = load_pickle(fac_path); rows = []
    for t in chunk:
        rows += run_task(t, fac[t[0]], methods=methods, method_kw=method_kw)
    df = pd.DataFrame(rows); tmp = str(out_path) + ".tmp"
    df.to_parquet(tmp, index=False); os.replace(tmp, out_path)
    return i, len(df)

def stage_grid(methods=None, method_kw=None, path_fn=None, label="grid"):
    tasks = build_tasks(); CH = 12 if QUICK else 16; path_fn = path_fn or _chunk_path
    chunks = [tasks[i: i + CH] for i in range(0, len(tasks), CH)]
    todo = [(i, c) for i, c in enumerate(chunks) if not path_fn(i).exists()]
    log.info(f"{label}: {len(tasks)} tasks in {len(chunks)} chunks; {len(chunks) - len(todo)} already on Drive, {len(todo)} to run on {N_JOBS} workers")
    local = Path("/content/fac_local.pkl") if IN_COLAB else DIRS["interim"] / "facilities.pkl"
    if IN_COLAB:
        shutil.copy(DIRS["interim"] / "facilities.pkl", local)
    tic = time.time(); done = 0
    batch = max(N_JOBS * 4, 8)
    for b in range(0, len(todo), batch):   # batches, so progress is logged and Drive gets steady writes
        part = todo[b: b + batch]
        if N_JOBS > 1:
            Parallel(n_jobs=N_JOBS, backend="loky")(delayed(run_chunk)(i, c, str(local), str(path_fn(i)), methods, method_kw) for i, c in part)
        else:
            for i, c in part:
                run_chunk(i, c, str(local), str(path_fn(i)), methods, method_kw)
        done += len(part); el = time.time() - tic
        log.info(f"{label}: {done}/{len(todo)} chunks this session | {el / 60:.1f} min elapsed | ETA {(len(todo) - done) * el / max(done, 1) / 60:.1f} min")
    shards = [path_fn(i) for i in range(len(chunks))]
    grid = pd.concat([pd.read_parquet(p) for p in shards], ignore_index=True)
    grid.to_parquet(DIRS["results"] / f"{label}.parquet", index=False)
    return dict(tasks=len(tasks), rows=len(grid), minutes=round((time.time() - tic) / 60, 1))

run_stage("grid", lambda: stage_grid(methods=METHODS), outputs=["results/grid.parquet"], params=dict(n_seeds=CFG["N_SEEDS"], n_mc=CFG["N_MC"], methods=METHODS, faults=FAULTS))
GRID = pd.read_parquet(DIRS["results"] / "grid.parquet")
ALL_METHODS = [m for m in METHOD_STYLE if m in set(GRID.method)]
print(GRID.shape, ALL_METHODS)
