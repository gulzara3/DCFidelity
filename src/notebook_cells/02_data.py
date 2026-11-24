# %% [markdown]
# ## Stage 1: Data acquisition
# All downloads are cached on Drive under `raw/` and fingerprinted with SHA-256 for the provenance graph.
#
# | Source | Use | Access |
# |---|---|---|
# | NLR (formerly NREL) ESIF HPC data centre PUE data (data.nlr.gov submission 300, DOI 10.7799/3015212, CC BY 4.0) | Real facility: IT, cooling, HVAC, pump, plug/light power, reported PUE, weather | Direct Parquet URLs on data.nlr.gov, then data.nrel.gov, then landing-page discovery |
# | ORNL *Frontier HPC & Facility Data* (Figshare 24391240, CC BY 4.0; Sun et al., *Sci. Data* 2024) | Real facility: compute and accessory power, coolant flows and temperatures, waste heat | Figshare public API |
# | Open-Meteo historical archive | Hourly weather for the simulated EU facilities | Public API, no key |
# | Energy-Charts (Fraunhofer ISE) `public_power` | Hourly generation mix for DE, ES, SE, IT, converted to carbon intensity | Public API, no key; 2 requests/min |
#
# If any download fails, put the file in `raw/` manually under the same name and re-run; the cache is checked first.

# %%
#@title 4. Download helpers and sources
import requests
HTTP = requests.Session()
HTTP.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36 DCFidelity-research/1.1",
                     "Accept": "*/*"})

# NREL was renamed the National Laboratory of the Rockies (NLR) on 1 Dec 2025; data.nrel.gov stopped answering and the
# same files are served from data.nlr.gov (DOI 10.7799/3015212). Both hosts are tried, the new one first.
ESIF_HOSTS = ["https://data.nlr.gov", "https://data.nrel.gov"]
ESIF_FILES = {
    "esif_power.parquet": "/system/files/300/1757103411-esif.influx.buildingData.PUE.combined.parquet",
    "esif_weather.parquet": "/system/files/300/1757105566-esif.influx.buildingData.outside.combined_2.parquet",
    "esif_README.md": "/system/files/300/1769711385-README.md",
}
ESIF_CSV_ZIPS = {   # same data as zipped CSV, used if the Parquet files cannot be fetched
    "esif_power.parquet": "/system/files/300/1757105566-esif.influx.buildingData.PUE.combined.csv.zip",
    "esif_weather.parquet": "/system/files/300/1757105566-esif.influx.buildingData.outside.combined.csv.zip",
}
ESIF_LANDINGS = [h + "/submissions/300" for h in ESIF_HOSTS]
FRONTIER_FIGSHARE = 24391240
SITES = {   # simulated EU reference facilities: archetype, location, Energy-Charts country
    "SIM-EVAP-FRA": dict(archetype="AIR_CHW_EVAP", lat=50.11, lon=8.68, zone="de", city="Frankfurt"),
    "SIM-HYB-MAD": dict(archetype="HYBRID_ADIABATIC", lat=40.42, lon=-3.70, zone="es", city="Madrid"),
    "SIM-LIQ-STO": dict(archetype="LIQ_DRY", lat=59.33, lon=18.07, zone="se", city="Stockholm"),
    "SIM-ECON-MIL": dict(archetype="AIR_ECON", lat=45.46, lon=9.19, zone="it", city="Milan"),
    # near-boundary site: adiabatic set-point tuned so annual WUE sits 2.5% above the 0.4 L/kWh class limit (tests WUE grading)
    "SIM-HYB-PAR": dict(archetype="HYBRID_ADIABATIC", lat=48.86, lon=2.35, zone="fr", city="Paris", wue_target=0.41),
}
REAL_EF_ZONE = "de"   # real US facilities are scored under the German 2023 hourly grid as a common EU reference

_HOST_OK = {}
def host_ok(url):
    """Fast reachability probe per host so an offline source falls back immediately instead of retrying for minutes."""
    host = re.sub(r"^https?://([^/]+).*$", r"\1", url)
    if host not in _HOST_OK:
        try:
            HTTP.head(f"https://{host}", timeout=15, allow_redirects=True); _HOST_OK[host] = True
        except requests.exceptions.ConnectionError:
            _HOST_OK[host] = False
        except Exception:
            _HOST_OK[host] = True
        if not _HOST_OK[host]:
            log.warning(f"host {host} unreachable from this runtime")
    return _HOST_OK[host]

def download(url, dest, retries=4, timeout=120):
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0:
        return dict(url=url, path=str(dest.relative_to(ROOT)), sha256=sha256_file(dest), bytes=dest.stat().st_size, cached=True)
    if not host_ok(url):
        raise RuntimeError(f"host unreachable: {url}")
    last = None
    for k in range(retries):
        try:
            with HTTP.get(url, stream=True, timeout=timeout) as r:
                if r.status_code == 429:
                    wait = int(r.headers.get("Retry-After", 35)); log.info(f"429, waiting {wait}s"); time.sleep(wait); continue
                r.raise_for_status()
                tmp = dest.with_suffix(dest.suffix + ".part")
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
                os.replace(tmp, dest)
            info = dict(url=url, path=str(dest.relative_to(ROOT)), sha256=sha256_file(dest), bytes=dest.stat().st_size,
                        retrieved=now_iso(), cached=False)
            prov_event("download", **info)
            return info
        except Exception as e:
            last = e; time.sleep(3 * (k + 1))
    raise RuntimeError(f"download failed: {url}: {last}")

def get_json(url, params=None, retries=5, timeout=120):
    if not host_ok(url):
        raise RuntimeError(f"host unreachable: {url}")
    last = None
    for k in range(retries):
        try:
            r = HTTP.get(url, params=params, timeout=timeout)
            if r.status_code == 429:
                wait = int(r.headers.get("Retry-After", 35)); log.info(f"429 from {url}; waiting {wait}s"); time.sleep(wait); continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            last = e; time.sleep(4 * (k + 1))
    raise RuntimeError(f"GET failed: {url} {params}: {last}")

# ---------- NREL ESIF ----------
def _csvzip_to_parquet(zpath, dest):
    with zipfile.ZipFile(zpath) as z:
        name = next(n for n in z.namelist() if n.lower().endswith(".csv"))
        df = pd.read_csv(z.open(name))
    df.to_parquet(dest, index=False)

def fetch_esif():
    out = {}; errors = []
    if ESIF_MODE == "exclude":
        set_source("esif", "excluded", reason="ESIF_MODE='exclude'"); return out
    patterns = {"esif_power.parquet": "PUE.combined", "esif_weather.parquet": "outside.combined"}
    for name, path in ESIF_FILES.items():
        dest = DIRS["raw"] / name
        if not dest.exists() and name in patterns:   # files uploaded by hand under their original NLR names
            hits = sorted(p for p in DIRS["raw"].glob(f"*{patterns[name]}*") if p.suffix in (".parquet", ".zip"))
            for h in sorted(hits, key=lambda p: p.suffix != ".parquet"):
                try:
                    if h.suffix == ".parquet":
                        shutil.copy(h, dest)
                    else:
                        _csvzip_to_parquet(h, dest)
                    log.info(f"ESIF: using manually provided file {h.name} -> {name}"); break
                except Exception as e:
                    errors.append(f"manual file {h.name}: {e}")
        if dest.exists() and dest.stat().st_size > 0:
            out[name] = download("cached", dest); continue
        got = None
        for host in ESIF_HOSTS:   # 1) direct Parquet URL on each host
            try:
                got = download(host + path, dest); break
            except Exception as e:
                errors.append(f"{host}{path}: {type(e).__name__}: {e}")
        if got is None and name in ESIF_CSV_ZIPS:   # 2) zipped CSV on each host
            for host in ESIF_HOSTS:
                try:
                    zinfo = download(host + ESIF_CSV_ZIPS[name], DIRS["raw"] / (name + ".csv.zip"))
                    _csvzip_to_parquet(DIRS["raw"] / (name + ".csv.zip"), dest); got = dict(zinfo, converted_to=name); break
                except Exception as e:
                    errors.append(f"{host}{ESIF_CSV_ZIPS[name]}: {type(e).__name__}: {e}")
        if got is None and name.endswith(".parquet"):   # 3) discover links on the landing pages (file names can change)
            key = "PUE" if "power" in name else "outside"
            for landing in ESIF_LANDINGS:
                try:
                    r = HTTP.get(landing, timeout=60); r.raise_for_status(); base = landing.split("/submissions")[0]
                    hrefs = set(re.findall(r'href=["\']([^"\']+)["\']', r.text)) | set(re.findall(r"https?://[^\"'\s<>]+", r.text))
                    cand = sorted(h for h in hrefs if key in h and (".parquet" in h or ".csv.zip" in h))
                    for h in sorted(cand, key=lambda x: ".parquet" not in x):
                        url = h if h.startswith("http") else base + h
                        try:
                            if ".parquet" in url:
                                got = download(url, dest)
                            else:
                                zinfo = download(url, DIRS["raw"] / (name + ".csv.zip")); _csvzip_to_parquet(DIRS["raw"] / (name + ".csv.zip"), dest); got = zinfo
                            break
                        except Exception as e:
                            errors.append(f"{url}: {type(e).__name__}: {e}")
                    if got:
                        break
                    errors.append(f"{landing}: page loaded ({len(r.text)} chars) but no '{key}' file link found")
                except Exception as e:
                    errors.append(f"{landing}: {type(e).__name__}: {e}")
        if got is not None:
            out[name] = got
        elif name.endswith(".parquet"):
            prov_event("download_failed", dataset="esif", file=name, errors=errors[-8:])
            log.error("NLR/NREL ESIF download failed. Last errors:\n  " + "\n  ".join(errors[-6:]))
            print(ESIF_MANUAL_HELP)
            if ESIF_MODE == "require":
                raise RuntimeError("ESIF_MODE='require' but the ESIF files could not be obtained (see instructions above).")
            log.warning("ESIF_MODE='auto': ESIF is left out of this run (no stand-in data is used). Frontier remains the real-facility test bed.")
            set_source("esif", "excluded", reason=" | ".join(errors[-6:])[:1500])
            return out
    set_source("esif", "downloaded", files=out, licence="CC BY 4.0", doi="10.7799/3015212",
               citation="Clark & Strelka (2025) NLR HPC Facility Power Usage Effectiveness (PUE) Data, NLR Data Catalog, doi:10.7799/3015212")
    return out

ESIF_MANUAL_HELP = f"""
==================================================================================================
ESIF could not be downloaded automatically (data.nlr.gov may block scripted downloads).
One-time manual fix, about 2 minutes:
  1. In your browser open  https://data.nlr.gov/submissions/300
  2. Download 'ESIF DC Power Metrics Timeseries Data (Parquet)'  (104.6 MB)
     and 'ESIF DC Outside Weather Station Timeseries Data (Parquet)' (56.1 MB)
  3. Upload them to Google Drive folder:  {DIRS['raw']}
     (original names are detected automatically; or rename to esif_power.parquet and esif_weather.parquet)
  4. Re-run the notebook from the top. Every stage built on the surrogate is recomputed automatically.
==================================================================================================
"""

# ---------- ORNL Frontier (Figshare) ----------
def fetch_frontier():
    dest = DIRS["raw"] / "frontier_facility.xlsx"
    try:
        if not dest.exists():
            meta = get_json(f"https://api.figshare.com/v2/articles/{FRONTIER_FIGSHARE}")
            files = meta.get("files", [])
            xl = [f for f in files if f["name"].lower().endswith((".xlsx", ".xls"))] or files
            info = download(xl[0]["download_url"], dest)
            info["figshare_title"] = meta.get("title"); info["figshare_version"] = meta.get("version")
        else:
            info = download("cached", dest)
        set_source("frontier", "downloaded", file=info, licence="CC BY 4.0",
                   citation="Sun et al. (2024) Energy dataset of Frontier supercomputer for waste heat recovery, Sci. Data 11:1077; Figshare 24391240")
    except Exception as e:
        log.error(f"Frontier download failed: {e}. Using SURROGATE data.")
        set_source("frontier", "surrogate", reason=str(e)); info = {}
    return info

# ---------- Open-Meteo weather ----------
_MEMO = {}
def fetch_weather(name, lat, lon):
    dest = DIRS["raw"] / f"weather_{name}_{YEAR}.parquet"
    if dest.exists():
        return pd.read_parquet(dest)
    if ("wx", name) in _MEMO:
        return _MEMO[("wx", name)]
    try:
        js = get_json("https://archive-api.open-meteo.com/v1/archive",
                      params=dict(latitude=lat, longitude=lon, start_date=f"{YEAR}-01-01", end_date=f"{YEAR}-12-31",
                                  hourly="temperature_2m,relative_humidity_2m", timezone="UTC"))
        df = pd.DataFrame({"T_db": js["hourly"]["temperature_2m"], "RH": np.asarray(js["hourly"]["relative_humidity_2m"], float) / 100},
                          index=pd.to_datetime(js["hourly"]["time"], utc=True))
        save_parquet(df, dest)
        set_source(f"weather_{name}", "downloaded", url="https://archive-api.open-meteo.com/v1/archive", lat=lat, lon=lon)
        prov_event("download", url="open-meteo archive", path=str(dest.relative_to(ROOT)), sha256=sha256_file(dest))
        return df
    except Exception as e:
        log.error(f"Weather for {name} failed: {e}. SURROGATE climate used.")
        set_source(f"weather_{name}", "surrogate", reason=str(e))
        _MEMO[("wx", name)] = surrogate_weather(lat); return _MEMO[("wx", name)]

CLIMATE_NORMALS = {  # annual mean, seasonal amplitude, diurnal amplitude (deg C): used only by the surrogate fallback
    50.11: (10.5, 9.5, 5.0), 40.42: (15.0, 10.5, 7.0), 59.33: (7.5, 10.0, 4.0), 45.46: (13.5, 11.0, 5.0), 48.86: (12.5, 8.0, 5.0), 35.93: (14.5, 10.5, 6.0)}

def surrogate_weather(lat):
    idx = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31 23:00", freq="h", tz="UTC")
    r = rng_for("weather", lat); doy = idx.dayofyear.values; hr = idx.hour.values
    mean, amp, damp = CLIMATE_NORMALS.get(lat, (28 - 0.45 * abs(lat), 6 + 0.12 * abs(lat), 5.0))
    syn = np.repeat(np.convolve(r.normal(0, 1, len(idx) // 24 + 10), np.ones(4) / 2, mode="same")[: len(idx) // 24 + 1], 24)[: len(idx)]
    T = mean + amp * np.sin(2 * np.pi * (doy - 110) / 365) + damp * np.sin(2 * np.pi * (hr - 9) / 24) + 2.5 * syn
    RH = np.clip(0.72 - 0.015 * (T - 12) + r.normal(0, 0.06, len(idx)), 0.12, 1.0)
    return pd.DataFrame({"T_db": T, "RH": RH}, index=idx)

# ---------- Energy-Charts generation mix -> carbon intensity ----------
# Life-cycle emission factors, gCO2e/kWh: IPCC AR5 WGIII Annex III medians where available.
# Lignite, oil, waste and "others" are not given there; the values below are assumptions (flagged in Table S1).
EF_LIFECYCLE = [("lignite", 1100.0), ("brown coal", 1100.0), ("hard coal", 820.0), ("coal", 820.0), ("gas", 490.0),
                ("oil", 650.0), ("biomass", 230.0), ("waste", 400.0), ("geothermal", 38.0), ("nuclear", 12.0),
                ("wind offshore", 12.0), ("wind onshore", 11.0), ("wind", 11.0), ("solar", 48.0), ("hydro", 24.0),
                ("others", 500.0), ("other", 500.0)]
EF_ASSUMED = {"lignite", "brown coal", "oil", "waste", "others", "other"}
EXCLUDE = ("load", "residual", "share", "trading", "import", "export", "consumption", "pumped storage", "battery", "total")

def ef_for(name):
    n = name.lower()
    if any(x in n for x in EXCLUDE):
        return None
    for key, v in EF_LIFECYCLE:
        if key in n:
            return v
    return None

def parse_energy_charts(js):
    if "unix_seconds" in js:   # v1 columnar
        idx = pd.to_datetime(np.asarray(js["unix_seconds"]), unit="s", utc=True)
        cols = {pt["name"]: pd.to_numeric(pd.Series(pt["data"]), errors="coerce").values for pt in js["production_types"]}
        return pd.DataFrame(cols, index=idx)
    names = {s["id"]: s["name"] for s in js["series"]}   # v2 envelope
    rows = [{names.get(k, k): v for k, v in rec["values"].items()} | {"ts": rec["timestamp"]} for rec in js["data"]]
    df = pd.DataFrame(rows); df.index = pd.to_datetime(df.pop("ts"), utc=True)
    return df.apply(pd.to_numeric, errors="coerce")

def fetch_carbon_intensity(zone):
    dest = DIRS["raw"] / f"ef_{zone}_{YEAR}.parquet"
    if dest.exists():
        return pd.read_parquet(dest)["EF"]
    if ("ef", zone) in _MEMO:
        return _MEMO[("ef", zone)]
    try:
        frames = []
        try:   # one request for the whole year (rate limit: 2/min)
            js = get_json("https://api.energy-charts.info/public_power", params=dict(country=zone, start=f"{YEAR}-01-01T00:00Z", end=f"{YEAR}-12-31T23:45Z"), timeout=300)
            frames.append(parse_energy_charts(js))
        except Exception as e:
            if not host_ok("https://api.energy-charts.info"):
                raise
            log.warning(f"Energy-Charts full-year request failed for {zone} ({e}); fetching month by month")
            for m in range(1, 13):
                s = pd.Timestamp(YEAR, m, 1, tz="UTC"); e_ = s + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23, minutes=45)
                js = get_json("https://api.energy-charts.info/v2/public_power", params=dict(country=zone, start=s.strftime("%Y-%m-%dT%H:%MZ"), end=e_.strftime("%Y-%m-%dT%H:%MZ")), timeout=300)
                frames.append(parse_energy_charts(js)); time.sleep(31)
        gen = pd.concat(frames).sort_index(); gen = gen[~gen.index.duplicated()]
        used = {c: ef_for(c) for c in gen.columns if ef_for(c) is not None}
        g = gen[list(used)].clip(lower=0).resample("h").mean()
        ef = (g * pd.Series(used)).sum(axis=1) / g.sum(axis=1).replace(0, np.nan)
        ef = ef.interpolate(limit_direction="both").rename("EF")
        save_parquet(ef.to_frame(), dest)
        set_source(f"ef_{zone}", "downloaded", url="https://api.energy-charts.info/public_power", country=zone,
                   production_types=used, method="production-based life-cycle intensity (not flow-traced)")
        prov_event("download", url=f"energy-charts public_power {zone}", path=str(dest.relative_to(ROOT)), sha256=sha256_file(dest))
        time.sleep(31)
        return ef
    except Exception as e:
        log.error(f"Carbon intensity for {zone} failed: {e}. SURROGATE EF used.")
        set_source(f"ef_{zone}", "surrogate", reason=str(e))
        _MEMO[("ef", zone)] = surrogate_ef(zone); return _MEMO[("ef", zone)]

def surrogate_ef(zone):
    idx = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31 23:00", freq="h", tz="UTC")
    base = dict(de=380, es=160, se=35, it=300, fr=60, us=420).get(zone, 300); r = rng_for("ef", zone)
    hr = idx.hour.values; doy = idx.dayofyear.values
    solar = np.clip(np.sin(np.pi * (hr - 6) / 12), 0, None) * (0.6 + 0.4 * np.sin(2 * np.pi * (doy - 80) / 365))
    wind = np.convolve(r.normal(0, 1, len(idx)), np.ones(36) / 36, mode="same")
    ef = base * (1 - 0.25 * solar - 0.18 * wind + 0.08 * np.cos(2 * np.pi * doy / 365))
    return pd.Series(np.clip(ef, 0.2 * base, None), index=idx, name="EF")

def stage_data():
    fetch_esif(); fetch_frontier()
    for name, s in SITES.items():
        fetch_weather(name, s["lat"], s["lon"])
    fetch_weather("FRONTIER", 35.93, -84.31)
    for z in sorted({s["zone"] for s in SITES.values()} | {REAL_EF_ZONE}):
        fetch_carbon_intensity(z)
    return {k: v["status"] for k, v in DATA_SOURCES.items()}

# in ESIF_MODE='auto' an excluded ESIF is retried on every run, so files dropped into raw/ later are picked up automatically
run_stage("data", stage_data, outputs=["interim/data_sources.json"],
          mark_done_if=lambda: not any_surrogate() and (ESIF_MODE != "auto" or DATA_SOURCES.get("esif", {}).get("status") != "excluded"))
if any_surrogate():
    print("\n*** WARNING: at least one source fell back to SURROGATE data (see table below). Results are for pipeline testing only. ***\n"
          "Fix network access or place the files in raw/ and re-run; every stage built on surrogate data will then be recomputed automatically.\n")
DATA_SOURCES = load_json(DIRS["interim"] / "data_sources.json", {})
display_df = pd.DataFrame([(k, v["status"]) for k, v in DATA_SOURCES.items()], columns=["dataset", "status"])
print(display_df.to_string(index=False))
