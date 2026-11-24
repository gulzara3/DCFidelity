# %% [markdown]
# ## Stage 2: Facilities with known truth
# * **Real facilities.** NLR (formerly NREL) ESIF (optional, see `ESIF_MODE`) and ORNL Frontier are cleaned and used as the reference truth. Faults are later injected *relative to* this cleaned record (a semi-synthetic design, the standard approach when no independent reference meter exists). ESIF has no heat meter, so its heat-meter channel is semi-synthetic (heat capture ratio 0.92, from NREL's design requirement of at least 90% liquid capture) and flagged. Frontier's waste-heat channel is real.
# * **Simulated EU facilities.** Four archetypes with physics-based cooling, UPS losses, distribution losses and evaporative or adiabatic water use, driven by real 2023 weather and grid data. These give exact truth for PUE, WUE and CUE.
#
# All facilities are stored at 15-minute resolution. Power is in kW, water in litres per interval, and the emission factor (EF) in gCO2e/kWh.

# %%
#@title 5. Real facilities: NREL ESIF and ORNL Frontier
def ef_lookup(index, ef_hourly):
    """Map any timestamps onto the reference-year hourly EF by (day of year, hour) so that facilities from other years share the same grid."""
    ef = ef_hourly.sort_index()
    ef = ef[~((ef.index.month == 2) & (ef.index.day == 29))]
    arr = ef.values[: 365 * 24] if len(ef) >= 365 * 24 else np.resize(ef.values, 365 * 24)
    doy = np.clip(index.dayofyear.values - ((index.is_leap_year) & (index.dayofyear > 59)).astype(int), 1, 365)
    return arr[(doy - 1) * 24 + index.hour.values]

def wx_lookup(index, wx):
    w = wx.sort_index(); w = w[~((w.index.month == 2) & (w.index.day == 29))]
    n = 365 * 24; T = np.resize(w["T_db"].values, n); RH = np.resize(w["RH"].values, n)
    doy = np.clip(index.dayofyear.values - ((index.is_leap_year) & (index.dayofyear > 59)).astype(int), 1, 365)
    k = (doy - 1) * 24 + index.hour.values
    return T[k], RH[k]

def best_window(s, days=365, min_days=60):
    """Pick the 365-day window (whole days) with the best coverage; returns (start, end)."""
    cov = s.notna().resample("D").mean()
    if len(cov) <= days:
        return cov.index[0], cov.index[-1] + pd.Timedelta(days=1)
    roll = cov.rolling(days).sum()
    end = roll.idxmax()
    return end - pd.Timedelta(days=days - 1), end + pd.Timedelta(days=1)

def clean_series(s, max_ratio=5):
    s = s.astype(float).where(lambda x: x >= 0)
    med = s.rolling(96, center=True, min_periods=8).median()
    return s.where(~((s > max_ratio * med) & (med > 0)))

def surrogate_esif():
    idx = pd.date_range(f"{YEAR}-01-01", periods=400 * 96, freq="15min", tz="UTC"); r = rng_for("sur-esif")
    jobs = np.repeat(r.uniform(0.55, 0.95, len(idx) // 16 + 1), 16)[: len(idx)]
    it = 900 * np.convolve(jobs, np.ones(8) / 8, mode="same") + r.normal(0, 15, len(idx))
    T = 10 + 12 * np.sin(2 * np.pi * (idx.dayofyear.values - 110) / 365) + 6 * np.sin(2 * np.pi * (idx.hour.values - 9) / 24)
    df = pd.DataFrame(dict(it_power_kw=it, cooling_kw=6 + 0.004 * it * (1 + 0.04 * np.clip(T - 10, 0, None)), hvac_kw=14 + 0.1 * np.clip(T, 0, None),
                           pump_kw=10 + 0.006 * it, plug_and_light_kw=5 + r.normal(0, 0.3, len(idx))), index=idx)
    df["pue"] = df.sum(axis=1) / df["it_power_kw"]
    wx = pd.DataFrame(dict(outside_air_temp=T * 9 / 5 + 32, outside_air_humidity=40 + 10 * r.normal(size=len(idx))), index=idx)
    return df, wx

def load_esif():
    if DATA_SOURCES.get("esif", {}).get("status") == "downloaded":
        p = pd.read_parquet(DIRS["raw"] / "esif_power.parquet"); w = pd.read_parquet(DIRS["raw"] / "esif_weather.parquet")
        for d in (p, w):
            ts = d["ts"] if "ts" in d.columns else d.index
            d.index = pd.to_datetime(ts, utc=True, errors="coerce")
        p = p[~p.index.isna()].sort_index(); w = w[~w.index.isna()].sort_index()
    else:
        p, w = surrogate_esif()
    num = p.select_dtypes("number").drop(columns=[c for c in ["day"] if c in p.columns])
    dt_raw = num.index.to_series().diff().median()
    p15 = num.resample(CFG["FREQ"]).mean()
    for c in ["it_power_kw", "cooling_kw", "hvac_kw", "pump_kw", "plug_and_light_kw"]:
        p15[c] = clean_series(p15[c])
    a, b = best_window(p15["it_power_kw"])
    p15 = p15.loc[a: b - pd.Timedelta(CFG["FREQ"])]
    imputed = float(p15[["it_power_kw", "cooling_kw", "hvac_kw", "pump_kw", "plug_and_light_kw"]].isna().any(axis=1).mean())
    p15 = p15.interpolate(method="time", limit_direction="both")
    wnum = w.select_dtypes("number").resample(CFG["FREQ"]).mean().reindex(p15.index).interpolate(limit_direction="both")
    tf = wnum.get("outside_air_temp", pd.Series(50.0, index=p15.index)); rh = wnum.get("outside_air_humidity", pd.Series(40.0, index=p15.index))
    T = (tf.values - 32) * 5 / 9; RH = np.clip(rh.values / 100, 0.02, 1)
    r = rng_for("esif-heat")
    eta = 0.92 * (1 + 0.004 * np.convolve(r.normal(size=len(p15)), np.ones(24) / np.sqrt(24), mode="same"))
    df = pd.DataFrame(index=p15.index)
    df["IT"] = p15["it_power_kw"]; df["MECH"] = p15["cooling_kw"] + p15["hvac_kw"] + p15["pump_kw"]; df["AUX"] = p15["plug_and_light_kw"]
    df["UPS_LOSS"] = 0.0; df["UPS_IN"] = df["IT"]; df["DIST"] = 0.0
    df["TOTAL"] = df["IT"] + df["MECH"] + df["AUX"]; df["HEAT"] = eta * df["IT"]; df["WATER"] = np.nan
    df["T_db"], df["RH"] = T, RH
    df["EF"] = ef_lookup(df.index, fetch_carbon_intensity(REAL_EF_ZONE))
    pue_reported = float(p15["pue"].median()) if "pue" in p15 else np.nan
    pue_sum = float((df["TOTAL"].sum()) / df["IT"].sum())
    meta = dict(name="ESIF", kind="real", archetype="HPC warm-water liquid (real)", P_r=float(df["IT"].quantile(0.99)), has_ups_meter=False,
                has_aux=True, has_heat=True, heat_semisynthetic=True, has_water=False, eta_prior=0.92, eta_sigma=0.03,
                dist_mu=0.0, dist_sigma=0.0005, water_kind=None, zone=REAL_EF_ZONE, raw_interval=str(dt_raw),
                window=f"{df.index[0].date()} to {df.index[-1].date()}", truth_imputed_frac=imputed,
                pue_reported_median=pue_reported, pue_from_components=pue_sum, surrogate=DATA_SOURCES.get("esif", {}).get("status") != "downloaded")
    return df, meta

def surrogate_frontier():
    idx = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31 23:50", freq="10min", tz="UTC"); r = rng_for("sur-frontier")
    load = np.clip(0.6 + 0.25 * np.convolve(r.normal(size=len(idx)), np.ones(30) / 6, mode="same"), 0.25, 1)
    comp = 8 + 20 * load
    T = 15 + 11 * np.sin(2 * np.pi * (idx.dayofyear.values - 110) / 365)
    acc = 0.35 + 0.025 * comp * (1 + 0.03 * np.clip(T - 10, 0, None))
    heat = 0.93 * comp * (1 + 0.006 * r.normal(size=len(idx)))
    return pd.DataFrame({"Time": idx.tz_localize(None), "Computing Power (MW)": comp, "Accessory Power (MW)": acc,
                         "Total Power (MW)": comp + acc, "Total Waste Heat (MW)": heat, "PUE": (comp + acc) / comp})

def _find(cols, *must, avoid=()):
    for c in cols:
        lc = str(c).lower()
        if all(m in lc for m in must) and not any(a in lc for a in avoid):
            return c
    return None

HEAT_GATE = (0.5, 1.2)   # plausible heat-to-coolant / IT power ratio for a liquid-cooled system

def frontier_heat_channel(raw, cols, it_kw, scale):
    """Choose the heat-to-coolant channel for the thermal balance and test that it can close an energy balance.
    Candidates: a 'total/overall waste heat' column, the sum of the per-subloop waste-heat columns, and an independent
    flow x delta-T calculation from the subloop flows and supply/return temperatures. The candidate whose median ratio
    to IT power is plausible (and closest to 0.9) is used; if none is plausible the thermal constraint is dropped."""
    lc = {c: str(c).lower() for c in cols}
    def num(c):
        return pd.to_numeric(raw[c], errors="coerce").values.astype(float)
    def unit_scale(c):
        n = lc[c]
        return 1000.0 if "mw" in n else (1.0 if "kw" in n else scale)
    bad = ("rate", "%", "percent", "recover", "fraction", "ratio", "temp", "flow")
    waste = [c for c in cols if ("waste" in lc[c] or "heat" in lc[c]) and not any(b in lc[c] for b in bad)]
    tot = [c for c in waste if any(x in lc[c] for x in ("total", "overall", "sum"))]
    sub = [c for c in waste if c not in tot]
    cand = {}
    if tot:
        cand[f"column: {tot[0]}"] = num(tot[0]) * unit_scale(tot[0])
    if len(sub) >= 2:
        cand[f"sum of {len(sub)} subloop columns"] = np.nansum([num(c) * unit_scale(c) for c in sub], axis=0)
    elif len(sub) == 1:
        cand[f"column: {sub[0]}"] = num(sub[0]) * unit_scale(sub[0])
    flows = [c for c in cols if "flow" in lc[c]]; rets = [c for c in cols if "return" in lc[c]]
    sups = [c for c in cols if "supply" in lc[c]]
    if flows and sups and len(rets) == len(flows):
        f_ = flows[0].lower() if isinstance(flows[0], str) else ""
        k = 0.2637 if ("gpm" in f_ or "gal" in f_) else (1.161 if ("m3/h" in f_ or "m³/h" in f_) else (4.18 if "l/s" in f_ else 0.2637))
        ts = num(sups[0]); fdt = np.zeros(len(raw))
        for fc, rc in zip(sorted(flows, key=str), sorted(rets, key=str)):
            fdt = fdt + k * np.nan_to_num(num(fc)) * np.clip(np.nan_to_num(num(rc) - ts), 0, None)
        cand["flow x delta-T (water, rho*cp)"] = fdt
    ratios = {k_: float(np.nanmedian(v_ / np.where(it_kw > 0, it_kw, np.nan))) for k_, v_ in cand.items()}
    ok = {k_: r_ for k_, r_ in ratios.items() if HEAT_GATE[0] <= r_ <= HEAT_GATE[1]}
    chosen = min(ok, key=lambda k_: abs(ok[k_] - 0.9)) if ok else None
    meta = dict(candidates=ratios, chosen=chosen, gate=HEAT_GATE, gate_passed=chosen is not None)
    if chosen is None:
        log.warning(f"Frontier heat channel failed the energy-balance plausibility gate {HEAT_GATE}: median heat/IT ratios {ratios}. "
                    "The thermal constraint is dropped for Frontier.")
        return np.full(len(raw), np.nan), meta
    log.info(f"Frontier heat channel: {chosen} (median heat/IT = {ratios[chosen]:.3f}); all candidates: {ratios}")
    return cand[chosen], meta

def load_frontier():
    if DATA_SOURCES.get("frontier", {}).get("status") == "downloaded":
        xl = pd.ExcelFile(DIRS["raw"] / "frontier_facility.xlsx")
        sheet = next((s for s in xl.sheet_names if "frontier" in s.lower() or "2023" in s), None)
        if sheet is None:
            sheet = max(xl.sheet_names, key=lambda s: xl.parse(s, nrows=5).shape[1])
        raw = xl.parse(sheet)
        if raw.columns.astype(str).str.contains("Unnamed").mean() > 0.5:   # header on a later row
            hdr = raw.notna().sum(axis=1).idxmax(); raw = xl.parse(sheet, header=hdr + 1)
    else:
        raw = surrogate_frontier()
    cols = list(raw.columns); print("Frontier columns:", cols)
    c_time = _find(cols, "time") or _find(cols, "date") or cols[0]
    c_comp = _find(cols, "comput") or _find(cols, "hpc", "power") or _find(cols, "it", "power")
    c_acc = _find(cols, "accessor") or _find(cols, "cooling", "power")
    c_tot = _find(cols, "total", "power")
    c_pue = _find(cols, "pue")
    if c_comp is None or c_acc is None:
        raise ValueError(f"Could not identify Frontier power columns in {cols}; edit load_frontier() mapping")
    t_idx = pd.to_datetime(raw[c_time], errors="coerce", utc=True)
    def col(c):
        return pd.to_numeric(raw[c], errors="coerce").values if c is not None else np.full(len(raw), np.nan)
    scale = 1000.0 if np.nanmedian(col(c_comp)) < 200 else 1.0   # MW -> kW
    it_kw = col(c_comp) * scale
    heat_kw, heat_meta = frontier_heat_channel(raw, cols, it_kw, scale)
    df0 = pd.DataFrame(dict(IT=it_kw, MECH=col(c_acc) * scale, HEAT=heat_kw, TOT_REP=col(c_tot) * scale, PUE_REP=col(c_pue)), index=t_idx)
    df0 = df0[~df0.index.isna()].sort_index(); df0 = df0[~df0.index.duplicated()]
    d15 = df0.resample(CFG["FREQ"]).mean()
    for c in ["IT", "MECH", "HEAT"]:
        d15[c] = clean_series(d15[c])
    a, b = best_window(d15["IT"]); d15 = d15.loc[a: b - pd.Timedelta(CFG["FREQ"])]
    imputed = float(d15[["IT", "MECH"]].isna().any(axis=1).mean())
    d15 = d15.interpolate(method="time", limit_direction="both")

    df = pd.DataFrame(index=d15.index)
    df["IT"], df["MECH"], df["AUX"] = d15["IT"], d15["MECH"], 0.0
    df["UPS_LOSS"], df["UPS_IN"], df["DIST"] = 0.0, d15["IT"], 0.0
    df["TOTAL"] = df["IT"] + df["MECH"]; df["HEAT"] = d15["HEAT"]; df["WATER"] = np.nan
    df["T_db"], df["RH"] = wx_lookup(df.index, fetch_weather("FRONTIER", 35.93, -84.31))
    df["EF"] = ef_lookup(df.index, fetch_carbon_intensity(REAL_EF_ZONE))
    has_heat = bool(heat_meta["gate_passed"])
    eta_emp = float(df["HEAT"].sum() / df["IT"].sum()) if has_heat else np.nan
    if not has_heat:
        df["HEAT"] = np.nan
    tot_gap = float(np.nanmedian((d15["TOT_REP"] - df["TOTAL"]) / d15["TOT_REP"])) if c_tot else np.nan
    meta = dict(name="Frontier", kind="real", archetype="Exascale warm-water liquid (real)", P_r=float(df["IT"].quantile(0.99)),
                has_ups_meter=False, has_aux=False, has_heat=has_heat, heat_semisynthetic=False, has_water=False,
                eta_prior=round(eta_emp, 3) if has_heat else None, eta_sigma=0.03, heat_channel=heat_meta, dist_mu=0.0, dist_sigma=0.0005, water_kind=None, zone=REAL_EF_ZONE,
                window=f"{df.index[0].date()} to {df.index[-1].date()}", truth_imputed_frac=imputed, eta_empirical=eta_emp,
                total_vs_reported_rel_gap=tot_gap, column_map=dict(time=c_time, compute=c_comp, accessory=c_acc, total=c_tot, heat=heat_meta.get("chosen"), pue=c_pue),
                all_columns=[str(c) for c in cols],
                surrogate=DATA_SOURCES.get("frontier", {}).get("status") != "downloaded")
    return df, meta

# %%
#@title 6. Physics-based simulator for the five EU reference facilities
def wet_bulb(T, RH):
    """Stull (2011) wet-bulb approximation, deg C."""
    rh = np.clip(RH * 100, 5, 99)
    return (T * np.arctan(0.151977 * np.sqrt(rh + 8.313659)) + np.arctan(T + rh) - np.arctan(rh - 1.676331)
            + 0.00391838 * rh ** 1.5 * np.arctan(0.023101 * rh) - 4.686035)

def generic_water_model(kind, T, RH):
    """Litres per kWh of facility electricity, used by the twin's water constraint. Deliberately simpler than the simulator (no inverse crime)."""
    if kind == "evap":
        return 1.45 * (1 + 0.008 * (T - 15))
    if kind == "adiabatic":
        return 1.0 * np.clip((T - 23) / 9, 0, 1) + 0.045
    if kind == "liquid":
        return 0.4 * np.clip((T - 24) / 8, 0, 1) + 0.055
    if kind == "econ":
        return 0.5 * ((T > 21) & (T < 34)).astype(float) + 0.02
    return np.zeros_like(T)

def simulate_facility(name, site, wx, ef):
    r = rng_for("sim", name)
    idx = pd.date_range(f"{YEAR}-01-01", f"{YEAR}-12-31 23:45", freq=CFG["FREQ"], tz="UTC")
    if len(idx) > 365 * 96:
        idx = idx[~((idx.month == 2) & (idx.day == 29))]
    n = len(idx); dt = CFG["DT_H"]
    T, RH = wx_lookup(idx, wx); T = T + r.normal(0, 0.3, n); Twb = wet_bulb(T, RH)
    P_r = 2000.0
    hr = idx.hour.values + idx.minute.values / 60; dow = idx.dayofweek.values; doy = idx.dayofyear.values
    ar = np.zeros(n); e = r.normal(0, 0.012, n)
    for i in range(1, n):
        ar[i] = 0.985 * ar[i - 1] + e[i]
    u0 = r.uniform(0.55, 0.68)
    u = u0 + 0.05 * np.sin(2 * np.pi * (hr - 15) / 24) * np.where(dow < 5, 1, 0.5) - 0.02 * (dow >= 5) + 0.05 * doy / 365 + ar
    IT = P_r * np.clip(u, 0.3, 0.95)
    k0, k1, k2 = 0.012 * P_r * r.uniform(0.85, 1.15), 0.025 * r.uniform(0.85, 1.15), 0.015 * r.uniform(0.7, 1.3)
    UPSL = k0 + k1 * IT + k2 * IT ** 2 / P_r
    AUX = 0.01 * P_r * (1 + 0.15 * ((hr > 7) & (hr < 19) & (dow < 5))) + r.normal(0, 0.3, n)
    Q = IT + 0.5 * UPSL + 0.5 * AUX
    a = site["archetype"]; water = np.zeros(n)
    if a == "AIR_CHW_EVAP":
        free = np.clip((12 - Twb) / 5, 0, 1); cop = np.clip(7.0 - 0.17 * (Twb - 10), 3.5, 9)
        chil = (1 - free) * Q / cop; fans = 0.055 * Q; pumps = 0.025 * Q; tower = 0.01 * Q * (1 + 0.03 * np.clip(Twb - 10, 0, None))
        MECH = chil + fans + pumps + tower
        Qrej = Q + chil; phi = np.clip(0.75 + 0.008 * (T - 15) - 0.15 * (RH - 0.6), 0.55, 0.95)
        evap = Qrej * dt * 3600 / 2430 * phi; water = evap * (1 + 1 / (4 - 1)) * np.where(T < -2, 0.4, 1.0)
        eta_true, heat_kind, wkind = 1.02, "chw", "evap"
    elif a == "HYBRID_ADIABATIC":
        free = np.clip((16 - T) / 7, 0, 1); cop = np.clip(5.6 - 0.09 * (T - 15), 2.4, 7)
        chil = (1 - free) * Q / cop; fans = 0.045 * Q; pumps = 0.018 * Q; dry = 0.015 * Q * (1 + 0.04 * np.clip(T - 15, 0, None))
        MECH = chil + fans + pumps + dry
        Qrej = Q + chil; water = Qrej * dt * 3600 / 2430 * 0.6 * np.clip((T - 22) / 8, 0, 1) + 0.05 * IT * dt
        eta_true, heat_kind, wkind = 1.01, "chw", "adiabatic"
    elif a == "LIQ_DRY":
        liq, air = 0.85 * Q, 0.15 * Q
        dry = 0.018 * liq * (1 + 0.05 * np.clip(T - 10, 0, None)); pumps = 0.022 * Q; crah = 0.05 * air
        chil = air / 5.0 * np.clip((T - 14) / 6, 0, 1)
        MECH = dry + pumps + crah + chil
        Qrej = Q + chil; water = Qrej * dt * 3600 / 2430 * 0.25 * np.clip((T - 24) / 8, 0, 1) + 0.008 * IT * dt * (RH < 0.35)
        water = water + 0.06 * IT * dt
        eta_true, heat_kind, wkind = 0.85, "liquid", "liquid"
    elif a == "AIR_ECON":
        econ = np.clip((24 - T) / 6, 0, 1); cop = np.clip(4.4 - 0.06 * (T - 25), 2.2, 6)
        dx = (1 - econ) * Q / cop; fans = 0.085 * Q * (1 + 0.3 * econ); MECH = dx + fans
        Qrej = Q + dx; dec = ((T > 21) & (T < 34)).astype(float)
        water = Qrej * dt * 3600 / 2430 * 0.3 * dec + 0.03 * IT * dt * ((RH < 0.35) & (econ > 0.5)) + 0.02 * IT * dt
        eta_true, heat_kind, wkind = None, None, "econ"
    else:
        raise ValueError(a)
    if site.get("wue_target"):   # near-boundary design: scale the evaporative set-point so annual WUE hits the target
        water = np.clip(water, 0, None); water = water * site["wue_target"] * IT.sum() * dt / water.sum()
    MECH = MECH * (1 + r.normal(0, 0.01, n))
    dist = r.uniform(0.008, 0.016)
    UPS_IN = IT + UPSL; parts = UPS_IN + MECH + AUX; DIST = dist * parts; TOTAL = parts + DIST
    df = pd.DataFrame(dict(IT=IT, UPS_LOSS=UPSL, UPS_IN=UPS_IN, MECH=MECH, AUX=AUX, DIST=DIST, TOTAL=TOTAL), index=idx)
    if eta_true is not None:
        eta_t = eta_true * (1 + 0.005 * np.convolve(r.normal(size=n), np.ones(24) / np.sqrt(24), mode="same"))
        df["HEAT"] = eta_t * IT
    else:
        df["HEAT"] = np.nan
    df["WATER"] = np.clip(water, 0, None); df["T_db"], df["RH"] = T, RH
    df["EF"] = ef_lookup(idx, ef)
    meta = dict(name=name, kind="sim", archetype=a, city=site["city"], wue_target=site.get("wue_target"), zone=site["zone"], P_r=P_r, has_ups_meter=True, has_aux=True,
                has_heat=eta_true is not None, heat_semisynthetic=False, has_water=True,
                eta_prior=(0.85 if heat_kind == "liquid" else 1.0) if eta_true else None, eta_sigma=0.03,
                eta_true=eta_true, dist_mu=0.01, dist_sigma=0.006, dist_true=dist, ups_true=(k0, k1, k2), water_kind=wkind,
                window=f"{YEAR}-01-01 to {YEAR}-12-31", truth_imputed_frac=0.0,
                surrogate=any(DATA_SOURCES.get(k, {}).get("status") == "surrogate" for k in (f"weather_{name}", f"ef_{site['zone']}")))
    return df, meta

def truth_metrics(df):
    dt = CFG["DT_H"]; E_it = df["IT"].sum() * dt; E_tot = df["TOTAL"].sum() * dt
    W = df["WATER"].sum() if df["WATER"].notna().any() else np.nan
    C = (df["EF"] * df["TOTAL"]).sum() * dt
    C_annual = df["EF"].mean() * E_tot
    return dict(E_IT=E_it, E_TOT=E_tot, W=W, PUE=E_tot / E_it, WUE=W / E_it if np.isfinite(W) else np.nan,
                CUE=C / E_it / 1000, CUE_annualEF=C_annual / E_it / 1000)

def stage_facilities():
    FAC = {}
    if DATA_SOURCES.get("esif", {}).get("status") == "downloaded":   # left out when ESIF is excluded (see ESIF_MODE)
        df, meta = load_esif(); FAC["ESIF"] = dict(truth=df, meta=meta)
    df, meta = load_frontier(); FAC["Frontier"] = dict(truth=df, meta=meta)
    for name, site in SITES.items():
        wx = fetch_weather(name, site["lat"], site["lon"]); ef = fetch_carbon_intensity(site["zone"])
        df, meta = simulate_facility(name, site, wx, ef); FAC[name] = dict(truth=df, meta=meta)
    for k, v in FAC.items():
        v["truth_metrics"] = truth_metrics(v["truth"])
    save_pickle(FAC, DIRS["interim"] / "facilities.pkl")
    return {k: {m: round(float(x), 4) for m, x in v["truth_metrics"].items() if np.isfinite(x)} for k, v in FAC.items()}

run_stage("facilities", stage_facilities, outputs=["interim/facilities.pkl"])
FAC = load_pickle(DIRS["interim"] / "facilities.pkl")
DATA_SOURCES = load_json(DIRS["interim"] / "data_sources.json", {})
for k, v in FAC.items():
    tm = v["truth_metrics"]; g = grade_letter(grade_of(tm["PUE"], CFG["PUE_EDGES"]))
    gw = grade_letter(grade_of(tm["WUE"], CFG["WUE_EDGES"])) if np.isfinite(tm["WUE"]) else "-"
    print(f"{k:14s} PUE={tm['PUE']:.4f} ({g})  WUE={tm['WUE']:.3f} ({gw})  CUE={tm['CUE']:.4f} kg/kWh  rows={len(v['truth'])}")
