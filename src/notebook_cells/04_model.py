# %%
#@title 7. Table 1 and Figure 1: the facilities
def fig_facilities():
    rows = []
    for k, v in FAC.items():
        m, tm = v["meta"], v["truth_metrics"]
        rows.append(dict(Facility=k, Type=m["kind"], Archetype=m["archetype"], Window=m.get("window", ""),
                         Days=round(len(v["truth"]) / 96), IT_mean_kW=v["truth"]["IT"].mean(), PUE=tm["PUE"],
                         PUE_grade=str(grade_letter(grade_of(tm["PUE"], CFG["PUE_EDGES"]))),
                         WUE_L_per_kWh=tm["WUE"], WUE_grade=str(grade_letter(grade_of(tm["WUE"], CFG["WUE_EDGES"]))) if np.isfinite(tm["WUE"]) else "-",
                         CUE_kg_per_kWh=tm["CUE"], Heat_channel=("semi-synthetic" if m.get("heat_semisynthetic") else ("real" if m["kind"] == "real" and m["has_heat"] else ("simulated" if m["has_heat"] else "none"))),
                         Truth_imputed_pct=100 * m.get("truth_imputed_frac", 0), Surrogate=m.get("surrogate", False)))
    t1 = save_table(pd.DataFrame(rows), "T1_facilities", caption="Facilities used in the experiment and their true metrics.")
    mp = []
    fm = FAC["Frontier"]["meta"]
    for k, v in fm.get("column_map", {}).items():
        mp.append(dict(Facility="Frontier", Role=k, Source=str(v)))
    for k, v in (fm.get("heat_channel") or {}).get("candidates", {}).items():
        mp.append(dict(Facility="Frontier", Role="heat candidate (median heat/IT)", Source=f"{k}: {v:.3f}"))
    mp.append(dict(Facility="Frontier", Role="thermal balance used", Source=str(fm.get("has_heat"))))
    em = FAC["ESIF"]["meta"] if "ESIF" in FAC else None
    if em is not None:
        mp += [dict(Facility="ESIF", Role="IT", Source="it_power_kw"), dict(Facility="ESIF", Role="cooling (MECH)", Source="cooling_kw + hvac_kw + pump_kw"),
               dict(Facility="ESIF", Role="auxiliary", Source="plug_and_light_kw"), dict(Facility="ESIF", Role="heat channel", Source="semi-synthetic, 0.92 x IT"),
               dict(Facility="ESIF", Role="PUE check (reported median vs components)", Source=f"{em.get('pue_reported_median', np.nan):.4f} vs {em.get('pue_from_components', np.nan):.4f}"),
               dict(Facility="ESIF", Role="raw sampling interval", Source=str(em.get("raw_interval")))]
    save_table(pd.DataFrame(mp), "T0_data_mapping", caption="Raw columns used for each role, and the heat-channel plausibility gate.")
    ncol = int(np.ceil(len(FAC) / 2)); fig, axes = plt.subplots(2, ncol, figsize=(W2, 4.2))
    for ax in list(axes.flat)[len(FAC):]:
        ax.set_visible(False)
    for ax, k in zip(axes.flat, FAC):
        d = FAC[k]["truth"].resample("D").mean()
        ax.plot(d.index, d["IT"] / 1000, color=OKABE[0], lw=1, label="IT")
        ax.plot(d.index, (d["TOTAL"] - d["IT"]) / 1000, color=OKABE[1], lw=1, label="Overhead")
        ax2 = ax.twinx(); ax2.plot(d.index, d["TOTAL"] / d["IT"], color="k", lw=0.8, alpha=0.7, label="Daily PUE")
        for e in CFG["PUE_EDGES"]:
            ax2.axhline(e, color="grey", lw=0.4, ls=":")
        lo, hi = (d["TOTAL"] / d["IT"]).quantile([0.01, 0.99]); ax2.set_ylim(max(1.0, lo - 0.02), hi + 0.02)
        ax2.spines["right"].set_visible(True); ax2.grid(False); ax2.tick_params(labelsize=6.5)
        wv = FAC[k]['truth_metrics']['WUE']; ax.set_title(f"{k}\nPUE {FAC[k]['truth_metrics']['PUE']:.3f}" + (f", WUE {wv:.3f}" if np.isfinite(wv) else ""), fontsize=7)
        ax.set_ylabel("MW", fontsize=7)
        import matplotlib.dates as mdates
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[1, 4, 7, 10])); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.tick_params(axis="x", labelsize=6.5)
    h1, l1 = axes.flat[0].get_legend_handles_labels()
    fig.legend(h1 + [plt.Line2D([], [], color="k", lw=0.8)], l1 + ["Daily PUE (right axis); dotted = EU class limits"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.04, 1, 1)); savefig(fig, "F1_facilities")
    if FAC["Frontier"]["truth"]["HEAT"].notna().any():
        fig, ax = plt.subplots(1, 2, figsize=(W2, 2.4))
        d = FAC["Frontier"]["truth"].resample("h").mean()
        ax[0].scatter(d["IT"] / 1000, d["HEAT"] / 1000, s=2, alpha=0.3, color=OKABE[0]); mx = d["IT"].max() / 1000
        ax[0].plot([0, mx], [0, mx], "k--", lw=0.8, label="1:1"); ax[0].plot([0, mx], [0, FAC["Frontier"]["meta"]["eta_prior"] * mx], color=OKABE[1], lw=1, label=f"fitted ratio {FAC['Frontier']['meta']['eta_prior']:.3f}")
        ax[0].set_xlabel("Compute (IT) power, MW"); ax[0].set_ylabel("Waste heat to coolant, MW"); ax[0].legend(frameon=False); ax[0].set_title("Frontier: real thermal balance")
        ratio = (d["HEAT"] / d["IT"]).dropna(); ax[1].hist(ratio.clip(ratio.quantile(0.005), ratio.quantile(0.995)), bins=60, color=OKABE[0], alpha=0.8)
        ax[1].set_xlabel("Hourly heat-capture ratio"); ax[1].set_ylabel("Hours"); ax[1].set_title(f"spread (1 sd) = {ratio.std():.3f}")
        fig.tight_layout(); savefig(fig, "F1b_frontier_thermal_balance")
    return t1

run_stage("fig_facilities", fig_facilities, outputs=["tables/T1_facilities.csv", "figures/F1_facilities.pdf"])

# %% [markdown]
# ## Sensor model, fault library and estimators
# **Meters.** Each meter has an accuracy class (INC revenue meter 0.5%, UPS input, IT and cooling submeters 1%, auxiliary 2%, heat meter 3%, water meter 2%), a calibration age of 0 to 4 years, a true calibration error drawn within its class, and a gain drift of 0.25%/year (1 sd). Readings carry 0.3% random noise.
#
# **Topologies.** In A, an incomer meter measures total energy directly. In B, the total is rebuilt from submeters, and distribution losses go unmetered.
#
# **Estimators.**
# * **B0 naive:** gaps linearly interpolated, readings summed. This is today's practice.
# * **B1 GUM nameplate:** B0 plus first-order GUM propagation of the accuracy classes, including the shared-denominator covariance.
# * **B2 twin, electrical only:** Bayesian data reconciliation with electrical balances and UPS-loss model.
# * **P proposed:** fault-aware in-situ reconciliation: the electrical balances, a redundancy-gated IT electrical-to-thermal balance, fidelity-informed priors, clock alignment, robust reweighting and Bayesian model averaging over fault hypotheses. Two design rules decide how much to trust each source:
#   * *In-situ calibration against an anchor.* The most accurate electrical meter (incomer in A, UPS input in B) keeps its certificate prior and fixes the absolute scale. Every other electrical meter whose gain the balances alone can pin down to better than 2% is calibrated in situ: its certificate enters only as a weak prior (5%). Meters the balances cannot calibrate keep fidelity-informed priors from their class and calibration age.
#   * *Redundancy-gated thermal balance.* The heat balance is used only when the electrical network cannot calibrate the IT meter. Otherwise it would add the capture-ratio uncertainty, which does not average out over days.
# * **Ablations:** P-cert (certificates trusted everywhere, no in-situ calibration), P-heat (thermal balance always on), P-water (adds a cooling-tower water balance whose evaporation model differs from the simulator's, as a real model would), P with flat priors, P without alignment, P without the fault hypotheses.
#
# Every estimator outputs predictive samples of PUE, WUE and CUE, so all are scored the same way.

# %%
#@title 8. Meters, readings and fault injection
SENSOR_COL = {"INC": "TOTAL", "UPS_IN": "UPS_IN", "IT": "IT", "MECH": "MECH", "AUX": "AUX", "HEAT": "HEAT", "WATER": "WATER"}

def present_sensors(meta, topo):
    s = (["INC"] if topo == "A" else []) + (["UPS_IN"] if meta["has_ups_meter"] else []) + ["IT", "MECH"]
    s += (["AUX"] if meta["has_aux"] else []) + (["HEAT"] if meta["has_heat"] else []) + (["WATER"] if meta["has_water"] else [])
    return s

def parts_list(meta):
    return (["UPS_IN"] if meta["has_ups_meter"] else ["IT"]) + ["MECH"] + (["AUX"] if meta["has_aux"] else [])

def make_meters(meta, topo, seed, overrides=None):
    """Meter specs plus their *true* (hidden) calibration state. overrides: {sensor: {cls, age}} or {'_add': [...], '_remove': [...]}."""
    r = rng_for("meters", meta["name"], topo, seed)
    sens = present_sensors(meta, topo); ov = overrides or {}
    sens = [s for s in sens if s not in ov.get("_remove", [])] + [s for s in ov.get("_add", []) if s not in sens]
    meters = {}
    for s in sens:
        m = dict(cls=CFG["METER_CLASS"][s], age=float(r.integers(0, 5)))
        e_draw, rate_draw = r.standard_normal(), r.standard_normal()
        m.update({k: v for k, v in ov.get(s, {}).items()})
        sd = m["cls"] / 100 / np.sqrt(3); rate_sd = CFG["DRIFT_PCT_PER_YR"] / 100
        m["e"] = float(np.clip(e_draw * sd, -m["cls"] / 100, m["cls"] / 100)); m["rate"] = float(rate_draw * rate_sd)
        m["prior_sd"] = float(np.sqrt(sd ** 2 + (rate_sd * (m["age"] + 0.5)) ** 2))
        meters[s] = m
    return meters

def make_readings(truth, meters, r):
    n = len(truth); t_yr = np.arange(n) * CFG["DT_H"] / 8760
    Y = {}
    for s, m in meters.items():
        x = truth[SENSOR_COL[s]].values.astype(float)
        g = 1 + m["e"] + m["rate"] * (m["age"] + t_yr)
        Y[s] = np.clip(x * g * (1 + r.normal(0, CFG["READ_NOISE"], n)), 0, None)
    return pd.DataFrame(Y, index=truth.index)

FAULTS = {
    "none": [0.0],
    "bias_IT": [0.01, 0.02, 0.03, 0.05],
    "bias_MECH": [0.03, 0.05, 0.10, 0.20],
    "drift_IT": [0.01, 0.02, 0.04, 0.08],
    "ct_MECH": [2 / 3, 2.0],
    "gap_MCAR_IT": [0.05, 0.10, 0.20, 0.30],
    "gap_MNAR_IT": [0.05, 0.10, 0.20, 0.30],
    "clock_IT": [1, 2, 4, 8],
    "boundary_IT": [0.01, 0.02, 0.05],
    "compound": [1, 2, 3],
}
FAULT_LABEL = {"none": "No fault", "bias_IT": "IT meter bias", "bias_MECH": "Cooling meter bias", "drift_IT": "IT meter drift",
               "ct_MECH": "CT misconfiguration", "gap_MCAR_IT": "IT gaps (random)", "gap_MNAR_IT": "IT gaps (load-linked)",
               "clock_IT": "IT clock offset", "boundary_IT": "Boundary error", "compound": "Compound faults"}

def gap_mask(n, frac, r, weights=None, mean_len=8):
    mask = np.zeros(n, bool); target = int(frac * n)
    p = None if weights is None else weights / weights.sum()
    while mask.sum() < target:
        s = r.choice(n, p=p); L = r.geometric(1 / mean_len); mask[s: s + L] = True
    return mask

def apply_fault(Y, truth, kind, sev, r):
    Y = Y.copy(); n = len(Y); t01 = np.arange(n) / n; info = dict(kind=kind, sev=sev, faulted=[])
    if kind == "none":
        pass
    elif kind in ("bias_IT", "bias_MECH"):   # sign drawn at random: meters read high or low
        s = kind.split("_")[1]; sg = r.choice([-1, 1]); Y[s] = Y[s] * (1 + sg * sev); info["faulted"] = [s]; info["sign"] = int(sg)
    elif kind == "drift_IT":
        sg = r.choice([-1, 1]); Y["IT"] = Y["IT"] * (1 + sg * sev * t01); info["faulted"] = ["IT"]; info["sign"] = int(sg)
    elif kind == "ct_MECH":
        Y["MECH"] = Y["MECH"] * sev; info["faulted"] = ["MECH"]
    elif kind in ("gap_MCAR_IT", "gap_MNAR_IT"):
        w = None
        if kind == "gap_MNAR_IT":
            rank = truth["IT"].rank(pct=True).values; w = rank ** 6
        Y.loc[gap_mask(n, sev, r, w), "IT"] = np.nan; info["faulted"] = ["IT"]
    elif kind == "clock_IT":
        Y["IT"] = Y["IT"].shift(int(sev)).bfill(); info["faulted"] = ["IT"]
    elif kind == "boundary_IT":
        c = np.minimum(sev * truth["IT"].values, 0.5 * truth["MECH"].values)
        Y["IT"] = Y["IT"] + c; Y["MECH"] = Y["MECH"] - c; info["faulted"] = ["IT", "MECH"]
    elif kind == "compound":
        pool = [k for k in FAULTS if k not in ("none", "compound")]
        picks = r.choice(pool, size=int(sev), replace=False); subs = []
        for k in picks:
            sv = FAULTS[k][r.integers(len(FAULTS[k]))]; Y, sub = apply_fault(Y, truth, k, sv, r)
            subs.append(f"{k}:{sv:.3g}"); info["faulted"] += sub["faulted"]
        info["components"] = ";".join(subs)
    else:
        raise ValueError(kind)
    info["faulted"] = sorted(set(info["faulted"]))
    return Y, info

# %%
#@title 9. Estimators: B0, B1, B2, proposed twin and ablations
def tau_years(n):
    return (np.arange(n) - (n - 1) / 2) * CFG["DT_H"] / 8760

def _metrics_from(E_IT, E_TOT, W, C, Ca):
    return dict(PUE=E_TOT / E_IT, WUE=W / E_IT if np.isfinite(W) else np.nan, CUE=C / E_IT / 1000, CUE_annualEF=Ca / E_IT / 1000)

def est_naive(Y, meta, topo, ef, meters, **_):
    dt = CFG["DT_H"]; Yi = Y.interpolate(limit_direction="both")
    IT = Yi["IT"].values; TOT = Yi["INC"].values if topo == "A" else Yi[parts_list(meta)].sum(axis=1).values
    E_IT, E_TOT = IT.sum() * dt, TOT.sum() * dt
    W = Yi["WATER"].sum() if "WATER" in Yi else np.nan
    C = (ef * TOT).sum() * dt; Ca = ef.mean() * E_TOT
    pt = _metrics_from(E_IT, E_TOT, W, C, Ca)
    return dict(point=pt, comps=dict(E_IT=E_IT, E_TOT=E_TOT, W=W, C=C, Ca=Ca), samples=None, profile=dict(IT=IT, TOT=TOT),
                miss={s: float(Y[s].isna().mean()) for s in Y.columns}, parts_E={s: Yi[s].sum() * dt for s in Y.columns if s not in ("WATER",)})

def est_gum(Y, meta, topo, ef, meters, n_mc=None, rng=None, **_):
    b = est_naive(Y, meta, topo, ef, meters); c = b["comps"]; pe = b["parts_E"]
    u = {s: np.hypot(meters[s]["cls"] / 100 / np.sqrt(3), 0.05 * b["miss"][s]) for s in Y.columns}
    E_IT, E_TOT = c["E_IT"], c["E_TOT"]
    if topo == "A":
        var_T = (E_TOT * u["INC"]) ** 2; cov = 0.0
    else:
        parts = parts_list(meta); var_T = sum((pe[s] * u[s]) ** 2 for s in parts)
        cov = (E_IT * u["IT"]) ** 2 if "IT" in parts else 0.0
    var_I = (E_IT * u["IT"]) ** 2
    pue = E_TOT / E_IT; v_pue = pue ** 2 * (var_T / E_TOT ** 2 + var_I / E_IT ** 2 - 2 * cov / (E_TOT * E_IT))
    cue = b["point"]["CUE"]; v_cue = cue ** 2 * (var_T / E_TOT ** 2 + var_I / E_IT ** 2 - 2 * cov / (E_TOT * E_IT) + CFG["EF_REL_UNC_HOURLY"] ** 2)
    mus = dict(PUE=pue, CUE=cue); sds = dict(PUE=np.sqrt(max(v_pue, 0)), CUE=np.sqrt(max(v_cue, 0)))
    if "WATER" in Y:
        w = b["point"]["WUE"]; mus["WUE"] = w; sds["WUE"] = abs(w) * np.hypot(u["WATER"], u["IT"])
    rng = rng or np.random.default_rng(0); n = n_mc or CFG["N_MC"]
    z = rng.standard_normal(n)   # one common draw: B1's errors in the three metrics are perfectly rank-correlated
    samples = {k: mus[k] + sds[k] * z for k in mus}
    return dict(point=b["point"], samples=samples, gauss=(mus, sds), profile=b["profile"])

def align_streams(Y, maxlag=8, min_gain=0.05):
    ref = next((s for s in ("INC", "UPS_IN", "HEAT") if s in Y.columns), None); lags = {}
    if ref is None:
        return Y, lags
    b = Y[ref].interpolate(limit_direction="both").diff().values
    for s in Y.columns:
        if s in (ref, "WATER", "AUX"):
            continue
        a = Y[s].interpolate(limit_direction="both").diff().values; best, cbest, c0 = 0, -2, None
        for l in range(-maxlag, maxlag + 1):
            if l >= 0:
                x, y = a[1 + l:], b[1: len(b) - l]
            else:
                x, y = a[1: len(a) + l], b[1 - l:]
            ok = np.isfinite(x) & np.isfinite(y)
            c = np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() > 100 else -1
            if l == 0:
                c0 = c
            if c > cbest:
                best, cbest = l, c
        if best != 0 and c0 is not None and cbest - c0 > min_gain:
            Y = Y.copy(); Y[s] = Y[s].shift(-best); lags[s] = best
    return Y, lags

def _interp_cols(F):
    out = F.copy(); nz = np.where(np.nansum(np.abs(F), axis=0) > 0)[0]
    if len(nz):
        out[:, nz] = pd.DataFrame(F[:, nz]).interpolate(limit_direction="both").values
    out[np.isnan(out)] = 0.0
    return out

def _log_evidence(X, z, v, mu0, sd0):
    """Log marginal likelihood of the daily balance residuals under the linear-Gaussian twin (Woodbury form)."""
    if len(v) == 0:
        return 0.0
    r0 = z - X @ mu0; vi = 1 / v
    M = np.diag(1 / sd0 ** 2) + X.T @ (X * vi[:, None]); bvec = X.T @ (vi * r0)
    sign, ldM = np.linalg.slogdet(M)
    quad = np.sum(vi * r0 ** 2) - bvec @ np.linalg.solve(M, bvec)
    return -0.5 * (quad + np.sum(np.log(v)) + ldM + np.sum(np.log(sd0 ** 2)))

FAULT_LEVELS = ((0.03, 0.50), (0.10, 0.35), (0.50, 0.15))   # (widened gain prior sd, share of the meter's fault prior): small, moderate, gross

def fault_base_prob(age):
    """Fidelity-informed prior probability that a meter has a fault outside its calibration class (grows with calibration age)."""
    return min(0.15, 0.02 + 0.02 * age)

def lam_of(lam, s):
    """Fleet factor for meter role s: a scalar applies to every role; a dict gives one factor per role (key 'all' for the
    'all certificates unreliable' hypothesis)."""
    return float(lam.get(s, 1.0)) if isinstance(lam, dict) else float(lam)

def bma_prior(entries, lam):
    """Prior weights of the single-fault hypotheses under independent meter faults whose odds are scaled by the fleet factor(s) lam.
    entries: list of (sensor, level_share, base_prob); sensor 'none' and 'all' are handled specially."""
    w = []
    for s, share, base in entries:
        if s == "none":
            w.append(1.0)
        else:
            w.append(share * lam_of(lam, s) * base / (1 - min(base, 0.9)))
    w = np.array(w); return w / w.sum()

INSITU_GAIN_SD, INSITU_DRIFT_SD = 0.05, 0.02     # weak priors for meters the balances can calibrate in situ
INSITU_GAIN_TOL, INSITU_DRIFT_TOL = 0.02, 0.01   # ... adopted if the balances alone pin the gain (drift) to within this 1-sd

def est_twin(Y, meta, topo, ef, meters, thermal=True, water=False, priors=True, align=True, robust=True, insitu=True, thermal_gate=True,
             n_mc=None, rng=None, return_internal=False, prior_overrides=None, ef_rel_unc=None, wx=None, fault_scale=1.0, **_):
    """Balance-constrained digital twin in log-gain form.

    Unknowns: alpha_s = log of each meter's gain correction (true = exp(alpha_s) * reading), a linear drift d_s per meter,
    the unmetered distribution-loss fraction delta, the UPS loss curve (k0, k1, k2) and the log scale of the water model.
    Each day contributes one linearised log-balance row per available constraint (incomer = submeters + delta, UPS input =
    IT + loss(IT), heat to coolant = eta * IT, make-up water = omega * water model). In log form a common scale of all gains
    cancels from every balance, so the estimate cannot drift toward zero; the absolute scale comes from the calibration priors.
    Gross errors are handled by Bayesian model averaging over single-fault hypotheses (no fault; meter s faulty with a
    moderate or gross error), weighted by fidelity-informed prior fault probabilities and the evidence of the balances.
    A fault that cannot be localised splits its weight across candidates, widening the uncertainty instead of guessing."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return _est_twin(Y, meta, topo, ef, meters, thermal, water, priors, align, robust, n_mc, rng, return_internal, prior_overrides, ef_rel_unc, wx, fault_scale, insitu, thermal_gate)

def _est_twin(Y, meta, topo, ef, meters, thermal, water, priors, align, robust, n_mc, rng, return_internal, prior_overrides, ef_rel_unc, wx, fault_scale=1.0, insitu=True, thermal_gate=True):
    dt = CFG["DT_H"]; n = len(Y); D = n // 96; nn = D * 96; tau = tau_years(n); P_r = meta["P_r"]; noise = CFG["READ_NOISE"]
    lags = {}
    if align:
        Y, lags = align_streams(Y)
    sens = list(Y.columns); y = {s: Y[s].values.astype(float) for s in sens}; pres = {s: np.isfinite(y[s]) for s in sens}
    use_heat = thermal and "HEAT" in sens
    use_water = water and ("WATER" in sens) and bool(meta.get("water_kind")) and wx is not None
    names, mu0, sd0 = [], [], []
    def add(nm, m, s_):
        names.append(nm); mu0.append(m); sd0.append(s_)
    for s in sens:
        ps = meters[s]["prior_sd"] if priors else 0.05
        if s == "HEAT":
            e0, se = meta["eta_prior"], meta["eta_sigma"]; add("a_HEAT", float(np.log(1 / e0)), float(np.hypot(ps, se / e0)))
        else:
            add(f"a_{s}", 0.0, ps)
        if s != "AUX":
            add(f"d_{s}", 0.0, CFG["DRIFT_PCT_PER_YR"] / 100 if priors else 0.02)
    add("delta", meta["dist_mu"], meta["dist_sigma"])
    if "UPS_IN" in sens:
        add("k0", 0.012 * P_r, 0.004 * P_r); add("k1", 0.025, 0.01); add("k2", 0.015, 0.01)
    if use_water:
        add("lomega", 0.0, 0.3)
    for k, v in (prior_overrides or {}).items():
        if k in names:
            sd0[names.index(k)] = v
    idx = {nm: i for i, nm in enumerate(names)}; p = len(names); mu0 = np.array(mu0, float); sd0 = np.array(sd0, float)
    parts = parts_list(meta)
    def dsum(x, m, scale=dt):
        return (np.nan_to_num(x[:nn]) * m).reshape(D, 96).sum(1) * scale
    def relnoise(s, m, Ys, scale=dt):
        return ((np.nan_to_num(noise * y[s][:nn]) ** 2 * m).reshape(D, 96).sum(1) * scale ** 2) / np.maximum(Ys, 1e-12) ** 2
    def tbar(s, m, Ys):
        return dsum(tau * np.nan_to_num(y[s]), m) / np.maximum(Ys, 1e-12)
    blocks = []; cons_sens = {}
    def block(group, coefs, rhs, var, keep, sset):
        X = np.zeros((D, p))
        for k, v in coefs.items():
            if k in idx:
                X[:, idx[k]] = v
        ok = keep & np.isfinite(rhs) & np.isfinite(var) & np.all(np.isfinite(X), axis=1)
        blocks.append((group, X[ok], rhs[ok], var[ok])); cons_sens[group] = sset
    def cover(m):
        return m.reshape(D, 96).mean(1) >= 0.5
    if topo == "A":
        m = (pres["INC"] & np.logical_and.reduce([pres[s] for s in parts]))[:nn].astype(float)
        Yi_ = dsum(y["INC"], m); Yp = {s: dsum(y[s], m) for s in parts}; Ypt = sum(Yp.values())
        coefs = {"a_INC": np.ones(D), "d_INC": tbar("INC", m, Yi_), "delta": -np.ones(D)}
        for s in parts:
            coefs[f"a_{s}"] = -Yp[s] / Ypt; coefs[f"d_{s}"] = -(Yp[s] / Ypt) * tbar(s, m, Yp[s])
        var = relnoise("INC", m, Yi_) + sum(relnoise(s, m, Ypt) for s in parts) + 0.002 ** 2
        block("elec", coefs, np.log(Ypt / Yi_), var, cover(m) & (Yi_ > 0) & (Ypt > 0), {"INC", *parts})
    if "UPS_IN" in sens:
        m = (pres["UPS_IN"] & pres["IT"])[:nn].astype(float)
        U = dsum(y["UPS_IN"], m); I = dsum(y["IT"], m); N = m.reshape(D, 96).sum(1) * dt; Q = dsum(y["IT"] ** 2 / P_r, m)
        k00, k10, k20 = mu0[idx["k0"]], mu0[idx["k1"]], mu0[idx["k2"]]; L0 = k00 * N + k10 * I + k20 * Q; Z = I + L0
        coefs = {"a_UPS_IN": np.ones(D), "d_UPS_IN": tbar("UPS_IN", m, U), "a_IT": -I / Z, "d_IT": -(I / Z) * tbar("IT", m, I),
                 "k0": -N / Z, "k1": -I / Z, "k2": -Q / Z}
        var = relnoise("UPS_IN", m, U) + (I / Z) ** 2 * relnoise("IT", m, I) + 0.003 ** 2
        block("ups", coefs, np.log(Z / U) - L0 / Z, var, cover(m) & (U > 0) & (I > 0), {"UPS_IN", "IT"})
    if use_heat:
        m = (pres["HEAT"] & pres["IT"])[:nn].astype(float); H = dsum(y["HEAT"], m); I = dsum(y["IT"], m)
        coefs = {"a_HEAT": np.ones(D), "d_HEAT": tbar("HEAT", m, H), "a_IT": -np.ones(D), "d_IT": -tbar("IT", m, I)}
        var = relnoise("HEAT", m, H) + relnoise("IT", m, I) + 0.005 ** 2 / 96 + 0.004 ** 2
        block("heat", coefs, np.log(I / H), var, cover(m) & (H > 0) & (I > 0), {"HEAT", "IT"})
    if use_water:
        base = np.where(pres["INC"], np.nan_to_num(y["INC"]), Y[parts].interpolate(limit_direction="both").sum(axis=1).values) if "INC" in sens \
            else Y[parts].interpolate(limit_direction="both").sum(axis=1).values
        g = generic_water_model(meta["water_kind"], wx[0], wx[1]) * base * dt
        m = (pres["WATER"] & np.isfinite(g))[:nn].astype(float); W_ = dsum(y["WATER"], m, 1.0); G_ = dsum(g, m, 1.0)
        coefs = {"a_WATER": np.ones(D), "d_WATER": dsum(tau * np.nan_to_num(y["WATER"]), m, 1.0) / np.maximum(W_, 1e-12), "lomega": -np.ones(D)}
        var = ((np.nan_to_num(noise * y["WATER"][:nn]) ** 2 * m).reshape(D, 96).sum(1)) / np.maximum(W_, 1e-12) ** 2 + 0.15 ** 2
        block("water", coefs, np.log(np.maximum(G_, 1e-12) / np.maximum(W_, 1e-12)), var, cover(m) & (W_ > 1e-6 * max(W_.max(), 1)) & (G_ > 0), {"WATER"})
    if blocks:
        X = np.vstack([b[1] for b in blocks]); z = np.concatenate([b[2] for b in blocks]); v = np.concatenate([b[3] for b in blocks])
        G = np.concatenate([[b[0]] * len(b[2]) for b in blocks])
    else:
        X = np.zeros((0, p)); z = np.zeros(0); v = np.zeros(0); G = np.array([])
    # ---- in-situ calibration against an anchor meter ----
    # The most accurate electrical meter (incomer in A, UPS input in B) keeps its certificate prior and anchors the scale.
    # Every other electrical meter whose gain the balances can pin down on their own (1-sd better than INSITU_GAIN_TOL with a
    # weak prior) is calibrated in situ: its certificate enters only as a weak prior, so an out-of-class fault the balances
    # cannot flag (e.g. a 3% IT bias against ~1.3% UPS-loss model uncertainty) does not bias the estimate. Meters the balances
    # cannot calibrate (e.g. cooling in topology B), the heat meter and the water meter keep their fidelity-informed priors.
    insitu_set = []; cert_sd = sd0.copy()
    if insitu and priors and len(v):
        anchor = "INC" if "INC" in sens else ("UPS_IN" if "UPS_IN" in sens else None)
        cand = [s for s in sens if s not in (anchor, "HEAT", "WATER") and f"a_{s}" in idx and f"a_{s}" not in (prior_overrides or {})]
        sd_w = sd0.copy()
        for s in cand:
            sd_w[idx[f"a_{s}"]] = max(sd_w[idx[f"a_{s}"]], INSITU_GAIN_SD)
            if f"d_{s}" in idx:
                sd_w[idx[f"d_{s}"]] = max(sd_w[idx[f"d_{s}"]], INSITU_DRIFT_SD)
        el = G != "heat"   # identifiability from the electrical network alone
        Sw = np.linalg.inv(X[el].T @ (X[el] / v[el][:, None]) + np.diag(1 / sd_w ** 2))
        for s in cand:
            if np.sqrt(Sw[idx[f"a_{s}"], idx[f"a_{s}"]]) < INSITU_GAIN_TOL:
                sd0[idx[f"a_{s}"]] = sd_w[idx[f"a_{s}"]]; insitu_set.append(s)
                if f"d_{s}" in idx and np.sqrt(Sw[idx[f"d_{s}"], idx[f"d_{s}"]]) < INSITU_DRIFT_TOL:
                    sd0[idx[f"d_{s}"]] = sd_w[idx[f"d_{s}"]]
    # ---- redundancy-gated thermal balance ----
    # If the electrical network already calibrates the IT meter in situ, the heat balance adds no information about IT beyond
    # the capture-ratio prior (eta), whose systematic error does not average out over days; it is then left out.
    heat_used = use_heat
    if use_heat and thermal_gate and "IT" in insitu_set:
        keep = G != "heat"; X, z, v, G = X[keep], z[keep], v[keep], G[keep]; cons_sens.pop("heat", None); heat_used = False
    # ---- Bayesian model averaging over fault hypotheses ----
    # M0: all meters within their calibration priors.  M(s, w): meter s has a gross error, its gain prior widened to w
    # (0.10 moderate, 0.50 gross).  Prior probability of a fault grows with calibration age (fidelity-informed);
    # posterior weights = prior x evidence of the daily balances.  The estimate is the resulting Gaussian mixture.
    def fit(sd_vec):
        def solve(w):
            Pin = 1 / sd_vec ** 2; A = X.T @ (X * w[:, None]) + np.diag(Pin)
            return np.linalg.solve(A, X.T @ (w * z) + Pin * mu0), A
        w = 1 / v if len(v) else v
        mu_, A_ = solve(w)
        if len(v):
            rs = (z - X @ mu_) * np.sqrt(w)
            for g_ in np.unique(G):   # Birge-ratio inflation per constraint group (inflate only)
                s2 = np.mean(rs[G == g_] ** 2)
                if s2 > 1:
                    w[G == g_] /= s2
            mu_, A_ = solve(w)
            if robust:
                for _ in range(3):
                    rs = (z - X @ mu_) * np.sqrt(w); hw = np.minimum(1.0, 2.0 / np.maximum(np.abs(rs), 1e-12)); mu_, A_ = solve(w * hw)
        S_ = np.linalg.inv(A_); return mu_, 0.5 * (S_ + S_.T)
    def _widen(sd_base, s, wsd):
        sd_ = sd_base.copy()
        if s == "all":
            for nm_ in names:
                if nm_.startswith("a_"):
                    sd_[idx[nm_]] = max(sd_[idx[nm_]], wsd)
        elif s != "none":
            sd_[idx[f"a_{s}"]] = max(sd_[idx[f"a_{s}"]], wsd)
        return sd_
    testable = [s for s in sens if s != "WATER" and f"a_{s}" in idx and any(s in ss for g_, ss in cons_sens.items() if g_ != "water")]
    # prior entries (sensor, share, base probability); the fleet factor lam (fault_scale) multiplies every fault's prior odds
    models = [("none", None, None)]; entries = [("none", None, None)]; logev = []
    if robust and len(v):
        for s in testable:
            base = fault_base_prob(meters[s]["age"])   # fault prior grows with time since calibration
            for wsd, share in FAULT_LEVELS:
                models.append((s, wsd, None)); entries.append((s, share, base))
        models.append(("all", 0.05, None)); entries.append(("all", 1.0, 0.10))   # the calibration certificates as a whole are unreliable
        logev = np.array([_log_evidence(X, z, v, mu0, _widen(sd0, s, wsd)) for (s, wsd, _) in models])
        logw = np.log(bma_prior(entries, fault_scale)) + logev
        wts = np.exp(logw - logw.max()); wts /= wts.sum()
    else:
        wts = np.array([1.0])
    keep_m = [i for i in np.argsort(-wts) if wts[i] > 1e-3][:6]
    wk = wts[keep_m] / wts[keep_m].sum(); comps = []
    for i in keep_m:
        s, wsd, _ = models[i]; comps.append(fit(_widen(sd0, s, wsd)))
    mu = sum(w_ * c[0] for w_, c in zip(wk, comps))
    Sig = sum(w_ * (c[1] + np.outer(c[0], c[0])) for w_, c in zip(wk, comps)) - np.outer(mu, mu); Sig = 0.5 * (Sig + Sig.T)
    fault_prob = {}
    for i, w_ in zip(keep_m, wk):
        if models[i][0] not in ("none",):
            fault_prob[models[i][0]] = fault_prob.get(models[i][0], 0.0) + float(w_)
    for s in insitu_set:   # in-situ calibrated meters: flag a certificate violation if the gain is >2 certificate sd off, with 95% confidence
        i_ = idx[f"a_{s}"]; sd_post = np.sqrt(max(Sig[i_, i_], 1e-12))
        p_viol = float(stats.norm.cdf((abs(mu[i_]) - 2 * cert_sd[i_]) / sd_post))
        fault_prob[s] = max(fault_prob.get(s, 0.0), p_viol if p_viol > 0.95 else 0.0)
    flags = [s for s, p_ in fault_prob.items() if p_ > 0.5]
    bfs = {k: round(v_, 3) for k, v_ in fault_prob.items()}
    # ---- fused annual totals: sums of exp(alpha_c) * (S_c + d_c * S_c_tau) over components ----
    yi = {s: Y[s].interpolate(limit_direction="both").values.astype(float) for s in sens}
    def comp(s, wt):
        x = yi[s] * wt
        return dict(s=s, S=dt * x.sum(), St=dt * (tau * x).sum(), Se=dt * (ef * x).sum(), Set=dt * (tau * ef * x).sum(),
                    has_d=f"d_{s}" in idx)
    var_rel = lambda s: Sig[idx[f"a_{s}"], idx[f"a_{s}"]] + noise ** 2
    if heat_used:
        v1, v2 = var_rel("IT"), var_rel("HEAT") + 0.005 ** 2; wb = (1 / v1) / (1 / v1 + 1 / v2)
        pI, pH = pres["IT"], pres["HEAT"]
        w1 = np.where(pI & pH, wb, np.where(pI, 1.0, np.where(pH, 0.0, wb)))
        IT_c = [("IT", w1), ("HEAT", 1 - w1)]
    else:
        IT_c = [("IT", np.ones(n))]
    yparts_i = sum(yi[s] for s in parts)
    def parts_c(wt):
        out = []
        for s in parts:
            out += [(c, w_ * wt) for c, w_ in IT_c] if s == "IT" else [(s, wt)]
        return out
    if topo == "A":
        mI = pres["INC"].astype(float)
        sh = {s: yi[s].sum() for s in parts}; tot_sh = sum(sh.values())
        v_parts = sum((sh[s] / tot_sh) ** 2 * var_rel(s) for s in parts if f"a_{s}" in idx) + Sig[idx["delta"], idx["delta"]] + noise ** 2
        wi = (1 / var_rel("INC")) / (1 / var_rel("INC") + 1 / v_parts)
        tw = mI * (1 - wi) + (1 - mI)
        TOT_c = [("INC", mI * wi)] + parts_c(tw); dw = tw
    else:
        TOT_c = parts_c(np.ones(n)); dw = np.ones(n)
    ITc = [comp(s, w_) for s, w_ in IT_c]; TOTc = [comp(s, w_) for s, w_ in TOT_c]
    Sd, Sde = dt * (yparts_i * dw).sum(), dt * (ef * yparts_i * dw).sum()
    Wc = comp("WATER", np.ones(n)) if "WATER" in sens else None
    if Wc is not None:
        Wc = dict(Wc, S=Wc["S"] / dt, St=Wc["St"] / dt)
    ef_unc = ef_rel_unc if ef_rel_unc is not None else CFG["EF_REL_UNC_HOURLY"]
    def totals(B, eps=None):
        def acc(cs, key="S", keyt="St"):
            out = 0.0
            for c in cs:
                a = np.exp(B[:, idx[f"a_{c['s']}"]]); dd = B[:, idx[f"d_{c['s']}"]] if c["has_d"] else 0.0
                out = out + a * (c[key] + dd * c[keyt])
            return out
        E_IT = acc(ITc); E_TOT = acc(TOTc) + B[:, idx["delta"]] * Sd; E_C = acc(TOTc, "Se", "Set") + B[:, idx["delta"]] * Sde
        res = dict(PUE=E_TOT / E_IT, CUE=E_C * (1 + (0 if eps is None else eps)) / E_IT / 1000)
        if Wc is not None:
            res["WUE"] = acc([Wc]) / E_IT
        return res
    def series(cs):   # reconciled 15-min series: sum_c w_c(t) exp(alpha_c) (1 + d_c tau) y_c(t), at the posterior mean
        out = np.zeros(n)
        for s_, w_ in cs:
            dd = mu[idx[f"d_{s_}"]] if f"d_{s_}" in idx else 0.0
            out = out + w_ * np.exp(mu[idx[f"a_{s_}"]]) * (1 + dd * tau) * yi[s_]
        return out
    profile = dict(IT=series(IT_c), TOT=series(TOT_c) + mu[idx["delta"]] * yparts_i * dw)
    rng = rng or np.random.default_rng(0); nmc = n_mc or CFG["N_MC"]
    counts = rng.multinomial(nmc, wk); Bs = []
    for (mu_k, S_k), c in zip(comps, counts):
        if c == 0:
            continue
        try:
            L = np.linalg.cholesky(S_k + 1e-14 * np.eye(p))
        except np.linalg.LinAlgError:
            ev_, V_ = np.linalg.eigh(S_k); L = V_ * np.sqrt(np.clip(ev_, 0, None))
        Bs.append(mu_k + rng.standard_normal((c, p)) @ L.T)
    B = np.vstack(Bs)
    samples = totals(B, rng.normal(0, ef_unc, nmc))
    point = {k: float(np.median(v_)) for k, v_ in samples.items()}
    out = dict(point=point, samples=samples, flags=flags, lags=lags, bf=bfs, fault_prob=fault_prob, profile=profile, insitu=insitu_set, heat_used=heat_used,
               bma=[[e_[0], e_[1], e_[2], round(float(l_), 4)] for e_, l_ in zip(entries, logev)] if len(logev) else [])
    if return_internal:
        out["internal"] = dict(names=names, mu=mu, Sig=Sig, mu0=mu0, sd0=sd0, totals=totals, n_rows=len(v), groups=list(np.unique(G)), ef_unc=ef_unc,
                               model_weights={f"{models[i][0]}@{models[i][1]}": float(w_) for i, w_ in zip(keep_m, wk)})
    return out

ESTIMATORS = {
    "B0": lambda Y, m, t, e, me, **k: est_naive(Y, m, t, e, me),
    "B1": lambda Y, m, t, e, me, **k: est_gum(Y, m, t, e, me, **k),
    "B2": lambda Y, m, t, e, me, **k: est_twin(Y, m, t, e, me, thermal=False, water=False, **k),
    "P": lambda Y, m, t, e, me, **k: est_twin(Y, m, t, e, me, **k),
    "P-flat": lambda Y, m, t, e, me, **k: est_twin(Y, m, t, e, me, priors=False, **k),
    "P-noalign": lambda Y, m, t, e, me, **k: est_twin(Y, m, t, e, me, align=False, **k),
    "P-norobust": lambda Y, m, t, e, me, **k: est_twin(Y, m, t, e, me, robust=False, **k),
    "P-cert": lambda Y, m, t, e, me, **k: est_twin(Y, m, t, e, me, insitu=False, **k),        # certificates trusted everywhere
    "P-heat": lambda Y, m, t, e, me, **k: est_twin(Y, m, t, e, me, thermal_gate=False, **k),  # thermal balance always on
    "P-water": lambda Y, m, t, e, me, **k: est_twin(Y, m, t, e, me, water=True, **k),         # + cooling-tower water balance
}
METHODS = list(ESTIMATORS)

# %%
#@title 10. Scoring rules: accuracy, calibration, CRPS, grades
def crps_samples(s, y):
    s = np.sort(s); n = len(s)
    return np.mean(np.abs(s - y)) - np.sum((2 * np.arange(1, n + 1) - n - 1) * s) / n ** 2

def score(est, y_true, metric):
    pt = est["point"].get(metric, np.nan)
    row = dict(metric=metric, truth=y_true, point=pt, err=pt - y_true, abs_err=abs(pt - y_true), rel_err=(pt - y_true) / y_true)
    edges = CFG["PUE_EDGES"] if metric == "PUE" else (CFG["WUE_EDGES"] if metric == "WUE" else None)
    if edges is not None:
        g_t = int(grade_of(y_true, edges)); g_p = int(grade_of(pt, edges))
        row.update(grade_true=g_t, grade_point=g_p, grade_ok=g_p == g_t)
    s = None if est.get("samples") is None else est["samples"].get(metric)
    if s is not None:
        s = s[np.isfinite(s)]
        q = np.quantile(s, [0.025, 0.05, 0.5, 0.95, 0.975])
        row.update(sd=s.std(), q025=q[0], q05=q[1], q50=q[2], q95=q[3], q975=q[4], cover90=(q[1] <= y_true <= q[3]),
                   cover95=(q[0] <= y_true <= q[4]), width95=q[4] - q[0], crps=crps_samples(s, y_true), pit=float(np.mean(s <= y_true)))
        if edges is not None:
            gs = grade_of(s, edges); probs = np.bincount(gs, minlength=7) / len(gs)
            g_guard = int(grade_of(q[3], edges))   # guarded: claim a grade only if 95% sure the value is within its limit
            row.update(p_true_grade=probs[g_t], p_max=probs.max(), decidable95=probs.max() >= 0.95, grade_guarded=g_guard,
                       guarded_ok=g_guard == g_t, consumer_risk=g_p < g_t, producer_risk=g_p > g_t,
                       guarded_consumer=g_guard < g_t, guarded_producer=g_guard > g_t)
    return row

def profile_errors(prof, truth):
    """Interval-level accuracy: hourly and monthly PUE errors of the reconciled series (milli-PUE is applied later)."""
    if prof is None:
        return {}
    n4 = len(truth) // 4 * 4
    it_h = prof["IT"][:n4].reshape(-1, 4).sum(1); tot_h = prof["TOT"][:n4].reshape(-1, 4).sum(1)
    tIT = truth["IT"].values[:n4].reshape(-1, 4).sum(1); tTOT = truth["TOTAL"].values[:n4].reshape(-1, 4).sum(1)
    ok = (it_h > 0) & (tIT > 0)
    e_h = tot_h[ok] / it_h[ok] - tTOT[ok] / tIT[ok]
    mon = truth.index.month.values
    df = pd.DataFrame(dict(m=mon, I=prof["IT"], T=prof["TOT"], tI=truth["IT"].values, tT=truth["TOTAL"].values)).groupby("m").sum()
    e_m = df["T"] / df["I"] - df["tT"] / df["tI"]
    return dict(pue_hour_mae=float(np.mean(np.abs(e_h))), pue_hour_p95=float(np.quantile(np.abs(e_h), 0.95)),
                pue_month_mae=float(np.mean(np.abs(e_m))), pue_month_max=float(np.max(np.abs(e_m))))

def run_task(task, fac_entry, methods=None, n_mc=None, return_estimates=False, method_kw=None):
    fac, topo, fault, sev, seed = task
    truth, meta, tm = fac_entry["truth"], fac_entry["meta"], fac_entry["truth_metrics"]
    wx = (truth["T_db"].values, truth["RH"].values)
    r = rng_for("task", *task); meters = make_meters(meta, topo, seed)
    Y0 = make_readings(truth, meters, r); Y, info = apply_fault(Y0, truth, fault, sev, r)
    # estimators see an imperfect grid-intensity dataset: systematic error (EF_REL_UNC_HOURLY) plus 2% hourly noise
    ef = truth["EF"].values.astype(float) * (1 + r.normal(0, CFG["EF_REL_UNC_HOURLY"])) * (1 + r.normal(0, 0.02, len(truth)))
    rows = []; ests = {}
    for mth in (methods or METHODS):
        t0 = time.perf_counter()
        est = ESTIMATORS[mth](Y, meta, topo, ef, meters, n_mc=n_mc, rng=rng_for("mc", *task, mth), wx=wx, **(method_kw or {}).get(mth, {}))
        ms = 1000 * (time.perf_counter() - t0); ests[mth] = est; perr = profile_errors(est.get("profile"), truth)
        for metric in ("PUE", "WUE", "CUE"):
            if not np.isfinite(tm[metric]) or metric not in est["point"] or not np.isfinite(est["point"][metric]):
                continue
            row = score(est, tm[metric], metric)
            row.update(facility=fac, topology=topo, fault=fault, severity=float(sev), seed=seed, method=mth, ms=ms, sign=info.get("sign", 0),
                       faulted=",".join(info["faulted"]), components=info.get("components", ""),
                       flags=",".join(est.get("flags", [])), lags=json.dumps(est.get("lags", {})))
            if metric == "CUE":
                row["cue_annualEF_point"] = est["point"].get("CUE_annualEF", np.nan)
            if metric == "PUE":
                row.update(perr); row["insitu"] = ",".join(est.get("insitu", [])); row["heat_used"] = est.get("heat_used", np.nan)
            rows.append(row)
    return (rows, ests, Y, meters, info) if return_estimates else rows
