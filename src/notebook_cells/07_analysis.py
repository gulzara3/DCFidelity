# %% [markdown]
# ## Stage 5: Accuracy, calibration and robustness
# Errors are reported in milli-PUE (0.001), mL/kWh for WUE and gCO2e/kWh for CUE. Calibration is assessed with interval coverage, PIT histograms and the CRPS (a proper scoring rule). Statistical tests are paired over identical tasks: Wilcoxon signed-rank tests on absolute errors with Holm correction, and bootstrap confidence intervals for the ratio of mean absolute errors.

# %%
#@title 16. Main results table, paired tests and per-fault heatmap
SCALE = {"PUE": 1000.0, "WUE": 1000.0, "CUE": 1000.0}
UNIT = {"PUE": "milli-PUE", "WUE": "mL/kWh", "CUE": "gCO2e/kWh"}
MAIN = ["B0", "B1", "B2", "P-cert", "P"]
REAL_FAULT_PREV = 0.30   # realistic share of facility-years with a data fault (EU 2026 assessment: 70.1% of reported data judged reliable)

def prevalence_weights(faults, prev):
    """Weights that re-weight the factorial grid to a fleet in which a share `prev` of facility-years has a fault.
    Faulty tasks keep their design weights (uniform over fault types and severities). Mean weight is 1."""
    none = np.asarray(faults) == "none"
    w = np.where(none, (1 - prev) / max(none.sum(), 1), prev / max((~none).sum(), 1))
    return w / w.mean()

def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(order):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj

def boot_ratio_ci(a, b, n=2000, seed=0):
    r = np.random.default_rng(seed); idx = r.integers(0, len(a), (n, len(a)))
    rat = a[idx].mean(1) / b[idx].mean(1); return np.quantile(rat, [0.025, 0.975])

def stage_main_results():
    g = GRID.copy(); out = []
    for metric in ("PUE", "WUE", "CUE"):
        d = g[g.metric == metric]
        if d.empty:
            continue
        for m in ALL_METHODS:
            x = d[d.method == m]
            if x.empty:
                continue
            row = dict(Metric=metric, Method=METHOD_STYLE[m]["label"], n=len(x), MAE=SCALE[metric] * x.abs_err.mean(),
                       MedAE=SCALE[metric] * x.abs_err.median(), Bias=SCALE[metric] * x.err.mean(), RMSE=SCALE[metric] * np.sqrt((x.err ** 2).mean()))
            if "cover95" in x and x["cover95"].notna().any():
                row.update(Cov90=100 * x.cover90.mean(), Cov95=100 * x.cover95.mean(), Width95=SCALE[metric] * x.width95.mean(), CRPS=SCALE[metric] * x.crps.mean())
            if metric in ("PUE", "WUE"):
                row.update(GradeAcc=100 * x.grade_ok.mean())
            out.append(row)
    T6 = save_table(pd.DataFrame(out), "T6_main_results", caption="Pooled accuracy and calibration over all facilities, topologies, faults and seeds (errors in milli-units).", float_fmt="%.2f")
    tests = []
    for metric in ("PUE", "WUE", "CUE"):
        d = g[g.metric == metric]
        if d.empty:
            continue
        piv = d.pivot_table(index=["facility", "topology", "fault", "severity", "seed"], columns="method", values="abs_err")
        pairs = [("P", k) for k in ALL_METHODS if k != "P"]
        for a, m in pairs:
            if m not in piv or a not in piv:
                continue
            pr = piv[[a, m]].dropna(); stat, pval = stats.wilcoxon(pr[a], pr[m])
            lo, hi = boot_ratio_ci(pr[a].values, pr[m].values)
            tests.append(dict(Metric=metric, Comparison=f"{a} vs {m}", n=len(pr), MAE_ratio=pr[a].mean() / pr[m].mean(), CI_low=lo, CI_high=hi,
                              First_better_pct=100 * (pr[a] < pr[m]).mean(), p_value=pval))
    tt = pd.DataFrame(tests)
    if len(tt):
        tt["p_holm"] = holm(tt["p_value"].values)
    save_table(tt, "T7_paired_tests", caption="Paired comparison of absolute errors: MAE ratio of the proposed twin to each method, bootstrap 95% CI, Wilcoxon signed-rank p-value with Holm correction.", float_fmt="%.4g")
    d = g[(g.metric == "PUE") & (g.method.isin(MAIN))]
    hm = d.groupby(["fault", "method"]).abs_err.mean().unstack()[MAIN] * 1000
    hm = hm.loc[[f for f in FAULTS if f in hm.index]]
    fig, axes = plt.subplots(1, 2, figsize=(W2, 3.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    im = axes[0].imshow(np.log10(hm.values), cmap="magma_r", aspect="auto")
    axes[0].set_xticks(range(len(MAIN))); axes[0].set_xticklabels(["B0\nnaive", "B1\nGUM", "B2\nelec.", "P-cert", "P\nproposed"], fontsize=6.5)
    axes[0].set_yticks(range(len(hm))); axes[0].set_yticklabels([FAULT_LABEL[f] for f in hm.index]); axes[0].grid(False)
    for i in range(hm.shape[0]):
        for j in range(hm.shape[1]):
            axes[0].text(j, i, f"{hm.values[i, j]:.1f}", ha="center", va="center", fontsize=6.5, color="white" if np.log10(hm.values[i, j]) > np.log10(hm.values).mean() else "black")
    axes[0].set_title("(a) PUE mean absolute error, milli-PUE"); fig.colorbar(im, ax=axes[0], fraction=0.04, label="log10 MAE")
    d2 = g[(g.metric == "PUE") & (g.method.isin(MAIN))]
    data = [d2[d2.method == m].err.values * 1000 for m in MAIN]
    parts = axes[1].violinplot([np.clip(x, -120, 120) for x in data], showmedians=True, showextrema=False)
    for pc, m in zip(parts["bodies"], MAIN):
        pc.set_facecolor(METHOD_STYLE[m]["color"]); pc.set_alpha(0.7)
    axes[1].axhline(0, color="k", lw=0.6); axes[1].set_xticks(range(1, len(MAIN) + 1)); axes[1].set_xticklabels(MAIN)
    axes[1].set_ylabel("PUE error, milli-PUE (clipped at ±120)"); axes[1].set_title("(b) Error distribution, all tasks")
    fig.tight_layout(); savefig(fig, "F6_accuracy_heatmap")
    return {f"MAE_PUE_{r['Method']}": round(r["MAE"], 3) for r in out if r["Metric"] == "PUE"}

run_stage("main_results", stage_main_results, outputs=["tables/T6_main_results.csv", "tables/T7_paired_tests.csv", "figures/F6_accuracy_heatmap.pdf"])
print(pd.read_csv(DIRS["tables"] / "T6_main_results.csv").round(2).to_string(index=False))

# %%
#@title 17. Calibration: coverage curves, PIT histograms and CRPS
def stage_calibration():
    g = GRID[GRID.pit.notna()]; meths = [m for m in ("B1", "B2", "P-cert", "P", "P-flat") if m in ALL_METHODS]
    lv = np.linspace(0.05, 0.99, 25)
    fig, axes = plt.subplots(2, 3, figsize=(W2, 4.6))
    for j, metric in enumerate(("PUE", "WUE", "CUE")):
        ax = axes[0, j]; d = g[g.metric == metric]
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        for m in meths:
            x = d[d.method == m].pit.values
            if len(x):
                cov = [(np.abs(x - 0.5) <= a / 2).mean() for a in lv]; ax.plot(lv, cov, color=METHOD_STYLE[m]["color"], label=METHOD_STYLE[m]["label"])
        ax.set_title(f"{metric}: interval coverage"); ax.set_xlabel("Nominal central coverage"); ax.set_ylabel("Empirical coverage" if j == 0 else "")
        ax = axes[1, j]
        for m in ("B1", "P"):
            x = d[d.method == m].pit.values
            if len(x):
                ax.hist(x, bins=20, range=(0, 1), density=True, histtype="step", lw=1.4, color=METHOD_STYLE[m]["color"], label=METHOD_STYLE[m]["label"])
        ax.axhline(1, color="k", lw=0.6, ls=":"); ax.set_xlabel("PIT"); ax.set_ylabel("Density" if j == 0 else ""); ax.set_title(f"{metric}: PIT histogram")
    axes[0, 0].legend(frameon=False, fontsize=6); axes[1, 0].legend(frameon=False, fontsize=6)
    fig.tight_layout(); savefig(fig, "F7_calibration")
    cal = g.groupby(["metric", "method"]).agg(cover90=("cover90", "mean"), cover95=("cover95", "mean"), crps=("crps", "mean"),
                                              pit_ks=("pit", lambda x: stats.kstest(x, "uniform").statistic)).reset_index()
    detectable = ["none", "gap_MCAR_IT", "gap_MNAR_IT", "clock_IT"]   # faults a balance can absorb, vs boundary/CT errors no balance sees
    c2 = g[g.fault.isin(detectable)].groupby(["metric", "method"]).cover95.mean().rename("cover95_no_gross_fault").reset_index()
    c3 = g[g.fault == "none"].groupby(["metric", "method"]).cover95.mean().rename("cover95_no_fault").reset_index()
    cal = cal.merge(c2, on=["metric", "method"], how="left").merge(c3, on=["metric", "method"], how="left")
    save_table(cal, "T8_calibration", caption="Calibration summary: coverage, CRPS and Kolmogorov-Smirnov distance of PIT from uniform.", float_fmt="%.4f")
    return {}

run_stage("calibration", stage_calibration, outputs=["tables/T8_calibration.csv", "figures/F7_calibration.pdf"])

# %%
#@title 18. Response curves by fault severity, and topology contrast
def stage_response():
    RC = ["B0", "P-cert", "P"]   # B1 shares B0's point estimate, so it is omitted here
    g = GRID[(GRID.metric == "PUE") & (GRID.method.isin(RC))]
    faults = ["bias_IT", "drift_IT", "gap_MNAR_IT", "bias_MECH", "gap_MCAR_IT", "boundary_IT"]
    fig, axes = plt.subplots(2, 3, figsize=(W2, 4.3), sharey=False)
    for ax, f in zip(axes.flat, faults):
        d = g[g.fault == f]
        for m in RC:
            for topo, ls in (("A", "-"), ("B", "--")):
                x = d[(d.method == m) & (d.topology == topo)].groupby("severity").abs_err
                med = x.median() * 1000; q1 = x.quantile(0.25) * 1000; q3 = x.quantile(0.75) * 1000
                xs = med.index * (100 if f != "clock_IT" else 1)
                ax.plot(xs, med.values, ls=ls, marker="o", ms=2.5, color=METHOD_STYLE[m]["color"], label=f"{m} ({topo})" if f == faults[0] else None)
                if m in ("B0", "P"):
                    ax.fill_between(xs, q1.values, q3.values, color=METHOD_STYLE[m]["color"], alpha=0.12, lw=0)
        ax.set_title(FAULT_LABEL[f]); ax.set_xlabel("Severity, %"); ax.set_ylabel("|PUE error|, milli-PUE"); ax.set_yscale("log")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=6, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.02))
    fig.text(0.99, 0.005, "Solid: topology A; dashed: topology B; bands: IQR. B1 has the same point estimate as B0.", ha="right", fontsize=6)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); savefig(fig, "F8_response_curves")
    g2 = GRID[(GRID.metric == "PUE") & (GRID.method.isin(MAIN))]
    t = g2.groupby(["fault", "topology", "method"]).abs_err.mean().unstack("method")[MAIN] * 1000
    save_table(t.reset_index(), "T9_mae_by_fault_topology", caption="PUE MAE (milli-PUE) by fault and metering topology.", float_fmt="%.2f")
    return {}

run_stage("response", stage_response, outputs=["tables/T9_mae_by_fault_topology.csv", "figures/F8_response_curves.pdf"])

# %%
#@title 19. Ablations, gross-error localisation, clock alignment and runtime
def stage_ablation():
    g = GRID[GRID.metric == "PUE"]; rows = []
    for m in [k for k in ["P", "P-cert", "P-heat", "P-water", "P-flat", "P-noalign", "P-norobust", "B2"] if k in ALL_METHODS]:
        x = g[g.method == m]
        rows.append(dict(Variant=METHOD_STYLE[m]["label"], MAE=1000 * x.abs_err.mean(), MAE_no_fault=1000 * x[x.fault == "none"].abs_err.mean(),
                         Cov95=100 * x.cover95.mean(), Width95=1000 * x.width95.mean(),
                         CRPS=1000 * x.crps.mean(), MAE_clock=1000 * x[x.fault == "clock_IT"].abs_err.mean(),
                         MAE_gross=1000 * x[x.fault.isin(["bias_MECH", "ct_MECH"])].abs_err.mean(), MAE_bias_IT=1000 * x[x.fault == "bias_IT"].abs_err.mean()))
    save_table(pd.DataFrame(rows), "T10_ablations", caption="Ablation of the proposed twin (PUE, milli-PUE).", float_fmt="%.2f")
    p = g[(g.method == "P") & (g.fault.isin(["none", "bias_IT", "bias_MECH", "ct_MECH", "drift_IT"]))].copy()
    def hit(r):
        fl = set(str(r["flags"]).split(",")) - {""}; tr = set(str(r["faulted"]).split(",")) - {""}
        return pd.Series(dict(flagged=len(fl) > 0, correct=len(fl & tr) > 0, false=len(fl - tr) > 0))
    hh = pd.concat([p[["fault", "severity", "topology"]], p.apply(hit, axis=1)], axis=1)
    det = hh.groupby(["fault", "severity", "topology"]).agg(flag_rate=("flagged", "mean"), correct_rate=("correct", "mean"), false_rate=("false", "mean")).reset_index()
    save_table(det, "T11_gross_error_localisation", caption="Fault localisation (fault-hypothesis posterior > 0.5, or an in-situ calibrated gain outside twice its certificate with 95% confidence): share of runs with a flag, a correct flag, or a false flag.", float_fmt="%.3f")
    c = g[(g.method == "P") & (g.fault == "clock_IT")].copy()
    c["lag_IT"] = c["lags"].apply(lambda s: json.loads(s).get("IT", 0) if isinstance(s, str) and s else 0)
    al = (c["lag_IT"] == c["severity"]).groupby(c["severity"]).mean().rename("alignment_recovered").reset_index()
    save_table(al, "T12_clock_alignment", caption="Share of clock-offset faults whose lag was recovered exactly.", float_fmt="%.3f")
    # per facility and topology: where does the gated thermal balance switch on, and what does it change?
    pf = g[g.method.isin(["B0", "B2", "P", "P-cert", "P-heat", "P-flat"])].pivot_table(index=["facility", "topology"], columns="method", values="abs_err", aggfunc="mean") * 1000
    hu = g[g.method == "P"].groupby(["facility", "topology"]).heat_used.mean().rename("P_heat_used_pct") * 100
    pf = pf.join(hu).reset_index()
    save_table(pf, "T9b_mae_by_facility", caption="PUE MAE (milli-PUE) by facility and topology, and the share of facility-years in which the proposed twin used the thermal balance (it is used only where the electrical network cannot calibrate the IT meter).", float_fmt="%.2f")
    # interval-level accuracy: clock alignment matters for hourly PUE, drift correction for monthly PUE
    iv = g[g.method.isin(["B0", "B2", "P", "P-noalign"]) & g.pue_hour_mae.notna()]
    grp = iv.assign(case=np.where(iv.fault == "clock_IT", "clock offset " + iv.severity.astype(int).astype(str) + " x 15 min",
                                  np.where(iv.fault == "drift_IT", "IT drift", np.where(iv.fault == "none", "no fault", "other faults"))))
    ti = grp.groupby(["case", "method"]).agg(Hourly_PUE_MAE=("pue_hour_mae", "mean"), Hourly_PUE_P95=("pue_hour_p95", "mean"),
                                             Monthly_PUE_MAE=("pue_month_mae", "mean"), Monthly_PUE_max=("pue_month_max", "mean")).reset_index()
    for c in ("Hourly_PUE_MAE", "Hourly_PUE_P95", "Monthly_PUE_MAE", "Monthly_PUE_max"):
        ti[c] = 1000 * ti[c]
    save_table(ti, "T12b_interval_accuracy", caption="Interval-level PUE accuracy (milli-PUE): hourly and monthly PUE of the reconciled series. Clock alignment matters at the hourly scale; drift correction at the monthly scale.", float_fmt="%.2f")
    pc = g[(g.fault == "clock_IT") & g.method.isin(["P", "P-noalign"])].pivot_table(index=["facility", "topology", "severity", "seed"], columns="method", values="pue_hour_mae").dropna()
    al_p = stats.wilcoxon(pc["P"], pc["P-noalign"]).pvalue if len(pc) > 10 else np.nan
    rt = GRID.groupby("method").ms.median().reset_index().rename(columns={"ms": "median_ms_per_facility_year"})
    save_table(rt, "T13_runtime", caption="Median compute time per facility-year estimate (ms, one CPU core).", float_fmt="%.1f")
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.5))
    for topo, col in (("A", OKABE[1]), ("B", OKABE[0])):
        dd = det[(det.topology == topo) & (det.fault == "bias_MECH")]
        ax[0].plot(100 * dd.severity, dd.correct_rate, marker="o", color=col, label=f"cooling-meter bias, {topo}")
        dd = det[(det.topology == topo) & (det.fault == "bias_IT")]
        ax[0].plot(100 * dd.severity, dd.correct_rate, marker="s", ls="--", color=col, label=f"IT-meter bias, {topo}")
    nf = det[det.fault == "none"]["false_rate"].mean()
    ax[0].set_xlabel("Fault size, %"); ax[0].set_ylabel("Correct localisation rate"); ax[0].set_ylim(-0.02, 1.02)
    ax[0].set_title(f"(a) Gross-error localisation (false-flag rate {100 * nf:.1f}%)"); ax[0].legend(frameon=False, fontsize=6.5)
    ax[1].bar(al.severity.astype(int).astype(str), al.alignment_recovered, color=OKABE[2]); ax[1].set_ylim(0, 1.05)
    ax[1].set_xlabel("IT clock offset, 15-min intervals"); ax[1].set_ylabel("Exact lag recovered"); ax[1].set_title("(b) Clock alignment")
    cc = g[(g.fault.isin(["clock_IT", "none"])) & g.method.isin(["B0", "P-noalign", "P"])].copy()
    for m in ("B0", "P-noalign", "P"):
        x = cc[cc.method == m].groupby("severity").pue_hour_mae.mean() * 1000
        ax[2].plot(x.index * 15, x.values, marker="o", ms=3, color=METHOD_STYLE[m]["color"], label=METHOD_STYLE[m]["label"])
    ax[2].set_xlabel("IT clock offset, minutes"); ax[2].set_ylabel("Hourly PUE MAE, milli-PUE"); ax[2].set_yscale("log")
    ax[2].set_title(f"(c) Hourly PUE (P vs no-align p={al_p:.1g})"); ax[2].legend(frameon=False, fontsize=6, loc="center right")
    fig.tight_layout(); savefig(fig, "F9_detection_alignment")
    return {"false_flag_rate_no_fault": float(nf), "align_hourly_p": float(al_p)}

run_stage("ablation", stage_ablation, outputs=["tables/T10_ablations.csv", "tables/T11_gross_error_localisation.csv", "tables/T12b_interval_accuracy.csv", "tables/T9b_mae_by_facility.csv", "figures/F9_detection_alignment.pdf"])

# %%
#@title 19b. Results at realistic fault prevalence (re-weighted grid)
PREV_LEVELS = [0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 0.90, 0.97]

def wstats(x, w, metric):
    w = w / w.sum(); r = dict(MAE=SCALE[metric] * np.sum(w * x.abs_err.values))
    if x.crps.notna().all():
        r.update(CRPS=SCALE[metric] * np.sum(w * x.crps.values), Cov95=100 * np.sum(w * x.cover95.astype(float).values))
    if metric == "PUE":
        r["Grade_wrong"] = 100 * np.sum(w * (1 - x.grade_ok.astype(float).values))
        if x.consumer_risk.notna().all():
            r["Consumer_risk"] = 100 * np.sum(w * x.consumer_risk.astype(float).values)
    return r

def stage_prevalence():
    key = ["facility", "topology", "fault", "severity", "seed"]; rows = []; curves = []
    meths = [m for m in ("B0", "B1", "B2", "P-cert", "P-flat", "P") if m in ALL_METHODS]
    for metric in ("PUE", "WUE", "CUE"):
        d = GRID[(GRID.metric == metric) & GRID.method.isin(meths)]
        if d.empty:
            continue
        for prev in PREV_LEVELS + [None]:
            for m in meths:
                x = d[d.method == m].sort_values(key)
                w = prevalence_weights(x.fault.values, prev) if prev is not None else np.ones(len(x))
                r = dict(Metric=metric, Fault_prevalence="design (97%)" if prev is None else f"{int(round(100 * prev))}%", Method=METHOD_STYLE[m]["label"], method=m, prev=prev if prev is not None else 0.97)
                r.update(wstats(x, w, metric)); curves.append(r)
    C = pd.DataFrame(curves)
    tab = C[C.Fault_prevalence.isin([f"{int(100 * REAL_FAULT_PREV)}%", "design (97%)"])].drop(columns=["method", "prev"])
    save_table(tab, "T25_realistic_prevalence", caption=f"Accuracy and calibration when the grid is re-weighted to a realistic fleet ({int(100 * REAL_FAULT_PREV)}% of facility-years with a data fault) vs the stress-test design. (Figure F16: B1 shares B0's point estimate; dotted line marks the realistic fleet.)", float_fmt="%.3f")
    # weighted paired bootstrap of MAE ratios at the realistic prevalence
    d = GRID[GRID.metric == "PUE"].pivot_table(index=key, columns="method", values="abs_err").dropna().reset_index()
    rb = rng_for("prev_boot"); tests = []
    for prev in (REAL_FAULT_PREV, None):
        w = prevalence_weights(d.fault.values, prev) if prev is not None else np.ones(len(d)); pw = w / w.sum()
        for a, b in [("P", "B0"), ("P", "B2"), ("P", "P-cert"), ("P", "P-flat"), ("P", "P-heat"), ("P", "P-water")]:
            if a not in d or b not in d:
                continue
            A, B = d[a].values, d[b].values; est = np.sum(pw * A) / np.sum(pw * B); bs = []
            for _ in range(500 if QUICK else 2000):
                ii = rb.choice(len(d), len(d), p=pw); bs.append(A[ii].mean() / B[ii].mean())
            tests.append(dict(Fault_prevalence="design (97%)" if prev is None else f"{int(100 * prev)}%", Comparison=f"{a} vs {b}", MAE_ratio=est,
                              CI_low=np.quantile(bs, 0.025), CI_high=np.quantile(bs, 0.975)))
    save_table(pd.DataFrame(tests), "T26_prevalence_ratio_tests", caption="PUE MAE ratios with weighted bootstrap 95% CIs, at realistic and stress-test fault prevalence.", float_fmt="%.3f")
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.5))
    for j, (col, lab) in enumerate((("MAE", "PUE MAE, milli-PUE"), ("CRPS", "PUE CRPS, milli-PUE"), ("Cov95", "PUE 95% interval coverage, %"))):
        for m in meths:
            x = C[(C.Metric == "PUE") & (C.method == m) & C.Fault_prevalence.str.endswith("%") & ~C.Fault_prevalence.str.startswith("design")]
            if col not in x or x[col].isna().all() or (col == "MAE" and m == "B1"):   # B1 has B0's point estimate
                continue
            ax[j].plot(100 * x.prev, x[col], marker="o", ms=2.5, color=METHOD_STYLE[m]["color"], label=METHOD_STYLE[m]["label"])
        ax[j].axvline(100 * REAL_FAULT_PREV, color="grey", ls=":", lw=0.8); ax[j].set_xlabel("Facility-years with a data fault, %"); ax[j].set_ylabel(lab)
    ax[2].axhline(95, color="k", ls="--", lw=0.6); ax[0].set_title("(a) Accuracy"); ax[1].set_title("(b) Probabilistic score"); ax[2].set_title("(c) Calibration")
    h = [plt.Line2D([], [], color=METHOD_STYLE[m]["color"], marker="o", ms=2.5) for m in meths]; l = [METHOD_STYLE[m]["label"] for m in meths]
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=6.3, bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout(rect=(0, 0.1, 1, 1)); savefig(fig, "F16_prevalence")
    return {}

run_stage("prevalence", stage_prevalence, outputs=["tables/T25_realistic_prevalence.csv", "tables/T26_prevalence_ratio_tests.csv", "figures/F16_prevalence.pdf"])
print(pd.read_csv(DIRS["tables"] / "T25_realistic_prevalence.csv").query("Metric == 'PUE'").round(2).to_string(index=False))
