# %% [markdown]
# ## Stage 6: EU grades as conformity assessment under uncertainty
# Three analyses:
# 1. **Grade risks in the grid.** For each estimator: wrong-grade rate under *simple acceptance* (grade of the point estimate) and *guarded acceptance* (ILAC-G8 / JCGM 106: a grade is claimed only if the 95% upper bound lies within its limit). We report consumer risk (graded better than deserved) and producer risk (graded worse).
# 2. **Population headline (GPU).** A synthetic population of EU-like facilities: PUE distribution matched to the EU-reported weighted mean of 1.36 and national averages of 1.15 to 1.66; WUE matched to the mean of 0.58, with 25% dry-cooled. Four metering and decision scenarios are compared. **The metering mix, fault prevalence and calibration ages are assumptions, listed in Table T15 and stress-tested in a sensitivity analysis.** The twin's correction factors come from the grid results, not from assumptions.
# 3. **Decision-sufficient metering.** The largest IT-meter uncertainty at which a grade is still decidable at 95% confidence, as a function of the true PUE and topology.

# %%
#@title 20. Grade risks in the experiment grid
def stage_grade_risk():
    g = GRID[GRID.metric.isin(["PUE", "WUE"]) & GRID.grade_true.notna()]; rows = []
    for metric in ("PUE", "WUE"):
        for m in ALL_METHODS:
            x = g[(g.metric == metric) & (g.method == m)]
            if x.empty:
                continue
            r = dict(Metric=metric, Method=METHOD_STYLE[m]["label"], n=len(x), Wrong_simple=100 * (1 - x.grade_ok.mean()),
                     Consumer_simple=100 * (x.grade_point < x.grade_true).mean(), Producer_simple=100 * (x.grade_point > x.grade_true).mean())
            if x["grade_guarded"].notna().any():
                r.update(Wrong_guarded=100 * (1 - x.guarded_ok.astype(float).mean()), Consumer_guarded=100 * x.guarded_consumer.astype(float).mean(),
                         Producer_guarded=100 * x.guarded_producer.astype(float).mean(), Undecidable95=100 * (1 - x.decidable95.astype(float).mean()),
                         Mean_P_true_grade=x.p_true_grade.mean())
            rows.append(r)
    t = save_table(pd.DataFrame(rows), "T14_grade_risks", caption="Grade-assignment risks in the grid (%): simple vs guarded acceptance.", float_fmt="%.2f")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7))
    tp = t[t.Metric == "PUE"].set_index("Method"); labs = [METHOD_STYLE[m]["label"] for m in MAIN]; tp = tp.loc[[l for l in labs if l in tp.index]]
    xx = np.arange(len(tp)); w = 0.2
    ax[0].bar(xx - 1.5 * w, tp.Consumer_simple, w, color=OKABE[1], label="Consumer risk, simple")
    ax[0].bar(xx - 0.5 * w, tp.Producer_simple, w, color=OKABE[0], label="Producer risk, simple")
    if "Consumer_guarded" in tp:
        ax[0].bar(xx + 0.5 * w, tp.Consumer_guarded.fillna(0), w, color=OKABE[1], alpha=0.45, hatch="//", label="Consumer risk, guarded")
        ax[0].bar(xx + 1.5 * w, tp.Producer_guarded.fillna(0), w, color=OKABE[0], alpha=0.45, hatch="//", label="Producer risk, guarded")
    ax[0].set_xticks(xx); ax[0].set_xticklabels([l.replace(", ", "\n") for l in tp.index], fontsize=6.5); ax[0].set_ylabel("% of facility-years")
    ax[0].set_title("(a) PUE grade risks"); ax[0].legend(frameon=False, fontsize=6)
    bins = np.linspace(0, 1, 11)
    for m in ("B1", "P"):
        x = g[(g.metric == "PUE") & (g.method == m) & g.p_max.notna()]
        if x.empty:
            continue
        k = np.digitize(x.p_max, bins) - 1; obs = x.grade_ok.astype(float).groupby(k).mean(); conf = x.p_max.groupby(k).mean(); cnt = x.groupby(k).size()
        ax[1].plot(conf, obs, marker="o", color=METHOD_STYLE[m]["color"], label=METHOD_STYLE[m]["label"])
    ax[1].plot([0, 1], [0, 1], "k--", lw=0.8); ax[1].set_xlabel("Stated probability of the assigned grade"); ax[1].set_ylabel("Observed share correct")
    ax[1].set_title("(b) Are grade probabilities honest?"); ax[1].legend(frameon=False, fontsize=6.5)
    fig.tight_layout(); savefig(fig, "F10_grade_risks")
    return {}

run_stage("grade_risk", stage_grade_risk, outputs=["tables/T14_grade_risks.csv", "figures/F10_grade_risks.pdf"])

# %%
#@title 20b. WUE grading at the near-boundary site: IT-meter faults move the WUE grade through the shared denominator
def stage_wue_boundary():
    nb = [k for k, v in FAC.items() if v["meta"].get("wue_target")]
    if not nb:
        return {}
    site = nb[0]; tw = FAC[site]["truth_metrics"]["WUE"]
    g = GRID[(GRID.facility == site) & (GRID.metric == "WUE") & GRID.method.isin(["B0", "B1", "B2", "P-cert", "P", "P-water"])].copy()
    g["Fault_group"] = np.where(g.fault == "none", "no fault", np.where(g.fault.str.endswith("_IT"), "IT-meter faults", "other faults"))
    t = g.groupby(["Fault_group", "method"]).agg(n=("grade_ok", "size"), WUE_MAE=("abs_err", "mean"), Wrong=("grade_ok", lambda x: 100 * (1 - x.astype(float).mean())),
                                                Consumer=("consumer_risk", lambda x: 100 * x.astype(float).mean()),
                                                Wrong_guarded=("guarded_ok", lambda x: 100 * (1 - x.astype(float).mean())),
                                                Undecidable95=("decidable95", lambda x: 100 * (1 - x.astype(float).mean()))).reset_index()
    t["WUE_MAE"] *= 1000
    save_table(t, "T14b_wue_boundary", caption=f"WUE grading at {site} (true WUE {tw:.3f} L/kWh, {100 * (tw / 0.4 - 1):.1f}% above the 0.4 class limit): error (mL/kWh) and grade risks (%) by fault group. IT-meter faults shift WUE through the shared IT denominator.", float_fmt="%.2f")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.5))
    for m in ("B0", "P"):
        x = g[(g.method == m) & (g.fault.isin(["bias_IT", "drift_IT"]))]
        ax[0].scatter(100 * x.severity * np.where(x.sign != 0, x.sign, 1) * np.where(x.fault == "drift_IT", 0.5, 1), x.point, s=5, alpha=0.5,
                      color=METHOD_STYLE[m]["color"], label=METHOD_STYLE[m]["label"])
        if m == "P":
            ax[0].errorbar(100 * x.severity * np.where(x.sign != 0, x.sign, 1) * np.where(x.fault == "drift_IT", 0.5, 1) + 0.15, x.point,
                           yerr=[x.point - x.q025, x.q975 - x.point], fmt="none", ecolor=METHOD_STYLE[m]["color"], alpha=0.15, lw=0.6)
    ax[0].axhline(tw, color="k", lw=0.8, label="true WUE"); ax[0].axhline(0.4, color=OKABE[1], ls="--", lw=0.8, label="class limit 0.4")
    ax[0].set_xlabel("Signed IT-meter error, % (drift: mean over the year)"); ax[0].set_ylabel("Reported WUE, L/kWh"); ax[0].legend(frameon=False, fontsize=6)
    ax[0].set_title("(a) IT error propagates into WUE")
    tt = t[t.Fault_group != "other faults"]; groups = list(dict.fromkeys(tt.Fault_group)); meths = [m for m in ("B0", "B1", "P-cert", "P-water", "P") if m in set(tt.method)]
    xx = np.arange(len(groups)); w = 0.8 / len(meths)
    for k, m in enumerate(meths):
        y = [tt[(tt.Fault_group == gname) & (tt.method == m)].Wrong.mean() for gname in groups]
        ax[1].bar(xx + (k - (len(meths) - 1) / 2) * w, y, w, color=METHOD_STYLE[m]["color"], label=METHOD_STYLE[m]["label"])
        if m in ("P-cert", "P"):
            yg = [tt[(tt.Fault_group == gname) & (tt.method == m)].Wrong_guarded.mean() for gname in groups]
            ax[1].scatter(xx + (k - (len(meths) - 1) / 2) * w, yg, marker="v", color="k", s=12, zorder=3, label="guarded acceptance" if m == "P-cert" else None)
    ax[1].set_xticks(xx); ax[1].set_xticklabels(groups); ax[1].set_ylabel("WUE grade wrong, %"); ax[1].legend(frameon=False, fontsize=6)
    ax[1].set_title("(b) WUE grade errors near a class limit")
    fig.tight_layout(); savefig(fig, "F10b_wue_boundary")
    return {"site": site, "true_wue": tw}

run_stage("wue_boundary", stage_wue_boundary, outputs=["tables/T14b_wue_boundary.csv", "figures/F10b_wue_boundary.pdf"])

# %%
#@title 21. Population headline: how many EU grades can be trusted? (GPU)
POP_ASSUMPTIONS = dict(
    pue_median_minus1=0.32, pue_sigma=0.45,          # PUE-1 lognormal: mean PUE ~1.35, 5-95% ~1.15-1.67 (EU national averages 1.15-1.66)
    wue_median=0.40, wue_sigma=0.85, dry_share=0.25,  # mean WUE ~0.57 L/kWh among water-using sites (EU mean 0.58)
    share_A=0.5,                                      # share with an incomer meter for the total
    it_mix=(0.2, 0.5, 0.3),                           # IT meter classes 0.5 / 1 / 2 %
    inc_mix=(0.7, 0.3), over_mix=(0.6, 0.4), water_mix=(0.7, 0.3),   # INC 0.5/1 %, overhead 1/2 %, water 2/5 %
    age_max=6.0, drift=0.0025,                         # calibration age U(0, age_max) years; drift 1-sd per year
    fault_rate=0.10, fault_lo=0.02, fault_hi=0.05,     # prevalence and size of an undetected IT-meter gross error
    gap_mean=0.05, dist_lo=0.005, dist_hi=0.02,        # mean missing-data share; unmetered distribution loss (topology B)
)

def _t(x):
    return torch.as_tensor(x, device=DEVICE, dtype=torch.float64)

def simulate_population(A, scenario, N, seed, twin_res):
    """Returns per-facility truth, reported value and stated uncertainty for PUE and WUE under one metering/decision scenario."""
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    U = lambda *s: torch.rand(*s, generator=g, device=DEVICE, dtype=torch.float64)
    Nn = lambda *s: torch.randn(*s, generator=g, device=DEVICE, dtype=torch.float64)
    def choice(vals, probs):
        u = U(N); c = torch.cumsum(_t(probs), 0); return _t(vals)[torch.searchsorted(c, u.contiguous()).clamp(max=len(vals) - 1)]
    pue = 1 + A["pue_median_minus1"] * torch.exp(A["pue_sigma"] * Nn(N))
    dry = U(N) < A["dry_share"]; wue = torch.where(dry, _t(0.0), A["wue_median"] * torch.exp(A["wue_sigma"] * Nn(N)))
    topoA = U(N) < A["share_A"]
    up = scenario in ("S1", "S2", "S3")
    it_c = _t(0.5).expand(N) if up else choice([0.5, 1, 2], A["it_mix"]); inc_c = _t(0.5).expand(N) if up else choice([0.5, 1], A["inc_mix"])
    ov_c = choice([1, 2], A["over_mix"]); w_c = choice([2, 5], A["water_mix"])
    age = U(N) * (1.0 if up else A["age_max"]); s3 = np.sqrt(3)
    sd = lambda c: torch.sqrt((c / 100 / s3) ** 2 + (A["drift"] * (age + 0.5)) ** 2)
    e_it, e_inc, e_ov, e_w = sd(it_c) * Nn(N), sd(inc_c) * Nn(N), sd(ov_c) * Nn(N), sd(w_c) * Nn(N)
    miss = torch.distributions.Beta(_t(1.0), _t(1 / A["gap_mean"] - 1)).sample((N,)).to(DEVICE) if A["gap_mean"] > 0 else torch.zeros(N, device=DEVICE, dtype=torch.float64)
    e_gap = 0.05 * miss * Nn(N)
    fault = (U(N) < A["fault_rate"]).double() * (A["fault_lo"] + (A["fault_hi"] - A["fault_lo"]) * U(N)) * torch.sign(Nn(N))
    dist = A["dist_lo"] + (A["dist_hi"] - A["dist_lo"]) * U(N)
    if scenario in ("S2", "S3"):   # twin: residual fraction of the gross error (from grid), unmetered loss estimated within its prior
        fault = fault * torch.where(topoA, _t(twin_res["A"]), _t(twin_res["B"]))
        dist_hat = dist + 0.006 * Nn(N)
    else:
        dist_hat = torch.zeros(N, device=DEVICE, dtype=torch.float64)
    e_IT = e_it + e_gap + fault
    over_parts = pue / (1 + dist) - 1
    rep_A = pue * (1 + e_inc) / (1 + e_IT)
    rep_B = (1 + e_IT + over_parts * (1 + e_ov)) * (1 + dist_hat) / (1 + e_IT)
    pue_rep = torch.where(topoA, rep_A, rep_B)
    wue_rep = wue * (1 + e_w) / (1 + e_IT)
    if scenario in ("S0", "S1"):   # operator's GUM using nameplate classes only
        u_pue = torch.where(topoA, pue_rep * torch.sqrt((inc_c / 100 / s3) ** 2 + (it_c / 100 / s3) ** 2),
                            (pue_rep - 1) * torch.sqrt((ov_c / 100 / s3) ** 2 + (it_c / 100 / s3) ** 2))
        u_w = wue_rep * torch.sqrt((w_c / 100 / s3) ** 2 + (it_c / 100 / s3) ** 2)
    else:   # twin's stated uncertainty: class + drift + gap + residual fault + unmetered-loss terms
        res = torch.where(topoA, _t(twin_res["A"]), _t(twin_res["B"])) * (A["fault_lo"] + A["fault_hi"]) / 2 * np.sqrt(A["fault_rate"])
        uit = torch.sqrt(sd(it_c) ** 2 + (0.05 * miss) ** 2 + res ** 2)
        u_pue = torch.where(topoA, pue_rep * torch.sqrt(sd(inc_c) ** 2 + uit ** 2), torch.sqrt(((pue_rep - 1) ** 2) * (sd(ov_c) ** 2 + uit ** 2) + (pue_rep * 0.006) ** 2))
        u_w = wue_rep * torch.sqrt(sd(w_c) ** 2 + uit ** 2)
    return dict(pue=pue, pue_rep=pue_rep, u_pue=u_pue, wue=wue, wue_rep=wue_rep, u_w=u_w, dry=dry)

def grade_risks(true, rep, u, edges, guarded):
    e = _t(edges); gt = torch.searchsorted(e, true.contiguous()); val = rep + 1.645 * u if guarded else rep
    gr = torch.searchsorted(e, val.contiguous())
    lo = torch.cat([_t([-1e9]), e])[gr]; hi = torch.cat([e, _t([1e9])])[gr]
    nd = torch.distributions.Normal(rep, torch.clamp(u, min=1e-9)); p_in = nd.cdf(hi) - nd.cdf(lo)
    cover = (torch.abs(rep - true) <= 1.96 * u).double().mean()
    return dict(wrong=100 * (gr != gt).double().mean().item(), consumer=100 * (gr < gt).double().mean().item(), producer=100 * (gr > gt).double().mean().item(),
                undecidable=100 * (p_in < 0.95).double().mean().item(), cover95=100 * cover.item())

def twin_residuals():
    b = GRID[(GRID.metric == "PUE") & (GRID.fault == "bias_IT")].pivot_table(index=["facility", "topology", "severity", "seed"], columns="method", values="abs_err").reset_index()
    out = {}
    for topo in ("A", "B"):
        x = b[b.topology == topo]; out[topo] = float(np.clip((x["P"] / x["B0"].clip(lower=1e-6)).median(), 0, 1))
    return out

def stage_population():
    if torch is None:
        raise RuntimeError("PyTorch is required for the population study")
    tw = twin_residuals(); N = CFG["N_POP"]; rows = []
    for scn, lab in (("S0", "S0 current practice"), ("S1", "S1 recalibrated class-0.5 meters"), ("S2", "S2 S1 + digital twin"), ("S3", "S3 S2 + guarded acceptance")):
        P = simulate_population(POP_ASSUMPTIONS, scn, N, 11, tw)
        for metric, (t_, r_, u_, ed) in {"PUE": (P["pue"], P["pue_rep"], P["u_pue"], CFG["PUE_EDGES"]),
                                         "WUE": (P["wue"][~P["dry"]], P["wue_rep"][~P["dry"]], P["u_w"][~P["dry"]], CFG["WUE_EDGES"])}.items():
            rr = grade_risks(t_, r_, u_, ed, guarded=(scn == "S3")); rows.append(dict(Scenario=lab, Metric=metric, **rr))
    pop = save_table(pd.DataFrame(rows), "T16_population_headline", caption=f"Synthetic EU-like population (N = {N:,}): share of facilities (%) with a wrong grade, consumer/producer risk, grade undecidable at 95%, and coverage of the stated 95% interval.", float_fmt="%.2f")
    save_table(pd.DataFrame([(k, str(v)) for k, v in POP_ASSUMPTIONS.items()] + [("twin_residual_fraction_A (from grid)", f"{tw['A']:.3f}"), ("twin_residual_fraction_B (from grid)", f"{tw['B']:.3f}")],
                            columns=["Assumption", "Value"]), "T15_population_assumptions", caption="Assumptions of the population study.")
    sens = []
    vary = dict(it_mix=[(0.5, 0.4, 0.1), (0.05, 0.35, 0.6)], drift=[0.001, 0.005], age_max=[3.0, 10.0], fault_rate=[0.03, 0.2],
                pue_sigma=[0.3, 0.6], share_A=[0.2, 0.8], gap_mean=[0.01, 0.15])
    base = grade_risks(*(lambda P: (P["pue"], P["pue_rep"], P["u_pue"]))(simulate_population(POP_ASSUMPTIONS, "S0", N // 2, 21, tw)), CFG["PUE_EDGES"], False)["wrong"]
    for k, (lo, hi) in vary.items():
        res = []
        for vv in (lo, hi):
            A2 = dict(POP_ASSUMPTIONS); A2[k] = vv; P = simulate_population(A2, "S0", N // 2, 21, tw)
            res.append(grade_risks(P["pue"], P["pue_rep"], P["u_pue"], CFG["PUE_EDGES"], False)["wrong"])
        sens.append(dict(Assumption=k, low=str(lo), high=str(hi), wrong_low=res[0], wrong_high=res[1]))
    sens = pd.DataFrame(sens); save_table(sens, "T17_population_sensitivity", caption="Sensitivity of the S0 PUE wrong-grade share (%) to each assumption.", float_fmt="%.2f")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    scn = pop.Scenario.unique(); xx = np.arange(len(scn)); w = 0.2
    for j, (metric, col) in enumerate((("PUE", OKABE[0]), ("WUE", OKABE[2]))):
        d = pop[pop.Metric == metric].set_index("Scenario").loc[scn]
        ax[0].bar(xx + (j - 0.5) * 2 * w - w / 2, d.wrong, w, color=col, label=f"{metric}: wrong grade")
        ax[0].bar(xx + (j - 0.5) * 2 * w + w / 2, d.undecidable, w, color=col, alpha=0.4, hatch="//", label=f"{metric}: undecidable at 95%")
    short = {"S0": "S0\ncurrent", "S1": "S1\nrecalibrated", "S2": "S2\n+ twin", "S3": "S3\n+ guarded"}
    ax[0].set_xticks(xx); ax[0].set_xticklabels([short[s.split(" ")[0]] for s in scn], fontsize=6.5); ax[0].set_ylabel("% of facilities")
    cov = pop[pop.Metric == "PUE"].set_index("Scenario").loc[scn].cover95
    top = pop.groupby("Scenario")[["wrong", "undecidable"]].max().max(axis=1).loc[scn]
    for i, (c, t_) in enumerate(zip(cov, top)):
        ax[0].text(i, t_ + 0.8, f"PUE 95% interval\ncovers truth: {c:.0f}%", ha="center", fontsize=5.5, color="0.3")
    ax[0].set_ylim(0, top.max() * 1.3)
    ax[0].legend(frameon=False, fontsize=6); ax[0].set_title("(a) Trustworthy EU grades by scenario")
    s_ = sens.assign(span=lambda d: (d.wrong_high - d.wrong_low).abs()).sort_values("span")
    for i, r in enumerate(s_.itertuples()):
        ax[1].barh(i, r.wrong_low - base, left=base, color=OKABE[0], alpha=0.7); ax[1].barh(i, r.wrong_high - base, left=base, color=OKABE[1], alpha=0.7)
    ax[1].axvline(base, color="k", lw=0.8); ax[1].set_yticks(range(len(s_))); ax[1].set_yticklabels(s_.Assumption, fontsize=6.5)
    ax[1].set_xlabel("S0 wrong PUE grades, %"); ax[1].set_title("(b) Sensitivity (blue low, orange high)")
    fig.tight_layout(); savefig(fig, "F11_population_headline")
    s0 = pop[(pop.Scenario.str.startswith("S0")) & (pop.Metric == "PUE")].iloc[0]
    return {"S0_PUE_wrong_pct": round(s0.wrong, 2), "S0_PUE_undecidable_pct": round(s0.undecidable, 2), "twin_res": tw}

run_stage("population", stage_population, outputs=["tables/T16_population_headline.csv", "tables/T17_population_sensitivity.csv", "figures/F11_population_headline.pdf"])
print(pd.read_csv(DIRS["tables"] / "T16_population_headline.csv").round(2).to_string(index=False))

# %%
#@title 22. Decision-sufficient metering: the IT-meter accuracy a grade actually needs
def p_correct(x, sigma, edges):
    e = np.asarray(edges); k = np.searchsorted(e, x, side="left")
    lo = np.r_[-np.inf, e][k]; hi = np.r_[e, np.inf][k]
    return stats.norm.cdf((hi - x) / sigma) - stats.norm.cdf((lo - x) / sigma)

def required_u(x, sig_fn, edges, target=0.95, umax=0.2):
    lo = np.zeros_like(x); hi = np.full_like(x, umax); feas = p_correct(x, np.maximum(sig_fn(x, np.zeros_like(x)), 1e-12), edges) >= target
    for _ in range(60):
        mid = (lo + hi) / 2; ok = p_correct(x, np.maximum(sig_fn(x, mid), 1e-12), edges) >= target
        lo = np.where(ok, mid, lo); hi = np.where(ok, hi, mid)
    return np.where(feas, lo, np.nan)

def stage_min_metering():
    x = np.linspace(1.03, 2.0, 4000); u_inc = 0.5 / 100 / np.sqrt(3); u_ov = 1.0 / 100 / np.sqrt(3)
    sigA = lambda p, u: p * np.sqrt(u_inc ** 2 + u ** 2); sigB = lambda p, u: (p - 1) * np.sqrt(u_ov ** 2 + u ** 2)
    u_dist = 0.006   # unmetered distribution losses estimated by the twin to +/-0.6% of total (topology B without loss metering)
    sigBu = lambda p, u: np.sqrt(sigB(p, u) ** 2 + (p * u_dist) ** 2)
    rA, rB, rBu = required_u(x, sigA, CFG["PUE_EDGES"]), required_u(x, sigB, CFG["PUE_EDGES"]), required_u(x, sigBu, CFG["PUE_EDGES"])
    xw = np.linspace(0.02, 1.4, 4000); u_wm = 2.0 / 100 / np.sqrt(3)
    rW = required_u(xw, lambda w, u: w * np.sqrt(u_wm ** 2 + u ** 2), CFG["WUE_EDGES"])
    rng = np.random.default_rng(3); popx = 1 + POP_ASSUMPTIONS["pue_median_minus1"] * np.exp(POP_ASSUMPTIONS["pue_sigma"] * rng.standard_normal(200000))
    rows = []
    for cls in (0.2, 0.5, 1.0, 2.0):
        u = cls / 100 / np.sqrt(3)
        for topo, f in (("A", sigA), ("B", sigB), ("B + unmetered losses", sigBu)):
            rows.append(dict(IT_meter_class_pct=cls, Topology=topo, share_decidable_95=100 * (p_correct(popx, f(popx, np.full_like(popx, u)), CFG["PUE_EDGES"]) >= 0.95).mean()))
    t = save_table(pd.DataFrame(rows), "T18_decision_sufficient_metering", caption="Share of the EU-like PUE population (%) whose grade is decidable at 95% confidence, by IT-meter class and topology (incomer 0.5%, overhead submeters 1%).", float_fmt="%.1f")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7))
    ax[0].plot(x, 100 * rA, color=OKABE[1], lw=1, label="A: incomer meter"); ax[0].plot(x, 100 * rB, color=OKABE[0], lw=1, label="B: rebuilt total")
    ax[0].plot(x, 100 * rBu, color=OKABE[0], lw=1, ls=":", label="B + unmetered losses (±0.6%)")
    for cls, ls in ((0.2, ":"), (0.5, "--"), (1.0, "-."), (2.0, "-")):
        ax[0].axhline(100 * cls / 100 / np.sqrt(3), color="grey", lw=0.6, ls=ls); ax[0].text(1.04, 100 * cls / 100 / np.sqrt(3) * 1.1, f"class {cls}", fontsize=5.5, ha="left", color="grey")
    ax[0].set_yscale("log"); ax[0].set_ylim(0.01, 20); ax[0].set_xlabel("True PUE"); ax[0].set_ylabel("Max IT-meter u for a\n95%-decidable grade, %")
    ax[0].set_title("(a) PUE: required IT-meter uncertainty"); ax[0].legend(frameon=False, fontsize=6.5, loc="upper right")
    ax[1].plot(xw, 100 * rW, color=OKABE[2], lw=1)
    for cls, ls in ((0.5, "--"), (1.0, "-."), (2.0, "-")):
        ax[1].axhline(100 * cls / 100 / np.sqrt(3), color="grey", lw=0.6, ls=ls)
    ax[1].set_yscale("log"); ax[1].set_ylim(0.01, 50); ax[1].set_xlabel("True WUE, L/kWh"); ax[1].set_ylabel("Max IT-meter u, %\n(water meter class 2)")
    ax[1].set_title("(b) WUE: required IT-meter uncertainty")
    fig.tight_layout(); savefig(fig, "F12_decision_sufficient_metering")
    return {f"{r['Topology']}_class{r['IT_meter_class_pct']}": round(r["share_decidable_95"], 1) for r in rows}

run_stage("min_metering", stage_min_metering, outputs=["tables/T18_decision_sufficient_metering.csv", "figures/F12_decision_sufficient_metering.pdf"])
print(pd.read_csv(DIRS["tables"] / "T18_decision_sufficient_metering.csv").to_string(index=False))
