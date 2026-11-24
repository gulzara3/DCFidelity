# %% [markdown]
# ## Stage 3: Verifying the theory (Results 1 to 4)
# * **Result 1:** an IT-meter bias δ moves PUE by about PUE·δ when total energy has its own meter (topology A), but only by (PUE−1)·δ when the total is rebuilt from submeters that include the IT meter (topology B).
# * **Result 2:** IT energy is the shared denominator, so errors in PUE, WUE and CUE are correlated.
# * **Result 3:** the CUE bias from a time-averaged emission factor equals ρ·CV_EF·CV_E.
# * **Result 4:** the probability of a wrong grade is about Φ(−d/u), where d is the distance to the nearest class limit and u the standard uncertainty.
#
# Each result is checked numerically, and on the real ESIF and Frontier records where they apply.

# %%
#@title 11. Result 1: metering topology sets the sensitivity to IT-meter bias
def result1():
    deltas = np.array([-0.03, -0.02, -0.01, 0.01, 0.02, 0.03]); rows = []
    for k, v in FAC.items():
        d = v["truth"]; dt = CFG["DT_H"]; E_it = d["IT"].sum() * dt; E_tot = d["TOTAL"].sum() * dt; over = E_tot - E_it
        pue = E_tot / E_it; dA, dB = [], []
        for de in deltas:
            dA.append(E_tot / (E_it * (1 + de)) - pue)                 # incomer meter for the total
            dB.append((E_it * (1 + de) + over) / (E_it * (1 + de)) - pue)   # total rebuilt with the same IT meter
        sA = np.polyfit(deltas, dA, 1)[0]; sB = np.polyfit(deltas, dB, 1)[0]
        rows.append(dict(Facility=k, PUE=pue, dPUE_per_pct_A=sA / 100, analytic_A=pue / 100, dPUE_per_pct_B=sB / 100,
                         analytic_B=(pue - 1) / 100, ratio_A_over_B=sA / sB))
    t = save_table(pd.DataFrame(rows), "T2_result1_topology", caption="Change in PUE per +1% IT-meter bias: empirical (facility records) and analytic.", float_fmt="%.4f")
    x = np.linspace(1.02, 2.0, 300)
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.6))
    ax[0].plot(x, x / 100, color=OKABE[1], label="A: incomer meter, |ΔPUE| = PUE·δ")
    ax[0].plot(x, (x - 1) / 100, color=OKABE[0], label="B: rebuilt total, |ΔPUE| = (PUE−1)·δ")
    ax[0].scatter(t["PUE"], -t["dPUE_per_pct_A"], color=OKABE[1], edgecolor="k", s=22, zorder=5)
    ax[0].scatter(t["PUE"], -t["dPUE_per_pct_B"], color=OKABE[0], edgecolor="k", s=22, zorder=5, label="facility records")
    for e in CFG["PUE_EDGES"]:
        ax[0].axvline(e, color="grey", lw=0.4, ls=":")
    ax[0].set_xlabel("True PUE"); ax[0].set_ylabel("|ΔPUE| per 1% IT-meter bias"); ax[0].legend(frameon=False, loc="upper left")
    ax[0].set_title("(a) Sensitivity to IT-meter bias")
    ax[1].plot(x, x / (x - 1), color="k"); ax[1].set_yscale("log")
    for e in CFG["PUE_EDGES"]:
        ax[1].axvline(e, color="grey", lw=0.4, ls=":")
    for pv in (1.1, 1.3, 1.5):
        ax[1].annotate(f"{pv / (pv - 1):.1f}×", (pv, pv / (pv - 1)), textcoords="offset points", xytext=(6, 4), fontsize=7)
    ax[1].set_xlabel("True PUE"); ax[1].set_ylabel("Damage ratio A / B = PUE/(PUE−1)"); ax[1].set_title("(b) Efficient sites are most exposed")
    fig.tight_layout(); savefig(fig, "F2_result1_topology")
    return {"max_rel_dev_A": float(np.max(np.abs(-t["dPUE_per_pct_A"] - t["analytic_A"]) / t["analytic_A"])),
            "max_rel_dev_B": float(np.max(np.abs(-t["dPUE_per_pct_B"] - t["analytic_B"]) / t["analytic_B"]))}

run_stage("result1", result1, outputs=["tables/T2_result1_topology.csv", "figures/F2_result1_topology.pdf"])

# %%
#@title 12. Result 2: the shared IT denominator correlates PUE, WUE and CUE errors (GPU Monte Carlo, 2 million draws)
def result2():
    v = FAC["SIM-EVAP-FRA"]; d = v["truth"]; dt = CFG["DT_H"]
    E_it = d["IT"].sum() * dt; E_tot = d["TOTAL"].sum() * dt; over = E_tot - E_it
    pue, wue, cue = v["truth_metrics"]["PUE"], v["truth_metrics"]["WUE"], v["truth_metrics"]["CUE"]
    u = {s: np.sqrt((CFG["METER_CLASS"][s] / 100 / np.sqrt(3)) ** 2 + (CFG["DRIFT_PCT_PER_YR"] / 100 * 2.5) ** 2) for s in ("INC", "IT", "MECH", "WATER")}
    u["EF"] = CFG["EF_REL_UNC_HOURLY"]; N = 2_000_000
    dev = DEVICE if torch is not None else None
    np_rng = np.random.default_rng(1)   # one stream for all error sources (CPU fallback without PyTorch)
    def draw(sd):
        if torch is not None:
            return (torch.randn(N, device=dev, dtype=torch.float64) * sd)
        return np_rng.normal(0, sd, N)
    e = {s: draw(u[s]) for s in u}
    out = {}
    for topo in ("A", "B"):
        tot = E_tot * (1 + e["INC"]) if topo == "A" else E_it * (1 + e["IT"]) + over * (1 + e["MECH"])
        it = E_it * (1 + e["IT"])
        rp = tot / it / pue - 1; rw = (wue * E_it * (1 + e["WATER"]) / it) / wue - 1; rc = (tot * (1 + e["EF"]) / it) / (pue) - 1
        M = torch.stack([rp, rw, rc]) if torch is not None else np.vstack([rp, rw, rc])
        C = (torch.cov(M).cpu().numpy() if torch is not None else np.cov(M))
        out[topo] = dict(cov=C, sample=(M[:, :20000].cpu().numpy() if torch is not None else M[:, :20000]))
    # analytic first-order GUM covariance of relative errors (rows: PUE, WUE, CUE; columns: INC, IT, MECH, WATER, EF)
    s_over = over / E_tot
    J = {"A": np.array([[1, -1, 0, 0, 0], [0, -1, 0, 1, 0], [1, -1, 0, 0, 1]], float),
         "B": np.array([[0, -(1 - E_it / E_tot), s_over, 0, 0], [0, -1, 0, 1, 0], [0, -(1 - E_it / E_tot), s_over, 0, 1]], float)}
    Ug = np.diag([u["INC"] ** 2, u["IT"] ** 2, u["MECH"] ** 2, u["WATER"] ** 2, u["EF"] ** 2])
    rows = []
    for topo in ("A", "B"):
        Ca = J[topo] @ Ug @ J[topo].T; Cm = out[topo]["cov"]
        def corr(C, i, j):
            return C[i, j] / np.sqrt(C[i, i] * C[j, j])
        for (i, j, lab) in [(0, 1, "PUE-WUE"), (0, 2, "PUE-CUE"), (1, 2, "WUE-CUE")]:
            rows.append(dict(Topology=topo, Pair=lab, corr_MC=corr(Cm, i, j), corr_GUM=corr(Ca, i, j)))
        for i, m in enumerate(["PUE", "WUE", "CUE"]):
            rows.append(dict(Topology=topo, Pair=f"u_rel({m}) %", corr_MC=100 * np.sqrt(Cm[i, i]), corr_GUM=100 * np.sqrt(Ca[i, i])))
    t = save_table(pd.DataFrame(rows), "T3_result2_correlation", caption="Correlation of relative errors in PUE, WUE and CUE, and relative standard uncertainties: Monte Carlo (2 million draws) vs first-order GUM.")
    fig, axes = plt.subplots(1, 3, figsize=(W2, 2.5))
    for ax, (i, j, lab) in zip(axes, [(0, 1, "PUE vs WUE"), (0, 2, "PUE vs CUE"), (1, 2, "WUE vs CUE")]):
        for topo, col in (("A", OKABE[1]), ("B", OKABE[0])):
            S = out[topo]["sample"]; ax.scatter(100 * S[i, :3000], 100 * S[j, :3000], s=1, alpha=0.25, color=col)
            C = out[topo]["cov"][[i, j]][:, [i, j]] * 1e4; ev, V = np.linalg.eigh(C); ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
            ax.add_patch(Ellipse((0, 0), 2 * np.sqrt(5.991 * ev[1]), 2 * np.sqrt(5.991 * ev[0]), angle=ang, fill=False, color=col, lw=1.3,
                                 label=f"{topo}: r = {out[topo]['cov'][i, j] / np.sqrt(out[topo]['cov'][i, i] * out[topo]['cov'][j, j]):.2f}"))
        ax.axhline(0, color="k", lw=0.4); ax.axvline(0, color="k", lw=0.4)
        a, b = lab.split(" vs "); ax.set_xlabel(f"Error in {a}, %"); ax.set_ylabel(f"Error in {b}, %"); ax.legend(frameon=False, fontsize=6.5, loc="upper left"); ax.set_title(lab)
    fig.suptitle("Joint errors from meter calibration (95% ellipses); A = incomer meter, B = rebuilt total", fontsize=8.5, y=1.02)
    fig.tight_layout(); savefig(fig, "F3_result2_joint_errors")
    return {r["Topology"] + ":" + r["Pair"]: round(float(r["corr_MC"]), 3) for r in rows}

run_stage("result2", result2, outputs=["tables/T3_result2_correlation.csv", "figures/F3_result2_joint_errors.pdf"])

# %%
#@title 13. Result 3: emission-factor resolution matters through a covariance, and grows with carbon-aware load shifting
def shift_load(d, frac):
    """Carbon-aware scheduling: move `frac` of each day's IT energy (with its overhead) into that day's lowest-EF hours."""
    if frac == 0:
        return d["TOTAL"].values.copy()
    tot = d["TOTAL"].values.copy(); ef = d["EF"].values; D = len(tot) // 96
    T = tot[: D * 96].reshape(D, 96); E = ef[: D * 96].reshape(D, 96)
    move = frac * T.sum(1, keepdims=True); low = E <= np.quantile(E, 0.25, axis=1, keepdims=True)
    T2 = T * (1 - frac) + move * low / low.sum(1, keepdims=True)
    tot[: D * 96] = T2.ravel(); return tot

def result3():
    rows = []
    zones = sorted({s["zone"] for s in SITES.values()} | {REAL_EF_ZONE})
    efs = {z: fetch_carbon_intensity(z) for z in zones}
    for k, v in FAC.items():
        d0 = v["truth"]
        for z in zones:
            d = d0.copy(); d["EF"] = ef_lookup(d.index, efs[z])
            for frac in (0.0, 0.1, 0.2, 0.3):
                tot = shift_load(d, frac); h = pd.Series(tot, index=d.index).resample("h").sum(); e = pd.Series(d["EF"].values, index=d.index).resample("h").mean()
                C_h = (e * h).sum(); C_a = e.mean() * h.sum()
                em = e.groupby(e.index.month).transform("mean"); C_m = (em * h).sum()
                pred = np.corrcoef(e, h)[0, 1] * (e.std(ddof=0) / e.mean()) * (h.std(ddof=0) / h.mean())
                rows.append(dict(Facility=k, Zone=z.upper(), shift=frac, bias_annual_pct=100 * (C_a / C_h - 1), bias_monthly_pct=100 * (C_m / C_h - 1),
                                 predicted_pct=-100 * pred / (1 + pred), CV_EF=e.std() / e.mean(), CV_load=h.std() / h.mean(), rho=np.corrcoef(e, h)[0, 1]))
    df = pd.DataFrame(rows)
    save_table(df, "T4_result3_ef_resolution", caption="CUE bias from annual and monthly average emission factors versus hourly, and the covariance prediction.")
    # clock misalignment effect on hourly CUE (offset in the total-energy stream)
    off_rows = []
    for z in zones:
        d = FAC["SIM-EVAP-FRA"]["truth"].copy(); d["EF"] = ef_lookup(d.index, efs[z]); base = (d["EF"] * d["TOTAL"]).sum()
        for k_ in (1, 2, 4, 8, 12):
            off_rows.append(dict(Zone=z.upper(), offset_h=k_, bias_pct=100 * ((d["EF"].values * np.roll(d["TOTAL"].values, 4 * k_)).sum() / base - 1)))
    off = pd.DataFrame(off_rows)
    fig, ax = plt.subplots(1, 3, figsize=(W2, 2.8))
    sc = ax[0].scatter(df["predicted_pct"], df["bias_annual_pct"], c=df["shift"], cmap="viridis", s=12, edgecolor="none")
    lim = np.nanmax(np.abs(df[["predicted_pct", "bias_annual_pct"]].values)) * 1.1; ax[0].plot([-lim, lim], [-lim, lim], "k--", lw=0.8)
    ax[0].set_xlabel("Predicted, % (−ρ·CV_EF·CV_E)"); ax[0].set_ylabel("Actual CUE bias, annual EF, %"); ax[0].set_title("(a) Covariance identity")
    cb = fig.colorbar(sc, ax=ax[0], fraction=0.05); cb.set_label("load shifted", fontsize=7)
    g = df.groupby(["Zone", "shift"])["bias_annual_pct"].mean().unstack(0)
    for i, z in enumerate(g.columns):
        ax[1].plot(100 * g.index, g[z], marker="o", ms=3, color=OKABE[i], label=z)
    ax[1].axhline(0, color="k", lw=0.5); ax[1].set_xlabel("Daily load shifted to\nlow-carbon hours, %"); ax[1].set_ylabel("CUE bias, annual EF, %")
    ax[1].legend(frameon=False, title="Grid", fontsize=7); ax[1].set_title("(b) Carbon-aware shifting")
    for i, z in enumerate(off["Zone"].unique()):
        o = off[off["Zone"] == z]; ax[2].plot(o["offset_h"], o["bias_pct"], marker="s", ms=3, color=OKABE[i], label=z)
    ax[2].axhline(0, color="k", lw=0.5); ax[2].set_xlabel("Clock offset of the\ntotal-energy stream, h"); ax[2].set_ylabel("Hourly CUE error, %"); ax[2].set_title("(c) Clock offset")
    fig.tight_layout(); savefig(fig, "F4_result3_ef_resolution")
    flat = df[df["shift"] == 0]
    return {"median_abs_bias_annual_noshift_pct": float(flat["bias_annual_pct"].abs().median()),
            "median_abs_bias_annual_30pct_shift": float(df[df["shift"] == 0.3]["bias_annual_pct"].abs().median()),
            "identity_max_abs_dev_pct": float((df["bias_annual_pct"] - df["predicted_pct"]).abs().max())}

run_stage("result3", result3, outputs=["tables/T4_result3_ef_resolution.csv", "figures/F4_result3_ef_resolution.pdf"])

# %%
#@title 14. Result 4: grade-misassignment probability
def result4():
    rng = np.random.default_rng(4); edges = np.array(CFG["PUE_EDGES"]); rows = []
    for u in (0.002, 0.005, 0.01, 0.02, 0.04):
        x = rng.uniform(1.05, 2.0, 200000); obs = x + rng.normal(0, u, x.size)
        d = np.min(np.abs(x[:, None] - edges[None, :]), axis=1); mis = grade_of(obs, edges) != grade_of(x, edges)
        bins = np.linspace(0, 4, 21); k = np.digitize(d / u, bins)
        for b in range(1, len(bins)):
            sel = k == b
            if sel.sum() > 200:
                rows.append(dict(u=u, d_over_u=(bins[b - 1] + bins[b]) / 2, p_mis_MC=mis[sel].mean()))
    df = pd.DataFrame(rows); z = np.linspace(0, 4, 200)
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    ax.plot(z, stats.norm.cdf(-z), "k-", label="Φ(−d/u)")
    for i, (u, g) in enumerate(df.groupby("u")):
        ax.scatter(g["d_over_u"], g["p_mis_MC"], s=10, color=OKABE[i % 8], label=f"MC, u = {u}")
    ax.set_yscale("log"); ax.set_ylim(1e-4, 0.7); ax.set_xlabel("Distance to nearest class limit / standard uncertainty")
    ax.set_ylabel("P(wrong PUE grade)"); ax.legend(frameon=False, fontsize=6.5); ax.set_title("Result 4: misgrade probability")
    fig.tight_layout(); savefig(fig, "F5_result4_misgrade")
    save_table(df, "T5_result4_misgrade", caption="Monte Carlo misgrade probability versus d/u.")
    return {}

run_stage("result4", result4, outputs=["tables/T5_result4_misgrade.csv", "figures/F5_result4_misgrade.pdf"])
