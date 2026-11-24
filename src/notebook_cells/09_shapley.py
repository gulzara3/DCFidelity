# %% [markdown]
# ## Stage 7: Shapley attribution
# * **Game U (uncertainty):** the players are groups of twin parameters (each meter's gain and drift, the UPS-loss model, the unmetered loss, the water model, and the grid emission factor). The value of a coalition S is Var(E[Y | X_S]), computed in closed form from the twin's posterior covariance (Owen 2014; Song, Nelson and Staum 2016). These Shapley effects remain valid with the correlated posterior that the balances create.
# * **Game M (metering value):** the players are seven improvement actions with assumed costs. The value is the reduction in posterior variance (and in wrong-grade probability) after the actions in S are applied, obtained by re-running the twin on fresh data for each of the 128 coalitions. Shapley ranks the actions; a budgeted exhaustive search gives the optimal portfolio for comparison.
# * **Game E (error, validation):** the players are meters, and the value is the reduction in reported-PUE error when the meters in S are replaced by their fault-free readings. Since the injected fault is known, this tests whether attribution points at the right meter. It is compared with one-at-a-time and leave-one-out attribution, and checked for stability under a block bootstrap of days.

# %%
#@title 23. Shapley helpers
def shapley_exact(players, value):
    """Exact Shapley values for a set function value(frozenset). Evaluates all 2^n coalitions once."""
    n = len(players); cache = {}
    def v(S):
        if S not in cache:
            cache[S] = value(S)
        return cache[S]
    phi = {p: 0.0 for p in players}; fact = math.factorial
    for p in players:
        others = [q for q in players if q != p]
        for k in range(len(others) + 1):
            w = fact(k) * fact(n - k - 1) / fact(n)
            for S in itertools.combinations(others, k):
                S = frozenset(S); phi[p] += w * (v(S | {p}) - v(S))
    return phi, cache

def gaussian_closed_value(grad, Sig, groups):
    """Var(E[Y|X_S]) for linearised Y = grad . X, X ~ N(mu, Sig)."""
    def value(S):
        idx = sorted(i for gname in S for i in groups[gname])
        if not idx:
            return 0.0
        Sss = Sig[np.ix_(idx, idx)]; c = Sig[:, idx].T @ grad
        return float(c @ np.linalg.solve(Sss + 1e-18 * np.eye(len(idx)), c))
    return value

def kendall(a, b):
    keys = sorted(set(a) & set(b)); return stats.kendalltau([a[k] for k in keys], [b[k] for k in keys]).statistic

# %%
#@title 24. Game U: what drives each facility's uncertainty?
def twin_internal(fac, topo, seed, fault="none", sev=0.0):
    fe = FAC[fac]; meta = fe["meta"]; truth = fe["truth"]; r = rng_for("task", fac, topo, fault, sev, seed)
    meters = make_meters(meta, topo, seed); Y0 = make_readings(truth, meters, r); Y, _ = apply_fault(Y0, truth, fault, sev, r)
    return est_twin(Y, meta, topo, truth["EF"].values, meters, return_internal=True, rng=rng_for("mc", fac, topo, seed), wx=(truth["T_db"].values, truth["RH"].values))

def game_U(est):
    I = est["internal"]; names, mu, Sig = I["names"], I["mu"], I["Sig"]
    groups = {}
    for i, nm in enumerate(names):
        if nm.startswith(("a_", "d_")):
            gname = {"INC": "Incomer meter", "UPS_IN": "UPS-input meter", "IT": "IT meter", "MECH": "Cooling submeter", "AUX": "Auxiliary meter",
                     "HEAT": "Heat meter + capture ratio", "WATER": "Water meter"}[nm.split("_", 1)[1]]
        else:
            gname = {"delta": "Unmetered losses", "k0": "UPS loss model", "k1": "UPS loss model", "k2": "UPS loss model", "lomega": "Water model"}[nm]
        groups.setdefault(gname, []).append(i)
    out = {}
    for metric in ("PUE", "WUE", "CUE"):
        f0 = I["totals"](mu[None, :])
        if metric not in f0:
            continue
        h = 1e-6; grad = np.zeros(len(mu))
        for i in range(len(mu)):   # finite-difference gradient of the metric w.r.t. the parameters
            b = mu.copy(); b[i] += h; grad[i] = (I["totals"](b[None, :])[metric][0] - f0[metric][0]) / h
        Sig_ = Sig; grp = dict(groups)
        if metric == "CUE":   # grid EF uncertainty enters as an independent player
            p = len(mu); Sig_ = np.zeros((p + 1, p + 1)); Sig_[:p, :p] = Sig; Sig_[p, p] = (I["ef_unc"] * f0["CUE"][0]) ** 2
            grad = np.r_[grad, 1.0]; grp["Grid emission factor"] = [p]
        players = [g_ for g_ in grp if any(abs(grad[i]) > 0 for i in grp[g_])]
        phi, _ = shapley_exact(players, gaussian_closed_value(grad, Sig_, grp))
        out[metric] = dict(phi=phi, total=float(grad @ Sig_ @ grad))
    return out

def stage_gameU():
    rows = []; ranks = {}
    for fac in FAC:
        for topo in ("A", "B"):
            for seed in range(3):
                res = game_U(twin_internal(fac, topo, seed))
                for metric, r in res.items():
                    tot = sum(r["phi"].values())
                    for k, v in r["phi"].items():
                        rows.append(dict(Facility=fac, Topology=topo, seed=seed, Metric=metric, Player=k, share_pct=100 * v / tot, phi=v, total_var=r["total"]))
                    ranks[(fac, topo, metric, seed)] = r["phi"]
    df = pd.DataFrame(rows)
    taus = [kendall(ranks[(f, t, m, 0)], ranks[(f, t, m, s)]) for (f, t, m, s) in ranks if s > 0 and (f, t, m, 0) in ranks and len(ranks[(f, t, m, 0)]) > 2]
    agg = df.groupby(["Facility", "Topology", "Metric", "Player"]).share_pct.mean().reset_index()
    save_table(agg, "T19_gameU_uncertainty_shares", caption="Game U: Shapley share (%) of each player in the variance of PUE, WUE and CUE (mean over 3 calibration draws).", float_fmt="%.1f")
    fig, axes = plt.subplots(1, 3, figsize=(W2, 3.4), sharey=True)
    players = sorted(agg.Player.unique()); cmap = {p: c for p, c in zip(players, OKABE + ["#999999", "#882255", "#44AA99"])}
    labels = [f"{f}-{t}" for f in FAC for t in ("A", "B")]
    for ax, metric in zip(axes, ("PUE", "WUE", "CUE")):
        d = agg[agg.Metric == metric]; left = np.zeros(len(labels))
        for pl in players:
            vals = np.array([d[(d.Facility + "-" + d.Topology == l) & (d.Player == pl)].share_pct.sum() for l in labels])
            ax.barh(range(len(labels)), vals, left=left, color=cmap[pl], label=pl if metric == "PUE" else None); left += vals
        ax.set_title(f"{metric}"); ax.set_xlabel("Share of variance, %"); ax.set_xlim(0, 100)
    axes[0].set_yticks(range(len(labels))); axes[0].set_yticklabels(labels, fontsize=6.5)
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap[p]) for p in players]
    fig.legend(handles, players, loc="lower center", ncol=5, frameon=False, fontsize=6.5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle(f"Game U: Shapley effects of the twin posterior (rank stability, Kendall τ = {np.nanmean(taus):.2f})", fontsize=8.5)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); savefig(fig, "F13_gameU_shares")
    return {"kendall_tau_mean": float(np.nanmean(taus))}

run_stage("gameU", stage_gameU, outputs=["tables/T19_gameU_uncertainty_shares.csv", "figures/F13_gameU_shares.pdf"])

# %%
#@title 25. Game M: which metering upgrades buy the most decision quality per euro?
ACTIONS = {   # costs are illustrative assumptions (EUR); edit them to your market
    "Recalibrate IT meter": 1500, "Recalibrate cooling meter": 1500, "Add incomer meter": 15000,
    "Add heat meter": 12000, "Upgrade water meter": 2500, "Hourly grid EF": 2000, "Fix logger clocks + buffering": 3000}
GAME_M_FAC = "SIM-EVAP-FRA"

def gameM_eval(S, seeds):
    fe = FAC[GAME_M_FAC]; meta = fe["meta"]; truth = fe["truth"]; tm = fe["truth_metrics"]
    topo = "A" if "Add incomer meter" in S else "B"
    ov = {"IT": dict(cls=0.5, age=0.0) if "Recalibrate IT meter" in S else dict(cls=2.0, age=4.0),
          "MECH": dict(cls=0.5, age=0.0) if "Recalibrate cooling meter" in S else dict(cls=2.0, age=4.0),
          "WATER": dict(cls=1.0, age=0.0) if "Upgrade water meter" in S else dict(cls=5.0, age=4.0),
          "INC": dict(cls=0.5, age=0.0)}
    if "Add heat meter" in S:
        ov["HEAT"] = dict(cls=2.0, age=0.0)
    else:
        ov["_remove"] = ["HEAT"]
    efu = CFG["EF_REL_UNC_HOURLY"] if "Hourly grid EF" in S else CFG["EF_REL_UNC_ANNUAL"]
    out = []
    for sd in seeds:
        meters = make_meters(meta, topo, 1000 + sd, overrides=ov); r = rng_for("gameM", sd)
        Y = make_readings(truth, meters, r)
        if "Fix logger clocks + buffering" not in S:
            Y, _ = apply_fault(Y, truth, "gap_MNAR_IT", 0.15, r); Y["IT"] = Y["IT"].shift(4)
        e = est_twin(Y, meta, topo, truth["EF"].values, meters, n_mc=2000, rng=rng_for("gameM-mc", sd, tuple(sorted(S))), ef_rel_unc=efu,
                     wx=(truth["T_db"].values, truth["RH"].values))
        rec = {m: np.std(e["samples"][m]) for m in ("PUE", "WUE", "CUE")}
        rec.update({f"pwrong_{m}": 1 - np.mean(grade_of(e["samples"][m], CFG[f"{m}_EDGES"]) == grade_of(tm[m], CFG[f"{m}_EDGES"])) for m in ("PUE", "WUE")})
        out.append(rec)
    return pd.DataFrame(out).mean().to_dict()

def stage_gameM():
    players = list(ACTIONS); seeds = range(2 if QUICK else 4); evals = {}
    for k in range(len(players) + 1):
        for S in itertools.combinations(players, k):
            evals[frozenset(S)] = gameM_eval(frozenset(S), seeds)
    base = evals[frozenset()]
    vvar = lambda S: float(np.mean([1 - (evals[S][m] / base[m]) ** 2 for m in ("PUE", "WUE", "CUE")]))
    vdec = lambda S: float(sum(base[f"pwrong_{m}"] - evals[S][f"pwrong_{m}"] for m in ("PUE", "WUE")))
    phi_var, _ = shapley_exact(players, vvar); phi_dec, _ = shapley_exact(players, vdec)
    single = {p: vvar(frozenset([p])) for p in players}; loo = {p: vvar(frozenset(players)) - vvar(frozenset(players) - {p}) for p in players}
    T = pd.DataFrame(dict(Action=players, Cost_EUR=[ACTIONS[p] for p in players], Shapley_variance=[phi_var[p] for p in players],
                          Shapley_decision=[phi_dec[p] for p in players], One_at_a_time=[single[p] for p in players], Leave_one_out=[loo[p] for p in players]))
    T["Shapley_var_per_kEUR"] = T.Shapley_variance / (T.Cost_EUR / 1000); T = T.sort_values("Shapley_var_per_kEUR", ascending=False)
    save_table(T, "T20_gameM_metering_value", caption=f"Game M ({GAME_M_FAC}, starting from topology B with class-2 meters aged 4 years): Shapley value of each upgrade for variance reduction and for wrong-grade probability reduction.", float_fmt="%.4f")
    budgets = sorted({sum(ACTIONS[p] for p in S) for S in evals}); curves = {k: [] for k in ("Optimal", "Shapley per euro", "Greedy marginal", "Expert order")}
    order_sh = list(T.Action); order_ex = ["Add incomer meter", "Recalibrate IT meter", "Add heat meter", "Upgrade water meter", "Recalibrate cooling meter", "Hourly grid EF", "Fix logger clocks + buffering"]
    def greedy_marginal(B):
        S = frozenset()
        while True:
            c = [(vvar(S | {p}) - vvar(S)) / ACTIONS[p] for p in players if p not in S and sum(ACTIONS[q] for q in S | {p}) <= B]
            cands = [p for p in players if p not in S and sum(ACTIONS[q] for q in S | {p}) <= B]
            if not cands:
                return S
            S = S | {cands[int(np.argmax(c))]}
    def by_order(order, B):
        S = frozenset()
        for p in order:
            if sum(ACTIONS[q] for q in S | {p}) <= B:
                S = S | {p}
        return S
    for B in budgets:
        feas = [S for S in evals if sum(ACTIONS[p] for p in S) <= B]
        curves["Optimal"].append(max(vvar(S) for S in feas)); curves["Shapley per euro"].append(vvar(by_order(order_sh, B)))
        curves["Greedy marginal"].append(vvar(greedy_marginal(B))); curves["Expert order"].append(vvar(by_order(order_ex, B)))
    cur = pd.DataFrame(dict(Budget_EUR=budgets, **curves)); save_table(cur, "T21_gameM_portfolios", caption="Variance reduction achieved by each portfolio rule versus budget.", float_fmt="%.4f")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.7), gridspec_kw=dict(width_ratios=[1, 1.2]))
    Ts = T.sort_values("Shapley_variance")
    ax[0].barh(Ts.Action, Ts.Shapley_variance, color=OKABE[0], label="variance reduction"); ax0b = ax[0].twiny()
    ax0b.plot(Ts.Shapley_decision, Ts.Action, "o", color=OKABE[1], label="wrong-grade reduction"); ax0b.grid(False)
    ax[0].set_xlabel("Shapley value (variance)"); ax0b.set_xlabel("Shapley value (P wrong grade)", color=OKABE[1]); ax[0].tick_params(axis="y", labelsize=6.5)
    ax[0].set_title("(a) Value of each upgrade", pad=22)
    for k, ls in zip(curves, ("-", "--", "-.", ":")):
        ax[1].step(np.array(budgets) / 1000, cur[k], where="post", ls=ls, label=k)
    ax[1].set_xlabel("Budget, kEUR"); ax[1].set_ylabel("Variance reduction\n(mean of PUE, WUE, CUE)"); ax[1].legend(frameon=False, fontsize=6.5); ax[1].set_title("(b) Portfolio rules vs optimum")
    fig.tight_layout(); savefig(fig, "F14_gameM_metering_value")
    gap = np.max(np.array(curves["Optimal"]) - np.array(curves["Shapley per euro"]))
    return {"max_gap_shapley_vs_optimal": float(gap), "top_action_per_euro": T.Action.iloc[0]}

run_stage("gameM", stage_gameM, outputs=["tables/T20_gameM_metering_value.csv", "figures/F14_gameM_metering_value.pdf"])
print(pd.read_csv(DIRS["tables"] / "T20_gameM_metering_value.csv").round(4).to_string(index=False))

# %%
#@title 26. Game E: does attribution point at the faulty meter? (validation with known faults)
def gameE_scenario(k):
    """Half the scenarios have one faulty meter, half have two (interacting) faults."""
    r = rng_for("gameE", k); fac = list(FAC)[k % len(FAC)]; topo = "AB"[r.integers(2)]; fe = FAC[fac]; meta = fe["meta"]; truth = fe["truth"]
    meters = make_meters(meta, topo, 500 + k); Y0 = make_readings(truth, meters, r)
    cands = [s for s in present_sensors(meta, topo) if s not in ("HEAT", "WATER", "AUX")]
    nf = 1 if (k % 2 == 0 or len(cands) < 2) else 2
    targets = list(r.choice(cands, size=nf, replace=False)); Y = Y0.copy(); kinds = []
    for t_ in targets:
        size = r.uniform(0.03, 0.08) * r.choice([-1, 1])
        if r.random() < 0.5:
            Y[t_] = Y[t_] * (1 + size); kinds.append("bias")
        else:
            Y[t_] = Y[t_] * (1 + size * np.arange(len(Y)) / len(Y)); kinds.append("drift")
    return dict(fac=fac, topo=topo, meta=meta, truth=truth, meters=meters, Y0=Y0, Y=Y, targets=targets, kind="+".join(kinds),
                metric="PUE", tm=fe["truth_metrics"])

def gameE_attrib(sc, days=None):
    Y, Y0 = sc["Y"], sc["Y0"]
    if days is not None:
        ix = np.concatenate([np.arange(d * 96, (d + 1) * 96) for d in days]); Y = Y.iloc[ix].reset_index(drop=True); Y0 = Y0.iloc[ix].reset_index(drop=True)
        Y.index = Y0.index = sc["truth"].index[: len(Y)]
    ef = sc["truth"]["EF"].values[: len(Y)]; tm = sc["tm"][sc["metric"]]
    if days is not None:
        tsub = sc["truth"].iloc[ix].copy(); tsub.index = Y.index; tm = truth_metrics(tsub)[sc["metric"]]; ef = tsub["EF"].values
    players = list(Y.columns)
    def err(S):
        Yc = Y.copy()
        for s in S:
            Yc[s] = Y0[s].values
        return est_naive(Yc, sc["meta"], sc["topo"], ef, sc["meters"])["point"][sc["metric"]]
    e0 = abs(err(frozenset()) - tm)
    phi, cache = shapley_exact(players, lambda S: e0 - abs(err(S) - tm))
    single = {p: cache[frozenset([p])] for p in players}; full = cache[frozenset(players)]
    loo = {p: full - cache[frozenset(players) - {p}] for p in players}
    return phi, single, loo

def stage_gameE():
    K = 16 if QUICK else 80; rows = []; taus = []
    for k in range(K):
        sc = gameE_scenario(k); phi, single, loo = gameE_attrib(sc); nf = len(sc["targets"]); tg = set(sc["targets"])
        topk = lambda d: set(sorted(d, key=lambda q: -abs(d[q]))[:nf])
        rows.append(dict(scenario=k, facility=sc["fac"], topology=sc["topo"], n_faults=nf, targets=",".join(sc["targets"]), kind=sc["kind"],
                         shapley_hit=topk(phi) == tg, single_hit=topk(single) == tg, loo_hit=topk(loo) == tg,
                         shapley_share=sum(abs(phi[t_]) for t_ in tg) / max(sum(abs(v) for v in phi.values()), 1e-12)))
        if k < (4 if QUICK else 12):
            r = rng_for("boot", k); D = len(sc["Y"]) // 96
            for b in range(5 if QUICK else 20):
                blocks = r.integers(0, D - 7, D // 7); days = np.concatenate([np.arange(s, s + 7) for s in blocks])[:D]
                pb, _, _ = gameE_attrib(sc, days); taus.append(kendall(phi, pb))
    df = pd.DataFrame(rows); out = []
    for m, c in (("Shapley", "shapley"), ("One-at-a-time", "single"), ("Leave-one-out", "loo")):
        out.append(dict(Method=m, Recall_single_fault=100 * df[df.n_faults == 1][f"{c}_hit"].mean(), Recall_two_faults=100 * df[df.n_faults == 2][f"{c}_hit"].mean()))
    summ = pd.DataFrame(out); summ["Bootstrap_Kendall_tau"] = [np.nanmean(taus), np.nan, np.nan]
    save_table(df, "T22_gameE_scenarios", caption="Game E scenarios with known faulty meters.", float_fmt="%.3f")
    save_table(summ, "T23_gameE_summary", caption="Game E: share of scenarios (%) where the top-k ranked meters are exactly the k faulty ones, and bootstrap rank stability.", float_fmt="%.2f")
    fig, ax = plt.subplots(1, 2, figsize=(W2, 2.4))
    xx = np.arange(len(summ)); w = 0.38
    ax[0].bar(xx - w / 2, summ.Recall_single_fault, w, color=OKABE[0], label="one faulty meter")
    ax[0].bar(xx + w / 2, summ.Recall_two_faults, w, color=OKABE[1], label="two faulty meters")
    ax[0].set_xticks(xx); ax[0].set_xticklabels(summ.Method); ax[0].set_ylim(0, 105); ax[0].set_ylabel("Faulty meters ranked top-k, %")
    ax[0].legend(frameon=False, fontsize=6.5); ax[0].set_title("(a) Attribution finds the faulty meters")
    ax[1].hist(df.shapley_share, bins=15, range=(0, 1), color=OKABE[0]); ax[1].set_xlabel("Shapley share held by the faulty meters"); ax[1].set_ylabel("Scenarios")
    ax[1].set_title(f"(b) Bootstrap rank stability: τ = {np.nanmean(taus):.2f}")
    fig.tight_layout(); savefig(fig, "F15_gameE_validation")
    return {"recall_single": float(df[df.n_faults == 1].shapley_hit.mean()), "recall_two": float(df[df.n_faults == 2].shapley_hit.mean()), "tau": float(np.nanmean(taus))}

run_stage("gameE", stage_gameE, outputs=["tables/T23_gameE_summary.csv", "figures/F15_gameE_validation.pdf"])
print(pd.read_csv(DIRS["tables"] / "T23_gameE_summary.csv").round(3).to_string(index=False))
