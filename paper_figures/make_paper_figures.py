"""Build every figure of the paper (Figs. 1-14) and the supplement (Figs. S1-S7) from the result files.

    python paper_figures/make_paper_figures.py                       # from results/ (published run)
    python paper_figures/make_paper_figures.py --results runs/full   # from your own run

Figures are written to paper_figures/output/ with their paper numbers. Figs. 1 and 2 are schematics,
Figs. 8 and 9 are re-drawn from the result tables for journal layout, Fig. 14 is drawn from the
evidence graph, and the others are the notebook's own figures renamed to their paper numbers.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import logging
import matplotlib
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent

# notebook figure name -> paper figure name
COPIES = {
    "F1_facilities": "Fig03_facilities",
    "F2_result1_topology": "Fig04_topology_sensitivity",
    "F3_result2_joint_errors": "Fig05_joint_errors",
    "F6_accuracy_heatmap": "Fig06_accuracy",
    "F16_prevalence": "Fig07_prevalence",
    "F10b_wue_boundary": "Fig10_wue_boundary",
    "F11_population_headline": "Fig11_population",
    "F12_decision_sufficient_metering": "Fig12_min_metering",
    "F14_gameM_metering_value": "Fig13_metering_value",
    "F1b_frontier_thermal_balance": "FigS1_frontier_thermal",
    "F4_result3_ef_resolution": "FigS2_ef_resolution",
    "F5_result4_misgrade": "FigS3_misgrade",
    "F7_calibration": "FigS4_calibration",
    "F8_response_curves": "FigS5_response",
    "F13_gameU_shares": "FigS6_gameU",
    "F15_gameE_validation": "FigS7_gameE",
}
C = dict(B0="#7F7F7F", B1="#E69F00", B2="#56B4E9", P="#0072B2", Pc="#882255", Pn="#009E73", red="#D55E00")


def style():
    plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.5})


def fig08_detection_alignment(T, out):
    t11 = pd.read_csv(T / "T11_gross_error_localisation.csv")
    t12 = pd.read_csv(T / "T12_clock_alignment.csv")
    iv = pd.read_csv(T / "T12b_interval_accuracy.csv")
    fig, ax = plt.subplots(1, 3, figsize=(7.48, 2.5))
    for fault, mk, lab in (("bias_MECH", "o", "cooling-meter bias"), ("bias_IT", "s", "IT-meter bias")):
        for topo, ls, col in (("A", "-", C["red"]), ("B", "--", C["P"])):
            x = t11[(t11.fault == fault) & (t11.topology == topo)]
            ax[0].plot(100 * x.severity, x.correct_rate, ls=ls, marker=mk, ms=4, color=col, label=f"{lab}, {topo}")
    ax[0].set_xlabel("Fault size, %"); ax[0].set_ylabel("Correct localisation rate")
    ax[0].set_title("(a) Fault localisation", fontsize=8.5); ax[0].legend(frameon=False, fontsize=6.2, loc="center right")
    ax[1].bar(t12.severity.astype(int).astype(str), t12.alignment_recovered, color=C["Pn"], width=0.6)
    ax[1].set_ylim(0, 1.05); ax[1].set_xlabel("IT clock offset, 15-min intervals"); ax[1].set_ylabel("Exact lag recovered")
    ax[1].set_title("(b) Clock-offset recovery", fontsize=8.5)
    for m, col, lab in (("B0", C["B0"], "B0 naive"), ("P-noalign", C["Pn"], "Proposed, no alignment"), ("P", C["P"], "Proposed twin")):
        xs, ys = [0], [iv[(iv.case == "no fault") & (iv.method == m)].Hourly_PUE_MAE.values[0]]
        for k in (1, 2, 4, 8):
            ys.append(iv[(iv.case == f"clock offset {k} x 15 min") & (iv.method == m)].Hourly_PUE_MAE.values[0]); xs.append(15 * k)
        ax[2].plot(xs, ys, marker="o", ms=3.5, color=col, label=lab)
    ax[2].set_yscale("log"); ax[2].set_xlabel("IT clock offset, minutes"); ax[2].set_ylabel("Hourly PUE MAE, milli-PUE")
    ax[2].set_title("(c) Hourly PUE accuracy", fontsize=8.5); ax[2].legend(frameon=False, fontsize=6.2, loc="center right")
    fig.tight_layout(); save(fig, out / "Fig08_detection_alignment")


def fig09_grade_risks(T, out):
    t14 = pd.read_csv(T / "T14_grade_risks.csv"); t14 = t14[t14.Metric == "PUE"]
    order = [("B0 naive", "B0"), ("B1 GUM nameplate", "B1"), ("Proposed, certificates trusted", "P-cert"),
             ("B2 twin, electrical only", "B2"), ("Proposed twin", "P")]
    fig, ax = plt.subplots(1, 2, figsize=(7.48, 2.6))
    x = np.arange(len(order)); w = 0.38
    r = [t14[t14.Method == o].iloc[0] for o, _ in order]
    ax[0].bar(x - w / 2, [q.Consumer_simple for q in r], w, color=C["red"], label="Consumer risk (graded too well)")
    ax[0].bar(x + w / 2, [q.Producer_simple for q in r], w, color=C["P"], label="Producer risk (graded too poorly)")
    ax[0].set_xticks(x); ax[0].set_xticklabels([s for _, s in order]); ax[0].set_ylabel("% of facility-years")
    ax[0].set_title("(a) Simple acceptance", fontsize=8.5); ax[0].legend(frameon=False, fontsize=6.5)
    rg = r[1:]; xg = np.arange(len(rg))
    ax[1].bar(xg - w / 2, [q.Consumer_guarded for q in rg], w, color=C["red"], label="Consumer risk")
    ax[1].bar(xg + w / 2, [q.Producer_guarded for q in rg], w, color=C["P"], label="Producer risk")
    ax[1].plot(xg, [q.Undecidable95 for q in rg], "k^-", ms=4, lw=0.8, label="Undecidable at 95%")
    ax[1].set_xticks(xg); ax[1].set_xticklabels([s for _, s in order[1:]]); ax[1].set_ylabel("% of facility-years")
    ax[1].set_title("(b) Guarded acceptance (95% bound)", fontsize=8.5); ax[1].legend(frameon=False, fontsize=6.5, loc="upper left")
    fig.tight_layout(); save(fig, out / "Fig09_grade_risks")


def save(fig, stem):
    fig.savefig(f"{stem}.png", dpi=600); fig.savefig(f"{stem}.pdf"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--out", default=str(HERE / "output"))
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    subprocess.run([sys.executable, str(HERE / "schematics.py"), str(out)], check=True)
    style()
    fig08_detection_alignment(R / "tables", out)
    fig09_grade_risks(R / "tables", out)
    for src, dst in COPIES.items():
        for ext in (".png", ".pdf"):
            f = R / "figures" / (src + ext)
            if f.exists():
                shutil.copy(f, out / (dst + ext))
    subprocess.run([sys.executable, str(HERE / "evidence_graph.py"), str(R), str(out)], check=True)
    n = len(list(out.glob("Fig*.png")))
    print(f"{n} figures written to {out}")


if __name__ == "__main__":
    main()
