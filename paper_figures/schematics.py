"""Schematic figures of the paper: Fig. 1 (framework architecture) and Fig. 2 (metering topologies A and B).

Usage: python paper_figures/schematics.py [output_dir]
"""
import logging
import matplotlib
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 8})
OK = dict(blue="#0072B2", orange="#E69F00", green="#009E73", red="#D55E00", purple="#CC79A7", sky="#56B4E9", grey="#555555")
LIGHT = dict(blue="#E3EEF7", orange="#FDF1DC", green="#DFF2EC", red="#F9E4DA", purple="#F6E8F0", sky="#E6F3FB", grey="#F0F0F0")


def box(ax, x, y, w, h, title, lines, c, title_size=8.2, body_size=6.9, lw=1.1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.006,rounding_size=0.012", fc=LIGHT[c], ec=OK[c], lw=lw))
    ax.text(x + w / 2, y + h - 0.022, title, ha="center", va="top", fontsize=title_size, fontweight="bold", color=OK[c])
    for i, t in enumerate(lines):
        ax.text(x + 0.012, y + h - 0.062 - i * 0.034, t, ha="left", va="top", fontsize=body_size, color="#222222")


def arrow(ax, x0, y0, x1, y1, c="#444444", lw=1.2, style="-|>", ls="-", rad=0.0):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle=style, mutation_scale=9, color=c, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}"))


def architecture(path):
    fig = plt.figure(figsize=(7.48, 4.6), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    stages = [("1  Evidence", 0.015), ("2  Fidelity", 0.215), ("3  Reconciliation twin", 0.415), ("4  Uncertainty", 0.625), ("5  Decisions", 0.815)]
    for s_, x in stages:
        ax.text(x + 0.09, 0.97, s_, ha="center", va="center", fontsize=8.6, fontweight="bold", color="#222222")
    H = 0.27; yt, yb = 0.665, 0.355
    cols = [(0.015, 0.17, ("Metered streams", ["Incomer or rebuilt total", "UPS input, IT load", "Cooling, auxiliary", "Heat, water meters", "15-min resolution"], "blue"),
                          ("Context data", ["ORNL Frontier (real)", "5 EU reference sites", "ERA5 weather", "Hourly grid mix", "Life-cycle factors"], "sky")),
            (0.215, 0.17, ("Fidelity profile", ["Accuracy class (IEC)", "Calibration age, drift", "Completeness, gaps", "Clock offset", "Temporal resolution"], "orange"),
                          ("Fidelity-informed priors", ["Gain prior from class", "Drift prior from age", "Fault odds from age", "Capture-ratio prior", "UPS-loss prior"], "orange")),
            (0.415, 0.18, ("Balance network", ["Electrical: INC = sum of parts", "UPS: input = IT + loss(IT)", "Thermal: heat = eta x IT", "Daily log-gain rows", "Clock alignment"], "green"),
                          ("Fault-aware inference", ["Anchor + in-situ calibration", "Redundancy-gated thermal", "Fault hypotheses (BMA)", "Huber + Birge weighting", "Certificate-violation flags"], "green")),
            (0.625, 0.17, ("Posterior mixture", ["Gains, drifts, losses", "Model weights", "Monte Carlo draws", "Hourly EF + its error", "Joint PUE, WUE, CUE"], "purple"),
                          ("Calibrated outputs", ["Point estimates", "95% intervals", "Grade probabilities", "Hourly, monthly PUE", "Error correlations"], "purple")),
            (0.815, 0.17, ("Conformity assessment", ["EU A to G classes", "Simple acceptance", "Guarded acceptance", "Consumer, producer risk", "Decidability at 95%"], "red"),
                          ("Shapley attribution", ["U: uncertainty shares", "M: metering value per EUR", "E: error attribution", "Minimum metering", "Upgrade portfolios"], "red"))]
    for x, w, top, bot in cols:
        box(ax, x, yt, w, H, top[0], top[1], top[2]); box(ax, x, yb, w, H, bot[0], bot[1], bot[2])
        arrow(ax, x + w / 2, yt, x + w / 2, yb + H, lw=1.0)
    for x0, x1 in ((0.185, 0.215), (0.385, 0.415), (0.595, 0.625), (0.795, 0.815)):
        arrow(ax, x0, yt + H / 2, x1, yt + H / 2); arrow(ax, x0, yb + H / 2, x1, yb + H / 2)
    ax.add_patch(FancyBboxPatch((0.015, 0.205), 0.97, 0.105, boxstyle="round,pad=0.006,rounding_size=0.012", fc=LIGHT["grey"], ec=OK["grey"], lw=1.1))
    ax.text(0.5, 0.282, "Provenance layer (W3C PROV-O + SOSA + QUDT): every reading, prior, fit, draw and grade is an entity or activity",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#333333")
    ax.text(0.5, 0.236, "SPARQL competency questions  |  hashed code and configuration  |  exact re-execution of sampled results",
            ha="center", va="center", fontsize=7.0, color="#333333")
    for x, w, *_ in cols:
        ax.plot([x + w / 2, x + w / 2], [0.31, yb], color=OK["grey"], lw=0.9, ls=":")
    ax.add_patch(FancyBboxPatch((0.215, 0.04), 0.57, 0.075, boxstyle="round,pad=0.006,rounding_size=0.012", fc="white", ec=OK["red"], lw=1.0, ls="--"))
    ax.text(0.5, 0.0775, "Validation: 33 controlled fault cells x 2 topologies x 30 seeds; truth retained for every facility-year",
            ha="center", va="center", fontsize=7.2, color=OK["red"])
    arrow(ax, 0.215, 0.0775, 0.10, 0.20, c=OK["red"], lw=1.0, ls="--", rad=-0.3)
    arrow(ax, 0.785, 0.0775, 0.90, 0.20, c=OK["red"], lw=1.0, ls="--", rad=0.3)
    ax.text(0.085, 0.10, "inject faults", fontsize=6.6, color=OK["red"], ha="center")
    ax.text(0.915, 0.10, "score against truth", fontsize=6.6, color=OK["red"], ha="center")
    fig.savefig(path, dpi=600); fig.savefig(path.replace(".png", ".pdf")); plt.close(fig)


def meter(ax, x, y, label, c):
    w = 0.03 + 0.016 * len(label)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - 0.035), w, 0.07, boxstyle="round,pad=0.002,rounding_size=0.03", fc="white", ec=OK[c], lw=1.3, zorder=5))
    ax.text(x, y, label, ha="center", va="center", fontsize=5.8, fontweight="bold", color=OK[c], zorder=6)


def node(ax, x, y, w, h, t, c="grey"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.004,rounding_size=0.01", fc=LIGHT[c], ec=OK[c], lw=1.0, zorder=3))
    ax.text(x, y, t, ha="center", va="center", fontsize=7.0, zorder=4)


def topologies(path):
    fig, axes = plt.subplots(1, 2, figsize=(7.48, 3.0), dpi=300)
    for ax, topo in zip(axes, "AB"):
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.set_title("(a) Topology A: incomer meter" if topo == "A" else "(b) Topology B: total rebuilt from submeters", fontsize=8.5, fontweight="bold")
        node(ax, 0.08, 0.55, 0.12, 0.14, "Grid")
        node(ax, 0.29, 0.55, 0.13, 0.16, "Main\nboard")
        node(ax, 0.55, 0.82, 0.13, 0.12, "UPS", "blue"); node(ax, 0.82, 0.82, 0.15, 0.12, "IT load", "blue")
        node(ax, 0.55, 0.52, 0.13, 0.12, "Cooling", "green"); node(ax, 0.55, 0.24, 0.13, 0.12, "Auxiliary", "orange")
        node(ax, 0.82, 0.48, 0.15, 0.12, "Coolant\nloop", "sky"); node(ax, 0.82, 0.18, 0.15, 0.12, "Cooling\ntower", "sky")
        for (x0, y0, x1, y1) in ((0.14, 0.55, 0.24, 0.55), (0.36, 0.58, 0.485, 0.82), (0.36, 0.55, 0.485, 0.52), (0.36, 0.52, 0.485, 0.24), (0.615, 0.82, 0.745, 0.82)):
            ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color="#444444", lw=1.0))
        ax.annotate("", (0.82, 0.545), (0.82, 0.76), arrowprops=dict(arrowstyle="-|>", color=OK["red"], lw=1.0, ls="--"))
        ax.text(0.835, 0.66, "heat", fontsize=6.3, color=OK["red"])
        ax.annotate("", (0.82, 0.245), (0.82, 0.42), arrowprops=dict(arrowstyle="-|>", color=OK["sky"], lw=1.0))
        if topo == "A":
            meter(ax, 0.19, 0.55, "INC", "red")
        ax.annotate("", (0.745, 0.18), (0.62, 0.18), arrowprops=dict(arrowstyle="-", color=OK["sky"], lw=0.8, ls=":"))
        meter(ax, 0.43, 0.72, "UPS", "blue"); meter(ax, 0.68, 0.82, "IT", "blue"); meter(ax, 0.43, 0.535, "MECH", "green")
        meter(ax, 0.43, 0.36, "AUX", "orange"); meter(ax, 0.68, 0.48, "HEAT", "sky"); meter(ax, 0.68, 0.18, "WATER", "sky")
        if topo == "A":
            ax.text(0.02, 0.03, "PUE = INC / IT;  error from IT bias = PUE x delta", fontsize=6.8, color="#222222")
        else:
            ax.text(0.02, 0.03, "PUE = (sum of submeters) / IT;  if IT is a summand: error = (PUE - 1) x delta", fontsize=6.8, color="#222222")
    fig.tight_layout(); fig.savefig(path, dpi=600); fig.savefig(path.replace(".png", ".pdf")); plt.close(fig)


if __name__ == "__main__":
    import sys
    from pathlib import Path
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "output"
    out.mkdir(parents=True, exist_ok=True)
    architecture(str(out / "Fig01_architecture.png"))
    topologies(str(out / "Fig02_topologies.png"))
    print("Fig. 1 and Fig. 2 written")
