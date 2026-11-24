"""Fig. 14: W3C PROV-O evidence graph for one reported value (Frontier, topology A, PUE).

All values are read from results/prov/evidence_graph.ttl.
Usage: python paper_figures/evidence_graph.py [results_dir] [output_dir]
"""
import logging
import matplotlib
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, FancyArrowPatch, Circle, Rectangle
import sys
from pathlib import Path
from rdflib import Graph, URIRef

RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "results"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "output"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 6})
MONO = ["Liberation Mono", "Consolas", "DejaVu Sans Mono"]

# ---------------- values read from the graph ----------------
g = Graph(); g.parse(str(RESULTS / "prov" / "evidence_graph.ttl"))
BASE = [str(s) for s in g.subjects() if str(s).endswith("/estimate/Frontier/A/PUE")][0].split("estimate/")[0]
def val(node, pred_tail):
    for p, o in g.predicate_objects(URIRef(BASE + node)):
        if str(p).split("#")[-1].split("/")[-1] == pred_tail:
            return o.toPython() if hasattr(o, "toPython") else str(o)
est = {k: val("estimate/Frontier/A/PUE", k) for k in ("numericValue", "assignedGrade", "gradeProbability", "gradeDecidable95")}
unc = {k: val("uncertainty/Frontier/A/PUE", k) for k in ("standardUncertainty", "coverageLow95", "coverageHigh95")}
act = {k: val("estimation/Frontier/A", k) for k in ("nMonteCarlo", "flaggedMeters")}
nb = {k: val("agent/notebook", k) for k in ("estimatorCodeHash", "configHash", "pythonVersion", "version_numpy", "version_rdflib")}
ds = {k: val("dataset/frontier", k) for k in ("sha256", "license")}
cal = {m: {k: val(f"calibration/Frontier/A/{m}", k) for k in ("accuracyClassPct", "calibrationAgeYears", "priorStandardUncertainty")}
       for m in ("INC", "IT", "MECH", "HEAT")}
att = {val(f"attribution/Frontier/A/PUE/{p}", "player"): val(f"attribution/Frontier/A/PUE/{p}", "shareOfVariancePct")
       for p in ("Cooling_submeter", "IT_meter", "Incomer_meter", "Unmetered_losses")}
n_ds = len({s for s in g.subjects() if "/dataset/" in str(s)})
n_triples = len(g)

# ---------------- style ----------------
ENT_F, ENT_E = "#FFF6B0", "#B39700"     # W3C PROV: entities yellow
ACT_F, ACT_E = "#CBD5FC", "#3B55B8"     # activities blue
AGT_F, AGT_E = "#FFDCA0", "#C47A00"     # agents orange
SEN_F, SEN_E = "#DDEFE5", "#3F8A63"     # SOSA sensors
EDGE = "#3A3A3A"
CQ_C = "#0F6E6E"
TXT = "#000000"; SUB = "#000000"; LBL = "#000000"

fig = plt.figure(figsize=(7.48, 5.20))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(-0.5, 100.5); ax.set_ylim(-1.5, 68.6); ax.axis("off")


def text_block(x, y, title, cls=None, lines=(), ha="center", tsize=6.3, size=5.4, gap=1.42, mono_lines=()):
    yy = y
    ax.text(x, yy, title, ha=ha, va="top", fontsize=tsize, fontweight="bold", color=TXT); yy -= gap * 1.05
    if cls:
        ax.text(x, yy, cls, ha=ha, va="top", fontsize=size - 0.2, style="italic", color=SUB); yy -= gap
    for i, l in enumerate(lines):
        ax.text(x, yy, l, ha=ha, va="top", fontsize=size, color=TXT, family=MONO if i in mono_lines else None); yy -= gap
    return yy


def entity(x0, y0, w, h, lw=0.9, fc=ENT_F, ec=ENT_E, r=None):
    r = min(h / 2, 3.2) if r is None else r
    ax.add_patch(FancyBboxPatch((x0 + r * 0.0, y0), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw, zorder=3))


def activity(x0, y0, w, h):
    ax.add_patch(Rectangle((x0, y0), w, h, fc=ACT_F, ec=ACT_E, lw=0.9, zorder=3))


def agent(x0, y0, w, h):
    ax.add_patch(Polygon([(x0, y0), (x0 + w, y0), (x0 + w, y0 + h * 0.78), (x0 + w / 2, y0 + h), (x0, y0 + h * 0.78)],
                         closed=True, fc=AGT_F, ec=AGT_E, lw=0.9, zorder=3))


def sensor(x0, y0, w, h):
    ax.add_patch(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=SEN_F, ec=SEN_E, lw=0.8, zorder=3))


def arrow(p0, p1, label=None, lpos=None, ha="center", va="bottom", rot=0, ls="-", color=EDGE, lw=0.75, z=2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, linestyle=ls,
                                 shrinkA=0, shrinkB=0, zorder=z))
    if label:
        lx, ly = lpos if lpos else ((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2 + 0.35)
        ax.text(lx, ly, label, ha=ha, va=va, fontsize=5.2, style="italic", color=LBL, rotation=rot, zorder=6,
                bbox=dict(fc="white", ec="none", pad=0.25, alpha=0.9))


def poly_arrow(pts, label=None, lpos=None, ha="center", va="bottom", ls="-", color=EDGE, lw=0.75):
    xs, ys = zip(*pts[:-1])
    ax.plot(list(xs) + [pts[-2][0]], list(ys) + [pts[-2][1]], color=color, lw=lw, ls=ls, zorder=2, solid_capstyle="butt")
    arrow(pts[-2], pts[-1], ls=ls, color=color, lw=lw)
    if label:
        ax.text(*lpos, label, ha=ha, va=va, fontsize=5.2, style="italic", color=LBL, zorder=6,
                bbox=dict(fc="white", ec="none", pad=0.25, alpha=0.9))


def cq(x, y, n):
    ax.add_patch(Circle((x, y), 1.35, fc=CQ_C, ec="white", lw=0.6, zorder=8))
    ax.text(x, y - 0.05, f"CQ{n}", ha="center", va="center", fontsize=4.3, fontweight="bold", color="white", zorder=9)


# ---------------- column 1: source data and its owner ----------------
DX0, DW, DY0, DH = 0.3, 14.4, 26.5, 14.0
for k in (2, 1):  # ghost stack for the other datasets
    entity(DX0 + 0.7 * k, DY0 + 0.7 * k, DW, DH, lw=0.6, fc="#FFFBDD", ec="#D9C870")
entity(DX0, DY0, DW, DH)
text_block(DX0 + DW / 2, DY0 + DH - 1.3, "Frontier energy data", "prov:Entity",
           ["Sun et al. (2024), 2023 data", f"licence {ds['license']}", "SHA-256", f"{ds['sha256'][:8]}…{ds['sha256'][-6:]}",
            f"+{n_ds - 1} weather/grid datasets"], mono_lines=(3,))
cq(DX0 + DW - 0.3, DY0 + DH + 0.6, 1)

agent(0.9, 12.0, 13.2, 8.6)
ax.text(7.5, 17.9, "Oak Ridge National", ha="center", va="top", fontsize=6.0, fontweight="bold", color=TXT)
ax.text(7.5, 16.4, "Laboratory", ha="center", va="top", fontsize=6.0, fontweight="bold", color=TXT)
ax.text(7.5, 14.7, "prov:Organization", ha="center", va="top", fontsize=5.2, style="italic", color=SUB)
arrow((7.5, DY0), (7.5, 20.6), "wasAttributedTo", lpos=(8.3, 23.5), ha="left", va="center")

# ---------------- column 2: SOSA layer ----------------
PX0, PX1, PY0, PY1 = 24.2, 59.6, 12.6, 57.2
ax.add_patch(FancyBboxPatch((PX0, PY0), PX1 - PX0, PY1 - PY0, boxstyle="round,pad=0,rounding_size=1.6",
                            fc="#F3F6FA", ec="#9FB0C8", lw=0.8, ls=(0, (4, 2)), zorder=1))
ax.text((PX0 + PX1) / 2, PY1 - 1.0, "SOSA layer: meters, observations and calibration evidence", ha="center", va="top",
        fontsize=6.2, fontweight="bold", color="#2F4A6D")
OX, OW = 25.6, 10.4      # observation collections
SX, SW = 39.0, 6.6       # sensors
CX, CW = 48.6, 10.0      # calibration evidence
hdr_y = PY1 - 3.4
for x, w, t1, t2 in ((OX, OW, "Observations", "sosa:ObservationCollection"), (SX, SW, "Meter", "sosa:Sensor"),
                     (CX, CW, "Certificate", "dcf:CalibrationEvidence")):
    ax.text(x + w / 2, hdr_y, t1, ha="center", va="top", fontsize=5.6, fontweight="bold", color=TXT)
    ax.text(x + w / 2, hdr_y - 1.35, t2, ha="center", va="top", fontsize=4.5, style="italic", color=SUB)
cq(CX + CW - 0.2, hdr_y + 0.2, 5)
rows = [("INC", "incomer"), ("IT", "IT load"), ("MECH", "cooling"), ("HEAT", "heat recovery")]
RH, ys = 6.8, [42.2, 33.2, 24.2, 15.2]
for (m, desc), y in zip(rows, ys):
    entity(OX, y, OW, RH)
    ax.text(OX + OW / 2, y + RH - 1.25, f"obs: {m}", ha="center", va="top", fontsize=5.9, fontweight="bold", color=TXT)
    ax.text(OX + OW / 2, y + RH - 2.85, "15-min series", ha="center", va="top", fontsize=4.9, color=SUB)
    ax.text(OX + OW / 2, y + RH - 4.25, "2023 · Frontier", ha="center", va="top", fontsize=4.9, color=SUB)
    sensor(SX, y + 0.6, SW, RH - 1.2)
    ax.text(SX + SW / 2, y + RH / 2 + 0.75, m, ha="center", va="center", fontsize=6.0, fontweight="bold", color="#1F5A3E")
    ax.text(SX + SW / 2, y + RH / 2 - 0.95, desc, ha="center", va="center", fontsize=4.5, color="#1F5A3E")
    c = cal[m]
    entity(CX, y, CW, RH)
    ax.text(CX + CW / 2, y + RH - 1.2, f"class {c['accuracyClassPct']:.1f}%", ha="center", va="top", fontsize=5.4, fontweight="bold", color=TXT)
    ax.text(CX + CW / 2, y + RH - 2.75, f"age {c['calibrationAgeYears']:.0f} yr", ha="center", va="top", fontsize=5.0, color=TXT)
    ax.text(CX + CW / 2, y + RH - 4.25, f"u₀ = {100 * c['priorStandardUncertainty']:.2f}%", ha="center", va="top", fontsize=5.0, color=TXT)
    arrow((OX + OW, y + RH / 2), (SX, y + RH / 2))
    arrow((SX + SW, y + RH / 2), (CX, y + RH / 2))
ax.text((OX + OW + SX) / 2, ys[0] + RH + 0.25, "madeBySensor", ha="center", va="bottom", fontsize=4.6, style="italic", color=LBL)
ax.text((SX + SW + CX) / 2 + 0.3, ys[0] + RH + 0.25, "hasCalibration-\nEvidence", ha="center", va="bottom", fontsize=4.4,
        style="italic", color=LBL, linespacing=0.95)
arrow((PX0, 33.6), (DX0 + DW + 1.4, 33.6), "wasDerived-\nFrom ×4", lpos=((PX0 + DX0 + DW + 1.4) / 2, 34.0))

# ---------------- column 3: activities and the software agent ----------------
AX0, AW = 65.8, 12.4
activity(AX0, 30.4, AW, 9.6)
text_block(AX0 + AW / 2, 39.1, "Twin estimation", "dcf:EstimationActivity",
           ["Algorithm 1 (method P)", f"J = {act['nMonteCarlo']:,} draws", f"flagged meters: {act['flaggedMeters'] or 'none'}"], size=5.3)
activity(AX0, 59.4, AW, 5.8)
text_block(AX0 + AW / 2, 64.4, "Shapley game U", "prov:Activity", ["agent: DCFidelity notebook"], size=5.0)

agent(63.9, 10.4, 16.2, 12.2)
text_block(72.0, 19.2, "DCFidelity notebook", "prov:SoftwareAgent",
           [f"code {nb['estimatorCodeHash'][:12]}", f"config {nb['configHash']}",
            f"Python {'.'.join(str(nb['pythonVersion']).split('.')[:2])} · NumPy {'.'.join(str(nb['version_numpy']).split('.')[:2])}",
            f"rdflib {nb['version_rdflib']}"], mono_lines=(0, 1), size=5.1)
cq(79.4, 20.4, 2)

arrow((AX0, 33.2), (PX1, 33.2), "used ×8", lpos=((AX0 + PX1) / 2, 33.6))
arrow((AX0 + AW / 2, 30.4), (AX0 + AW / 2, 22.6), "wasAssociatedWith", lpos=(AX0 + AW / 2 + 0.8, 26.5), ha="left", va="center")
# game U: used all datasets (routed over the SOSA panel) and associated with the notebook
poly_arrow([(AX0, 61.4), (DX0 + DW / 2 + 0.7, 61.4), (DX0 + DW / 2 + 0.7, DY0 + DH + 1.45)],
           "used ×13 datasets", lpos=(42.0, 61.8))


# ---------------- column 4: outputs ----------------
EX0, EW = 86.0, 14.1
entity(EX0, 31.6, EW, 12.8, lw=1.4, ec="#8A7200")
text_block(EX0 + EW / 2, 43.2, f"PUE = {est['numericValue']:.4f}", "dcf:MetricEstimate",
           ["qudt:unit UNITLESS", f"grade {est['assignedGrade']} · P = {est['gradeProbability']:.2f}",
            f"decidable at 95%: {'yes' if est['gradeDecidable95'] else 'no'}", "Frontier · topology A"], tsize=7.0, size=5.2)
cq(EX0 + EW - 1.7, 44.4, 4)

entity(EX0, 13.4, EW, 10.4)
text_block(EX0 + EW / 2, 22.6, "Uncertainty", "dcf:UncertaintyStatement",
           [f"u = {unc['standardUncertainty']:.4f}", f"95%: [{unc['coverageLow95']:.4f}, {unc['coverageHigh95']:.4f}]",
            "JCGM 101 Monte Carlo"])

entity(EX0, 49.2, EW, 17.8, r=2.6)
text_block(EX0 + EW / 2, 65.8, "Variance shares", "dcf:Attribution ×4", [])
cq(EX0 + 0.3, 67.0, 3)
short = {"Cooling submeter": "Cooling", "IT meter": "IT meter", "Incomer meter": "Incomer", "Unmetered losses": "Unmetered"}
by = 60.6
for k, v in sorted(att.items(), key=lambda kv: -kv[1]):
    ax.text(EX0 + 0.9, by, short[k], ha="left", va="center", fontsize=4.9, color=TXT, zorder=5)
    ax.add_patch(Rectangle((EX0 + 6.4, by - 0.75), 4.4 * v / 45, 1.5, fc="#C9A400", ec="none", zorder=5))
    ax.text(EX0 + 6.4 + 4.4 * v / 45 + 0.35, by, f"{v:.1f}%", ha="left", va="center", fontsize=4.7, color=TXT, zorder=5)
    by -= 2.55

arrow((EX0, 36.0), (AX0 + AW, 36.0), "wasGeneratedBy", lpos=((EX0 + AX0 + AW) / 2, 36.35))
arrow((EX0 + 0.6, 43.0), (PX1, 43.0), "wasDerivedFrom ×4", lpos=((AX0 + PX1) / 2 + 3.0, 43.4))
arrow((EX0 + EW / 2, 31.6), (EX0 + EW / 2, 23.8), "hasUncertainty", lpos=(EX0 + EW / 2 - 0.6, 27.7), ha="right", va="center")
arrow((EX0 + EW / 2, 44.4), (EX0 + EW / 2, 49.2), "hasAttribution ×4", lpos=(EX0 + EW / 2 - 0.6, 46.8), ha="right", va="center")
arrow((EX0, 61.4), (AX0 + AW, 61.4), "wasGeneratedBy", lpos=((EX0 + AX0 + AW) / 2, 61.8))

# ---------------- legend and graph statistics ----------------
ax.plot([0.3, 100.1], [5.3, 5.3], color="#C8C8C8", lw=0.6)
lx, ly = 0.6, 2.6
entity(lx, ly - 1.0, 4.6, 2.0, r=1.0); ax.text(lx + 5.3, ly, "Entity", va="center", fontsize=5.4)
activity(lx + 10.6, ly - 1.0, 4.2, 2.0); ax.text(lx + 15.5, ly, "Activity", va="center", fontsize=5.4)
agent(lx + 22.0, ly - 1.1, 3.6, 2.4); ax.text(lx + 26.4, ly, "Agent", va="center", fontsize=5.4)
sensor(lx + 32.2, ly - 1.0, 3.6, 2.0); ax.text(lx + 36.5, ly, "Sensor (SOSA)", va="center", fontsize=5.4)
cq(lx + 47.6, ly, "")
ax.text(lx + 49.4, ly, "SPARQL competency question (CQ1–CQ5, Table 2)", va="center", fontsize=5.4)
ax.text(0.6, -0.4, "Arrows point from a record to the earlier record it depends on (W3C PROV convention). "
        "Prefixes: prov = W3C PROV-O, sosa = W3C/OGC SOSA, qudt = QUDT, dcf = this paper.",
        va="center", fontsize=5.0, color=SUB)


plt.rcParams["svg.fonttype"] = "path"     # text stored as outlines: identical look on every computer
fig.savefig(OUT / "Fig14_evidence_graph.png", dpi=600)
fig.savefig(OUT / "Fig14_evidence_graph.pdf")
fig.savefig(OUT / "Fig14_evidence_graph.svg")
print("Fig. 14 evidence graph:", n_triples, "triples")
