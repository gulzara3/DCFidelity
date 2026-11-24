"""Check that the published result tables reproduce every headline number reported in the paper.

    python scripts/verify_results.py                       # checks results/ (the published run)
    python scripts/verify_results.py --results runs/full   # checks your own full run

Each check names the paper item it supports. For your own run, small differences in the last
digit can appear across platforms; the tolerance is set per check.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def checks(R):
    T = lambda name: pd.read_csv(R / "tables" / name)
    t6, t7, t8, t14 = T("T6_main_results.csv"), T("T7_paired_tests.csv"), T("T8_calibration.csv"), T("T14_grade_risks.csv")
    t16, t18, t20, t23 = (T("T16_population_headline.csv"), T("T18_decision_sufficient_metering.csv"),
                          T("T20_gameM_metering_value.csv"), T("T23_gameE_summary.csv"))
    t25, t26, t24 = T("T25_realistic_prevalence.csv"), T("T26_prevalence_ratio_tests.csv"), T("T24_provenance_audit.csv")
    pue6 = t6[t6.Metric == "PUE"].set_index("Method")
    pue7 = t7[t7.Metric == "PUE"].set_index("Comparison")
    pue14 = t14[t14.Metric == "PUE"].set_index("Method")
    cal = t8[t8.metric == "PUE"].set_index("method")
    p30 = t26[t26.Fault_prevalence == "30%"].set_index("Comparison")
    r30 = t25[(t25.Metric == "PUE") & (t25.Fault_prevalence == "30%")].set_index("Method")
    s0 = t16[(t16.Scenario == "S0 current practice") & (t16.Metric == "PUE")].iloc[0]
    msa = t18[t18.Topology == "A"].set_index("IT_meter_class_pct")
    summary = json.loads((R / "summary.json").read_text())
    yield "Abstract, Table 6", "PUE MAE, naive reporting B0 (milli-PUE)", pue6.loc["B0 naive", "MAE"], 24.81, 0.01
    yield "Abstract, Table 6", "PUE MAE, proposed twin P (milli-PUE)", pue6.loc["Proposed twin", "MAE"], 10.71, 0.01
    yield "Abstract, Table 7", "MAE ratio P/B0", pue7.loc["P vs B0", "MAE_ratio"], 0.432, 0.001
    yield "Abstract", "MAE ratio P/B0, 95% CI low", pue7.loc["P vs B0", "CI_low"], 0.418, 0.001
    yield "Abstract", "MAE ratio P/B0, 95% CI high", pue7.loc["P vs B0", "CI_high"], 0.445, 0.001
    yield "Abstract, Fig. 7", "MAE ratio P/B0 at 30% fault prevalence", p30.loc["P vs B0", "MAE_ratio"], 0.327, 0.001
    yield "Abstract, Fig. 7", "95% interval coverage of P at 30% prevalence (%)", r30.loc["Proposed twin", "Cov95"], 96.7, 0.05
    yield "Abstract, Table 7", "MAE ratio P/P-cert (certificates trusted: +33% error)", pue7.loc["P vs P-cert", "MAE_ratio"], 0.752, 0.001
    yield "Section 5.2", "95% coverage of P over all faults", cal.loc["P", "cover95"], 0.895, 0.001
    yield "Abstract, Table 8", "Consumer risk, naive B0 (%)", pue14.loc["B0 naive", "Consumer_simple"], 15.2, 0.05
    yield "Abstract, Table 8", "Consumer risk, proposed twin (%)", pue14.loc["Proposed twin", "Consumer_simple"], 4.8, 0.05
    yield "Abstract, Table 8", "Consumer risk, guarded acceptance (%)", pue14.loc["Proposed twin", "Consumer_guarded"], 2.1, 0.05
    yield "Fig. 9", "Undecidable at 95%, proposed twin (%)", pue14.loc["Proposed twin", "Undecidable95"], 62.2, 0.05
    yield "Abstract, Fig. 11", "Wrong PUE grades today, population study (%)", s0["wrong"], 15.1, 0.05
    yield "Fig. 12", "Decidable share, topology A, class 1 IT meter (%)", msa.loc[1.0, "share_decidable_95"], 76.7, 0.05
    yield "Fig. 12", "Decidable share, topology A, class 2 IT meter (%)", msa.loc[2.0, "share_decidable_95"], 56.8, 0.05
    yield "Table S18", "Game E recall, single fault (%)", t23.set_index("Method").loc["Shapley", "Recall_single_fault"], 87.5, 0.01
    yield "Table S18", "Game E recall, two faults (%)", t23.set_index("Method").loc["Shapley", "Recall_two_faults"], 75.0, 0.01
    yield "Section 5.9", "Evidence graph size (triples)", float(t24.set_index("Question").loc["Graph size (triples)", "Answers"]), 3426, 0
    reexec = t24.set_index("Question").loc["Re-execution: grid tasks reproduced exactly", "Answers"]
    yield "Section 5.9", "Re-executed tasks reproduced (of 25)", float(str(reexec).split("/")[0]), 25, 0
    yield "Data statement", "Surrogate data used (must be 0)", float(bool(summary.get("SURROGATE_DATA_USED"))), 0, 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "results"))
    a = ap.parse_args()
    R = Path(a.results)
    n_ok = n = 0
    print(f"Verifying {R}\n")
    print(f"{'Paper item':<20} {'Quantity':<56} {'Value':>9} {'Paper':>8}  OK")
    for item, what, val, paper, tol in checks(R):
        ok = abs(float(val) - paper) <= tol + 1e-12
        n += 1; n_ok += ok
        print(f"{item:<20} {what:<56} {float(val):>9.3f} {paper:>8}  {'yes' if ok else 'NO'}")
    print(f"\n{n_ok}/{n} checks passed.")
    return 0 if n_ok == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
