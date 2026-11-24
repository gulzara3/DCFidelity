# Published results

This folder holds the complete output of the run reported in the paper (Google Colab, L4 GPU,
23 November 2026, `CODE_VERSION = "2026-11-24-final"`, configuration hash `e89f6761511f`).
All data were downloaded from the original providers; no surrogate data were used.

| Path | Content |
|---|---|
| `summary.json` | Configuration, data sources, facility list and headline results |
| `manifest.json` | Stages, timings and checkpoint hashes of the run |
| `tables/` | 30 result tables (CSV, with LaTeX copies) |
| `figures/` | Figures written by the notebook (PNG and PDF) |
| `prov/evidence_graph.ttl` | W3C PROV-O evidence graph (Turtle); `.jsonld` is the same graph in JSON-LD |
| `prov/events.jsonl` | Event log of the run (one JSON record per stage event) |

Units: PUE errors are in milli-PUE (0.001 PUE), WUE in mL/kWh and CUE in g CO2-eq/kWh unless a column
name says otherwise. Shares and rates are in percent unless the column holds a fraction (0 to 1).

## Tables

| File | Content | Paper |
|---|---|---|
| `T0_data_mapping.csv` | Frontier column mapping and heat-channel selection | Table S3 |
| `T1_facilities.csv` | The six reference facilities and their true annual metrics | Table 3 |
| `T2_result1_topology.csv` | Result 1: PUE change per 1% IT-meter bias, simulated and analytical | Fig. 4 |
| `T3_result2_correlation.csv` | Result 2: correlations of PUE, WUE and CUE errors, Monte Carlo and GUM | Fig. 5 |
| `T4_result3_ef_resolution.csv` | Result 3: CUE bias from annual and monthly emission factors | Fig. S2 |
| `T5_result4_misgrade.csv` | Result 4: misgrade probability against distance to the class limit | Fig. S3 |
| `T6_main_results.csv` | Accuracy and calibration of all estimators over 11,880 facility-years | Table 6 |
| `T7_paired_tests.csv` | Paired MAE ratios with bootstrap CIs and Holm-adjusted p-values | Table 7 |
| `T8_calibration.csv` | Interval coverage, CRPS and PIT tests | Table S5 |
| `T9_mae_by_fault_topology.csv` | PUE MAE by fault family and topology | Table S6 |
| `T9b_mae_by_facility.csv` | PUE MAE by facility and topology | Table S7 |
| `T10_ablations.csv` | Ablation summary | Table S8 |
| `T11_gross_error_localisation.csv` | Fault localisation rates | Table S9, Fig. 8a |
| `T12_clock_alignment.csv` | Recovery of clock offsets | Fig. 8b |
| `T12b_interval_accuracy.csv` | Hourly and monthly PUE accuracy | Table S10, Fig. 8c |
| `T13_runtime.csv` | Median runtime per facility-year | Table S11 |
| `T14_grade_risks.csv` | Grade risks under simple and guarded acceptance, PUE and WUE | Table 8, Fig. 9, Table S12 |
| `T14b_wue_boundary.csv` | WUE grading at the Paris site near a class limit | Table S12b, Fig. 10 |
| `T15_population_assumptions.csv` | Population study assumptions | Table S13 |
| `T16_population_headline.csv` | Population study results by scenario | Table S14, Fig. 11a |
| `T17_population_sensitivity.csv` | One-at-a-time sensitivity of the wrong-grade rate | Table S15, Fig. 11b |
| `T18_decision_sufficient_metering.csv` | Share of decidable grades by IT-meter class and topology | Fig. 12 |
| `T19_gameU_uncertainty_shares.csv` | Game U: Shapley shares of metric variance | Table S16, Fig. S6 |
| `T20_gameM_metering_value.csv` | Game M: value of each metering upgrade | Table 9, Fig. 13a |
| `T21_gameM_portfolios.csv` | Game M: upgrade portfolios against budget | Table S17, Fig. 13b |
| `T22_gameE_scenarios.csv` | Game E: benchmark scenarios with known faults | Fig. S7 |
| `T23_gameE_summary.csv` | Game E: recall of faulty meters | Table S18 |
| `T24_provenance_audit.csv` | Evidence graph audit: competency questions and re-execution | Table S20 |
| `T25_realistic_prevalence.csv` | Results reweighted to 30% fault prevalence | Table S12c, Fig. 7 |
| `T26_prevalence_ratio_tests.csv` | MAE ratios at 30% and design prevalence | Abstract, Fig. 7 |

## Estimator codes

| Code | Estimator |
|---|---|
| B0 | Naive reporting: metered values taken at face value |
| B1 | GUM uncertainty from nameplate accuracy, no reconciliation |
| B2 | Reconciliation twin using electrical balances only |
| P | Proposed fault-aware twin (Algorithm 1) |
| P-flat | P with flat priors (fidelity profiles ignored) |
| P-noalign | P without clock alignment |
| P-norobust | P without the robust gross-error test |
| P-cert | P that trusts calibration certificates (no in-situ calibration) |
| P-heat | P with the thermal balance always on (no redundancy gate) |
| P-water | P with the water balance added |

## Licence

These results are derived from data published under CC BY 4.0 and are released under the same licence
([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Please cite the paper when you reuse them.
