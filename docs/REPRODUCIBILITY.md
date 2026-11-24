# Reproducing the paper

There are three levels of reproduction. Each one is self-contained.

| Level | What you check | Time | Command |
|---|---|---|---|
| 1. Verify | The published tables give every headline number in the paper | < 1 min | `python scripts/verify_results.py` |
| 2. Rebuild figures | All 21 figures of the paper and supplement, from the published results | 1 to 2 min | `python paper_figures/make_paper_figures.py` |
| 3. Re-run | The whole experiment, from data download to tables, figures and evidence graph | 30 to 90 min on Colab (L4) | Colab notebook, or `python scripts/run_pipeline.py --mode full` |

The published run is in `results/`. It was produced on Google Colab on 23 November 2026 with
`CODE_VERSION = "2026-11-24-final"` and configuration hash `e89f6761511f`
(Python 3.13.16, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3, rdflib 7.6.0).
All datasets were downloaded; no surrogate data were used (`results/summary.json`).

## Determinism

All random draws use fixed seeds. Each experiment-grid task seeds `numpy.random.default_rng` with a hash
of `MASTER_SEED = 20261122` and the task identity (facility, topology, fault, severity, seed), and the
analysis steps use fixed constants. A re-run with the same code version and configuration therefore gives
the same task results. The evidence graph records the code hash and
configuration hash of every estimate, and the notebook re-executes 25 randomly chosen grid tasks from
the graph's recorded inputs. All 25 reproduced exactly in the published run.

One exception: the 2-million-draw Monte Carlo check of Result 2 (Table T3) uses PyTorch's default
generator on the GPU, so its correlations vary in the fourth decimal from run to run. The population
study seeds its own PyTorch generator, but GPU and CPU streams differ, so CPU runs give slightly
different population percentages.

Results can differ in the last digits across platforms because of floating-point library differences
(BLAS, NumPy versions). The checks in `scripts/verify_results.py` use tolerances at the precision
reported in the paper. Live data services (Open-Meteo, Energy-Charts) may also revise past values, which
slightly changes the simulated facilities and the emission factors in a new download.

## Paper items and where they come from

Notebook stages refer to the cell files in `src/notebook_cells/`. All tables are in `results/tables/`,
all notebook figures in `results/figures/`, and the paper figures in `paper_figures/output/`.

### Main paper

| Paper item | Content | Result file | Produced by |
|---|---|---|---|
| Fig. 1 | Framework architecture | `paper_figures/output/Fig01_architecture` | `paper_figures/schematics.py` |
| Fig. 2 | Metering topologies A and B | `paper_figures/output/Fig02_topologies` | `paper_figures/schematics.py` |
| Fig. 3, Table 3 | Reference facilities | `F1_facilities`, `T1_facilities.csv` | `04_model.py` |
| Fig. 4 | Result 1: topology sensitivity | `F2_result1_topology`, `T2_result1_topology.csv` | `05_theory.py` |
| Fig. 5 | Result 2: joint metric errors | `F3_result2_joint_errors`, `T3_result2_correlation.csv` | `05_theory.py` |
| Fig. 6, Table 6 | Accuracy and calibration | `F6_accuracy_heatmap`, `T6_main_results.csv` | `07_analysis.py` |
| Table 7 | Paired PUE comparisons | `T7_paired_tests.csv` | `07_analysis.py` |
| Fig. 7 | Fault prevalence | `F16_prevalence`, `T25_realistic_prevalence.csv`, `T26_prevalence_ratio_tests.csv` | `07_analysis.py` |
| Fig. 8 | Fault localisation and clock alignment | `T11`, `T12`, `T12b` | `paper_figures/make_paper_figures.py` |
| Fig. 9, Table 8 | PUE grade risks | `T14_grade_risks.csv` | `08_conformity.py`, figure re-drawn by `make_paper_figures.py` |
| Fig. 10 | WUE grading near a class limit | `F10b_wue_boundary`, `T14b_wue_boundary.csv` | `08_conformity.py` |
| Fig. 11 | Population study | `F11_population_headline`, `T16`, `T17` | `08_conformity.py` |
| Fig. 12 | Decision-sufficient metering | `F12_decision_sufficient_metering`, `T18` | `08_conformity.py` |
| Fig. 13, Table 9 | Game M: metering value per euro | `F14_gameM_metering_value`, `T20`, `T21` | `09_shapley.py` |
| Fig. 14 | Evidence graph of one reported value | `prov/evidence_graph.ttl` | `paper_figures/evidence_graph.py` |
| Section 5.9 | Evidence graph audit | `T24_provenance_audit.csv` | `10_prov.py`, `scripts/query_evidence_graph.py` |
| Algorithm 1 | Fault-aware in-situ reconciliation | `docs/algorithm/` | `04_model.py` (`est_twin`) |

### Supplementary material

| Item | Content | Result file | Produced by |
|---|---|---|---|
| Table S3 | Frontier column mapping | `T0_data_mapping.csv` | `04_model.py` |
| Table S5, Fig. S4 | Calibration of probabilistic estimators | `T8_calibration.csv`, `F7_calibration` | `07_analysis.py` |
| Table S6 | PUE MAE by fault family and topology | `T9_mae_by_fault_topology.csv` | `07_analysis.py` |
| Table S7 | PUE MAE by facility | `T9b_mae_by_facility.csv` | `07_analysis.py` |
| Table S8 | Ablations | `T10_ablations.csv` | `07_analysis.py` |
| Table S9 | Fault localisation rates | `T11_gross_error_localisation.csv` | `07_analysis.py` |
| Table S10 | Interval-level PUE accuracy | `T12b_interval_accuracy.csv` | `07_analysis.py` |
| Table S11 | Runtime | `T13_runtime.csv` | `07_analysis.py` |
| Table S12 | WUE grade risks | `T14_grade_risks.csv` (WUE rows) | `08_conformity.py` |
| Table S12b | WUE grading at the Paris site | `T14b_wue_boundary.csv` | `08_conformity.py` |
| Table S12c | Results at 30% fault prevalence | `T25_realistic_prevalence.csv` | `07_analysis.py` |
| Tables S13 to S15 | Population study | `T15`, `T16`, `T17` | `08_conformity.py` |
| Table S16, Fig. S6 | Game U: uncertainty shares | `T19_gameU_uncertainty_shares.csv`, `F13_gameU_shares` | `09_shapley.py` |
| Table S17 | Game M portfolios | `T21_gameM_portfolios.csv` | `09_shapley.py` |
| Table S18, Fig. S7 | Game E: validation against known faults | `T22`, `T23`, `F15_gameE_validation` | `09_shapley.py` |
| Table S20 | Evidence graph audit | `T24_provenance_audit.csv` | `10_prov.py` |
| Fig. S1 | Frontier thermal balance | `F1b_frontier_thermal_balance` | `04_model.py` |
| Fig. S2 | Result 3: emission-factor resolution | `F4_result3_ef_resolution`, `T4` | `05_theory.py` |
| Fig. S3 | Result 4: misgrade probability | `F5_result4_misgrade`, `T5` | `05_theory.py` |
| Fig. S5 | Response curves | `F8_response_curves` | `07_analysis.py` |

## Re-running on Colab

1. Open `notebooks/DCFidelity_experiment.ipynb` in Colab (badge in the README).
2. Runtime > Change runtime type > L4 GPU (a CPU runtime also works, more slowly).
3. Keep `RUN_MODE = "full"` and `ESIF_MODE = "exclude"` to match the paper, then Runtime > Run all.
4. Outputs are written to Google Drive under `MyDrive/DCFidelity/`. After a disconnect, run all cells
   again: finished stages are skipped and the experiment grid resumes from the last saved shard.
5. Check your run: `python scripts/verify_results.py --results <your output folder>`.

## Re-running locally

```bash
pip install -r requirements-pipeline.txt          # adds PyTorch; a CPU build is enough
python scripts/run_pipeline.py --mode quick      # smoke test of the whole pipeline
python scripts/run_pipeline.py --mode full       # paper configuration
python scripts/verify_results.py --results runs/full
python scripts/query_evidence_graph.py --graph runs/full/prov/evidence_graph.ttl --run <config hash>
```

The config hash of a run is printed at start-up and stored in `summary.json`. Quick mode uses 2 seeds
and 1,000 Monte Carlo draws instead of 30 and 4,000, so its numbers differ from the paper. It exists to
test the pipeline, not to reproduce the results.

If a download fails, the notebook substitutes a clearly labelled surrogate dataset so that the pipeline
still completes. Every figure made from surrogate data carries a red "SURROGATE DATA" watermark, and
`summary.json` records `"SURROGATE_DATA_USED": true`. Such a run is a software test, not a reproduction.
