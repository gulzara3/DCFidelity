# Notebook cells

`notebooks/DCFidelity_experiment.ipynb` is generated from these files. Each file is plain Python in the
VS Code / Jupytext "percent" format: `# %%` starts a code cell and `# %% [markdown]` a text cell.
In VS Code you can run them cell by cell with the Python extension (*Run Cell*).

| File | Notebook stage | Main outputs |
|---|---|---|
| `01_setup.py` | Dependencies, configuration, checkpointing, provenance log | `CFG`, `manifest.json` |
| `02_data.py` | Data download: Frontier, Open-Meteo weather, Energy-Charts grid mix | `raw/` |
| `03_facilities.py` | Real facility cleaning; simulation of five EU reference facilities | `interim/` |
| `04_model.py` | Facility table; meters, fault injection, all estimators including the proposed twin (`est_twin`), scoring rules | T0, T1, F1, F1b |
| `05_theory.py` | Analytical Results 1 to 4 and their numerical checks | T2 to T5, F2 to F5 |
| `06_grid.py` | Experiment grid with sharded checkpoints | `results/shards/` |
| `07_analysis.py` | Accuracy, calibration, ablations, statistical tests, prevalence reweighting | T6 to T13, T25, T26 |
| `08_conformity.py` | A to G grading, decision rules, population study, decision-sufficient metering | T14 to T18 |
| `09_shapley.py` | Shapley games U, M and E | T19 to T23 |
| `10_prov.py` | PROV-O evidence graph, competency questions, re-execution check, headline numbers and export | `prov/`, T24, `summary.json` |

After editing a file, rebuild the notebook and check that the tests still pass:

```bash
python scripts/build_notebook.py
pytest -q
```

Changing anything that affects results should come with a new `CODE_VERSION` in `01_setup.py`,
which invalidates old checkpoints.
