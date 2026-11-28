# DCFidelity

### A provenance-aware digital twin for data centre PUE, WUE and CUE ratings

[![Paper](https://img.shields.io/badge/paper-under%20review-orange)](#citation)
[![Code: MIT](https://img.shields.io/badge/code-MIT-blue.svg)](LICENSE)
[![Results: CC BY 4.0](https://img.shields.io/badge/results-CC%20BY%204.0-lightgrey.svg)](results/README.md)
[![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)](requirements.txt)
[![tests](https://github.com/gulzara3/DCFidelity/actions/workflows/ci.yml/badge.svg)](https://github.com/gulzara3/DCFidelity/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gulzara3/DCFidelity/blob/main/notebooks/DCFidelity_experiment.ipynb)

Code, data pipeline, published results and evidence graph for the paper

> **Measurement uncertainty and decision-sufficient metering for data centre sustainability ratings:
> a provenance-aware digital twin for PUE, WUE and CUE**
> Gulzar Alam (corresponding author). *Manuscript under review.*

The European Union will soon grade data centres from A to G on power, water and carbon usage
effectiveness (PUE, WUE and CUE). The reported values rest on meters of uneven accuracy, data gaps,
clock errors and coarse emission factors. This repository treats each rating as a conformity decision
under measurement uncertainty. A digital twin reconciles electrical, thermal and water evidence,
calibrates meters in situ against an anchor meter and averages over explicit fault hypotheses. It
returns joint PUE, WUE and CUE distributions, grade probabilities, fault flags and a W3C PROV-O
evidence graph that makes every reported value traceable.

![Framework architecture](paper_figures/output/Fig01_architecture.png)

## Key results

Validated on 11,880 facility-years (real Frontier supercomputer data and five simulated EU reference
facilities, 33 controlled fault conditions, 30 seeds, truth retained throughout):

| Result | Value |
|---|---|
| PUE error, proposed twin vs naive reporting | 57% lower (MAE ratio 0.432, 95% CI 0.418 to 0.445) |
| PUE error at a realistic 30% fault prevalence | 67% lower, with 96.7% coverage of 95% intervals |
| Trusting calibration certificates instead | 33% higher PUE error |
| Grades assigned too favourably (consumer risk) | 15.2% naive, 4.8% twin, 2.1% with guarded acceptance |
| EU-like PUE grades estimated to be wrong today | 15.1% (population study, assumption-based) |
| Evidence graph | 3,426 triples; 5 competency questions; 25/25 re-executions identical |

Every number above is checked automatically against `results/` by `scripts/verify_results.py`.

## Repository structure

```
DCFidelity/
├── notebooks/
│   └── DCFidelity_experiment.ipynb   full experiment (Colab, L4 GPU), data download to evidence graph
├── src/notebook_cells/               the notebook as plain Python files (01_setup.py ... 10_prov.py)
├── scripts/
│   ├── verify_results.py             checks every headline number of the paper against results/
│   ├── query_evidence_graph.py       answers competency questions CQ1-CQ5 with SPARQL
│   ├── run_pipeline.py               runs the whole experiment headless (local machine or server)
│   └── build_notebook.py             rebuilds the notebook from src/notebook_cells/
├── queries/                          SPARQL queries for CQ1-CQ5 (.rq)
├── results/                          published run: tables, figures, summary, evidence graph
├── paper_figures/                    scripts and output for all figures of the paper and supplement
├── docs/
│   ├── REPRODUCIBILITY.md            paper item -> result file -> code, and how to re-run
│   ├── DATA.md                       data sources, licences and hashes
│   ├── PROVENANCE.md                 evidence graph vocabulary and competency questions
│   └── algorithm/                    Algorithm 1 (LaTeX, PDF, PNG)
├── tests/                            pytest suite, run by GitHub Actions on every push
├── requirements.txt                  verify, query, figures, tests
├── requirements-pipeline.txt         adds PyTorch to re-run the experiment
├── environment.yml                   conda alternative
├── CITATION.cff / .zenodo.json
└── LICENSE
```

## Quick start

### 1. Verify the published results (1 minute)

```bash
git clone https://github.com/gulzara3/DCFidelity.git
cd DCFidelity
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

python scripts/verify_results.py          # 21 headline numbers of the paper
python scripts/query_evidence_graph.py    # competency questions CQ1-CQ5 on the evidence graph
pytest -q                                 # full test suite
```

### 2. Rebuild all figures of the paper (1 to 2 minutes)

```bash
python paper_figures/make_paper_figures.py
```

This writes Figs. 1 to 14 and Figs. S1 to S7 to `paper_figures/output/`, named by their numbers in
the paper.

### 3. Re-run the whole experiment

**On Google Colab (recommended).** Click the *Open in Colab* badge, choose an L4 GPU runtime and run
all cells. The full run takes about 30 to 90 minutes. Outputs are saved to Google Drive, and the
notebook resumes from its last checkpoint after a disconnect.

**On your own machine.**

```bash
pip install -r requirements-pipeline.txt       # adds PyTorch (a CPU build is enough)
python scripts/run_pipeline.py --mode quick    # smoke test of the whole pipeline, 5 to 15 minutes
python scripts/run_pipeline.py --mode full     # the paper configuration
python scripts/verify_results.py --results runs/full
```

Quick mode uses 2 seeds and 1,000 Monte Carlo draws instead of 30 and 4,000. It tests the
pipeline; it does not reproduce the paper's numbers. PyTorch runs the large Monte Carlo studies; a
GPU makes them faster but is not required. See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for details, including the
map from every table and figure of the paper to its result file and code.

## Data

The pipeline downloads all data from the original providers and records their licences and SHA-256
hashes. No raw data are redistributed here.

| Dataset | Provider | Licence |
|---|---|---|
| Frontier facility energy data, 2023 | ORNL, Sun et al. (2024), *Scientific Data* | CC BY 4.0 |
| Historical weather, 2023 | Open-Meteo (ERA5-based) | CC BY 4.0 |
| Hourly electricity generation, 2023 | Energy-Charts, Fraunhofer ISE | CC BY 4.0 |

The NLR (formerly NREL) ESIF dataset was planned but excluded because its catalogue was offline
during the study. See [docs/DATA.md](docs/DATA.md).

## Evidence graph

Every reported value links back to its readings, meters, calibration certificates, software version
and source files through a W3C PROV-O graph (`results/prov/evidence_graph.ttl`). Fig. 14 of the paper
shows the chain behind the PUE of Frontier:

![Evidence graph](paper_figures/output/Fig14_evidence_graph.png)

```bash
python scripts/query_evidence_graph.py --show 5
```

See [docs/PROVENANCE.md](docs/PROVENANCE.md) for the vocabulary and the five competency questions.

## Citation

The paper is under review. Until it is published, please cite it as:

```bibtex
@unpublished{alam2026dcfidelity,
  author = {Alam, Gulzar; Roman, Muhammad},
  title  = {Measurement uncertainty and decision-sufficient metering for data centre sustainability
            ratings: a provenance-aware digital twin for {PUE}, {WUE} and {CUE}},
  year   = {2026},
  note   = {Manuscript under review}
}
```

GitHub's *Cite this repository* button (from `CITATION.cff`) gives the software citation. This entry
will be updated with the journal reference once the paper is published.

## Licence

Code: [MIT](LICENSE). Published results and figures: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/),
as they derive from CC BY 4.0 data. Raw data remain under their providers' licences.

## Contact

**Gulzar Alam** (corresponding author). Questions and bug reports are welcome through
[GitHub Issues](https://github.com/gulzara3/DCFidelity/issues).

## Acknowledgements

We thank Oak Ridge National Laboratory for publishing the Frontier facility dataset, and Open-Meteo and
Fraunhofer ISE (Energy-Charts) for open weather and electricity data.
