# The evidence graph

Every reported value in this study can be traced back to the readings, meters, calibration
certificates, software and data files behind it. The notebook records this chain as a W3C PROV-O graph
(`results/prov/evidence_graph.ttl`, also as JSON-LD), and the paper audits it with five competency
questions.

![Evidence graph for the PUE of Frontier](../paper_figures/output/Fig14_evidence_graph.png)

*Fig. 14 of the paper: the chain behind one reported value, the PUE of Frontier under topology A.
All values are read from the published graph by `paper_figures/evidence_graph.py`.*

## Vocabularies

| Prefix | Namespace | Used for |
|---|---|---|
| `prov` | `http://www.w3.org/ns/prov#` | Entities, activities, agents and their relations (W3C PROV-O) |
| `sosa` | `http://www.w3.org/ns/sosa/` | Meters (`sosa:Sensor`) and their readings (`sosa:ObservationCollection`) |
| `qudt` | `http://qudt.org/schema/qudt/` | Numeric values and units |
| `dcf` | `https://w3id.org/dcfidelity/ns#` | Terms defined for this study (below) |

Resources of a run are named `https://w3id.org/dcfidelity/run/<config hash>/...`. The published run is
`e89f6761511f`.

## Main classes and properties

| Term | Kind | Meaning |
|---|---|---|
| `dcf:MetricEstimate` | class | A reported PUE, WUE or CUE value, with `qudt:numericValue`, `dcf:assignedGrade`, `dcf:gradeProbability` and `dcf:gradeDecidable95` |
| `dcf:UncertaintyStatement` | class | Standard uncertainty and 95% interval of an estimate (`dcf:hasUncertainty`) |
| `dcf:Attribution` | class | Shapley share of variance for one evidence source (`dcf:hasAttribution`, `dcf:player`, `dcf:shareOfVariancePct`) |
| `dcf:CalibrationEvidence` | class | Accuracy class, calibration age and prior uncertainty of a meter (`dcf:hasCalibrationEvidence`) |
| `dcf:EstimationActivity` | class | One run of an estimator (`dcf:method`, `dcf:nMonteCarlo`, `dcf:flaggedMeters`) |
| `prov:SoftwareAgent` | class | The notebook, with `dcf:estimatorCodeHash`, `dcf:configHash` and library versions |
| `dcf:sha256` | property | SHA-256 hash of a downloaded dataset |

## Competency questions

| ID | Question | Query | Answers (published run) |
|---|---|---|---|
| CQ1 | Which raw data stand behind a reported PUE? | `queries/cq1_raw_data_behind_pue.rq` | 1 |
| CQ2 | Which software version and method produced each estimate? | `queries/cq2_software_and_method.rq` | 12 |
| CQ3 | Which source dominates the uncertainty of each estimate? | `queries/cq3_dominant_uncertainty_source.rq` | 34 |
| CQ4 | Which grades are not decidable at 95% confidence? | `queries/cq4_undecidable_grades.rq` | 10 |
| CQ5 | Which calibration evidence supports each meter prior? | `queries/cq5_calibration_evidence.rq` | 203 |

Run them all with

```bash
python scripts/query_evidence_graph.py --show 5
```

The `.rq` files are plain SPARQL 1.1 and also run in Apache Jena, GraphDB, Blazegraph or any other
SPARQL tool. Load `results/prov/evidence_graph.ttl` first.

## Re-execution check

The notebook selects 25 grid tasks at random, re-runs them from the inputs recorded in the graph, and
compares the outputs with the stored results. All 25 reproduced exactly in the published run
(`results/tables/T24_provenance_audit.csv`).
