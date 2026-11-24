# %% [markdown]
# ## Stage 8: The evidence graph (W3C PROV-O) and the reproducibility check
# The append-only event log written by every stage becomes a PROV-O graph, aligned with SOSA (meters and observations) and QUDT (units). The `dcf:` namespace adds uncertainty statements, grade probabilities, calibration evidence and Shapley attributions. The graph is then queried with five audit competency questions, and a random sample of grid results is recomputed from scratch to check bit-level reproducibility.

# %%
#@title 27. Build the PROV-O evidence graph, answer competency questions, re-execute a sample
import inspect
from rdflib import Graph, Namespace, Literal, URIRef
from rdflib.namespace import PROV, RDF, RDFS, XSD, DCTERMS, FOAF

DCF = Namespace("https://w3id.org/dcfidelity/ns#"); RUN = Namespace(f"https://w3id.org/dcfidelity/run/{CFG_HASH}/")
SOSA = Namespace("http://www.w3.org/ns/sosa/"); QUDT = Namespace("http://qudt.org/schema/qudt/"); UNIT = Namespace("http://qudt.org/vocab/unit/")

def code_hash(*fns):
    return hashlib.sha256("".join(inspect.getsource(f) for f in fns).encode()).hexdigest()[:16]

def stage_provenance():
    tic = time.time(); g = Graph()
    for p, ns in dict(prov=PROV, dcf=DCF, run=RUN, sosa=SOSA, qudt=QUDT, unit=UNIT, dcterms=DCTERMS, foaf=FOAF).items():
        g.bind(p, ns)
    # vocabulary extension (minimal T-box)
    for c, parent, label in [(DCF.MetricEstimate, PROV.Entity, "Metric estimate"), (DCF.UncertaintyStatement, PROV.Entity, "Uncertainty statement"),
                             (DCF.Attribution, PROV.Entity, "Shapley attribution"), (DCF.CalibrationEvidence, PROV.Entity, "Calibration evidence"),
                             (DCF.EstimationActivity, PROV.Activity, "Twin estimation")]:
        g.add((c, RDF.type, RDFS.Class)); g.add((c, RDFS.subClassOf, parent)); g.add((c, RDFS.label, Literal(label)))
    nb = RUN["agent/notebook"]; g.add((nb, RDF.type, PROV.SoftwareAgent)); g.add((nb, RDFS.label, Literal("DCFidelity experiment notebook")))
    g.add((nb, DCF.estimatorCodeHash, Literal(code_hash(est_twin, _est_twin, est_naive, est_gum, apply_fault, make_readings))))
    g.add((nb, DCF.pythonVersion, Literal(platform.python_version()))); g.add((nb, DCF.configHash, Literal(CFG_HASH)))
    for k in ("numpy", "pandas", "scipy", "rdflib"):
        g.add((nb, DCF[f"version_{k}"], Literal(importlib.import_module(k).__version__)))
    orgs = {"esif": "National Renewable Energy Laboratory", "frontier": "Oak Ridge National Laboratory", "weather": "Open-Meteo", "ef": "Fraunhofer ISE Energy-Charts"}
    raw_nodes = {}
    for key, info in DATA_SOURCES.items():
        ent = RUN[f"dataset/{key}"]; raw_nodes[key] = ent; g.add((ent, RDF.type, PROV.Entity)); g.add((ent, DCF.sourceStatus, Literal(info["status"])))
        org = RUN["org/" + re.sub(r"\W", "_", orgs.get(key.split("_")[0], key))]; g.add((org, RDF.type, PROV.Organization)); g.add((org, FOAF.name, Literal(orgs.get(key.split("_")[0], key))))
        g.add((ent, PROV.wasAttributedTo, org))
        for f in ([info.get("files", {}).get(n) for n in ("esif_power.parquet", "esif_weather.parquet")] if key == "esif" else [info.get("file")]):
            if f:
                g.add((ent, DCF.sha256, Literal(f.get("sha256", "")))); g.add((ent, DCTERMS.source, Literal(f.get("url", ""))))
        if "licence" in info:
            g.add((ent, DCTERMS.license, Literal(info["licence"])))
    for line in open(PROV_EVENTS):
        ev = json.loads(line)
        if ev["kind"] == "activity":
            a = RUN[f"activity/{ev['name']}"]; g.add((a, RDF.type, PROV.Activity)); g.add((a, PROV.wasAssociatedWith, nb))
            g.add((a, PROV.startedAtTime, Literal(ev["started"], datatype=XSD.dateTime))); g.add((a, PROV.endedAtTime, Literal(ev["ended"], datatype=XSD.dateTime)))
            g.add((a, DCF.parameters, Literal(json.dumps(ev.get("params", {}), default=str)[:2000])))
            for gen in ev.get("generated", []):
                e = RUN["file/" + gen["path"]]; g.add((e, RDF.type, PROV.Entity)); g.add((e, PROV.wasGeneratedBy, a)); g.add((e, DCF.sha256, Literal(gen["sha256"])))
            for key, ent in raw_nodes.items():
                g.add((a, PROV.used, ent))
        elif ev["kind"] in ("figure", "table"):
            e = RUN[f"{ev['kind']}/{ev['name']}"]; g.add((e, RDF.type, PROV.Entity)); g.add((e, DCF.outputType, Literal(ev["kind"])))
            g.add((e, PROV.wasAttributedTo, nb)); g.add((e, DCF.dependsOnSurrogate, Literal(any_surrogate())))
    shares = pd.read_csv(DIRS["tables"] / "T19_gameU_uncertainty_shares.csv")
    for fac in FAC:
        meta = FAC[fac]["meta"]; src = raw_nodes.get("esif" if fac == "ESIF" else ("frontier" if fac == "Frontier" else f"weather_{fac}"))
        for topo in ("A", "B"):
            est = twin_internal(fac, topo, 0); meters = make_meters(meta, topo, 0)
            act = RUN[f"estimation/{fac}/{topo}"]; g.add((act, RDF.type, DCF.EstimationActivity)); g.add((act, PROV.wasAssociatedWith, nb))
            g.add((act, DCF.method, Literal("P: balance-constrained twin, log-gain form, Bayes-factor gross-error test"))); g.add((act, DCF.nMonteCarlo, Literal(CFG["N_MC"])))
            g.add((act, DCF.flaggedMeters, Literal(",".join(est["flags"]))))
            sensor_obs = {}
            for s, m in meters.items():
                sen = RUN[f"meter/{fac}/{topo}/{s}"]; g.add((sen, RDF.type, SOSA.Sensor)); g.add((sen, RDFS.label, Literal(f"{s} meter")))
                cal = RUN[f"calibration/{fac}/{topo}/{s}"]; g.add((cal, RDF.type, DCF.CalibrationEvidence)); g.add((cal, DCF.accuracyClassPct, Literal(m["cls"])))
                g.add((cal, DCF.calibrationAgeYears, Literal(m["age"]))); g.add((cal, DCF.priorStandardUncertainty, Literal(round(m["prior_sd"], 6)))); g.add((sen, DCF.hasCalibrationEvidence, cal))
                obs = RUN[f"observations/{fac}/{topo}/{s}"]; g.add((obs, RDF.type, SOSA.ObservationCollection)); g.add((obs, SOSA.madeBySensor, sen))
                if src is not None:
                    g.add((obs, PROV.wasDerivedFrom, src))
                g.add((act, PROV.used, obs)); g.add((act, PROV.used, cal)); sensor_obs[s] = obs
            for metric, unit in (("PUE", UNIT.UNITLESS), ("WUE", UNIT["L-PER-KiloW-HR"]), ("CUE", UNIT["KiloGM-PER-KiloW-HR"])):
                if metric not in est["samples"]:
                    continue
                smp = est["samples"][metric]; me = RUN[f"estimate/{fac}/{topo}/{metric}"]
                g.add((me, RDF.type, DCF.MetricEstimate)); g.add((me, RDFS.label, Literal(f"{metric} {fac} topology {topo}")))
                g.add((me, QUDT.numericValue, Literal(float(np.median(smp)), datatype=XSD.double))); g.add((me, QUDT.unit, unit)); g.add((me, PROV.wasGeneratedBy, act))
                for obs in sensor_obs.values():
                    g.add((me, PROV.wasDerivedFrom, obs))
                us = RUN[f"uncertainty/{fac}/{topo}/{metric}"]; q = np.quantile(smp, [0.025, 0.975])
                g.add((us, RDF.type, DCF.UncertaintyStatement)); g.add((me, DCF.hasUncertainty, us)); g.add((us, DCF.standardUncertainty, Literal(float(np.std(smp)), datatype=XSD.double)))
                g.add((us, DCF.coverageLow95, Literal(float(q[0]), datatype=XSD.double))); g.add((us, DCF.coverageHigh95, Literal(float(q[1]), datatype=XSD.double)))
                g.add((us, DCF.distribution, Literal("Monte Carlo (JCGM 101) from Gaussian posterior")))
                if metric in ("PUE", "WUE"):
                    edges = CFG[f"{metric}_EDGES"]; gs = grade_of(smp, edges); pr = np.bincount(gs, minlength=7) / len(gs)
                    g.add((me, DCF.assignedGrade, Literal(str(grade_letter(int(grade_of(np.median(smp), edges))))))); g.add((me, DCF.gradeProbability, Literal(float(pr.max()), datatype=XSD.double)))
                    g.add((me, DCF.gradeDecidable95, Literal(bool(pr.max() >= 0.95))))
                for r_ in shares[(shares.Facility == fac) & (shares.Topology == topo) & (shares.Metric == metric)].itertuples():
                    pl_id = re.sub(r"\W", "_", r_.Player); at = RUN[f"attribution/{fac}/{topo}/{metric}/{pl_id}"]
                    g.add((at, RDF.type, DCF.Attribution)); g.add((at, DCF.player, Literal(r_.Player))); g.add((at, DCF.shareOfVariancePct, Literal(float(r_.share_pct), datatype=XSD.double)))
                    g.add((me, DCF.hasAttribution, at)); g.add((at, PROV.wasGeneratedBy, RUN["activity/gameU"]))
    build_s = time.time() - tic
    ttl = DIRS["prov"] / "evidence_graph.ttl"; g.serialize(ttl, format="turtle"); g.serialize(DIRS["prov"] / "evidence_graph.jsonld", format="json-ld")
    CQ = {
        "CQ1 raw data behind Frontier's PUE (topology A)": f"""SELECT DISTINCT ?ds ?sha WHERE {{ <{RUN['estimate/Frontier/A/PUE']}> prov:wasDerivedFrom+ ?ds . ?ds a prov:Entity . OPTIONAL {{ ?ds dcf:sha256 ?sha }} FILTER(STRSTARTS(STR(?ds), "{RUN['dataset/']}")) }}""",
        "CQ2 software and method that produced each PUE": """SELECT ?est ?method ?code WHERE { ?est a dcf:MetricEstimate ; prov:wasGeneratedBy ?act . ?act dcf:method ?method ; prov:wasAssociatedWith ?ag . ?ag dcf:estimatorCodeHash ?code . FILTER(CONTAINS(STR(?est), "/PUE")) }""",
        "CQ3 dominant uncertainty source per estimate": """SELECT ?est ?player ?share WHERE { ?est dcf:hasAttribution ?a . ?a dcf:player ?player ; dcf:shareOfVariancePct ?share . FILTER NOT EXISTS { ?est dcf:hasAttribution ?b . ?b dcf:shareOfVariancePct ?s2 . FILTER(?s2 > ?share) } }""",
        "CQ4 grades not decidable at 95%": """SELECT ?est ?grade ?p WHERE { ?est dcf:gradeDecidable95 false ; dcf:assignedGrade ?grade ; dcf:gradeProbability ?p }""",
        "CQ5 calibration evidence behind each estimate": """SELECT ?est ?cal ?cls ?age WHERE { ?est prov:wasGeneratedBy ?act . ?act prov:used ?cal . ?cal a dcf:CalibrationEvidence ; dcf:accuracyClassPct ?cls ; dcf:calibrationAgeYears ?age }""",
    }
    rows = []
    for name, q in CQ.items():
        t0 = time.time(); res = list(g.query(q, initNs=dict(prov=PROV, dcf=DCF))); rows.append(dict(Question=name, Answers=len(res), Query_ms=1000 * (time.time() - t0)))
        print(f"\n{name}: {len(res)} answers"); [print("   ", " | ".join(str(x).split("/")[-1] if isinstance(x, URIRef) else str(x)[:60] for x in r)) for r in res[:6]]
    sample = GRID[["facility", "topology", "fault", "severity", "seed"]].drop_duplicates().sample(6 if QUICK else 25, random_state=1)
    ok = 0; n = 0
    for t in sample.itertuples(index=False):
        task = (t.facility, t.topology, t.fault, float(t.severity), int(t.seed))
        new = pd.DataFrame(run_task(task, FAC[t.facility], methods=["B0", "P"]))
        old = GRID[(GRID.facility == t.facility) & (GRID.topology == t.topology) & (GRID.fault == t.fault) & (GRID.severity == t.severity) & (GRID.seed == t.seed) & GRID.method.isin(["B0", "P"])]
        mm = new.merge(old, on=["method", "metric"], suffixes=("_new", "_old"))
        ok += int(np.all(np.abs(mm.point_new - mm.point_old) <= 1e-12)); n += 1
    rows.append(dict(Question="Re-execution: grid tasks reproduced exactly", Answers=f"{ok}/{n}", Query_ms=np.nan))
    rows.append(dict(Question="Graph size (triples)", Answers=len(g), Query_ms=np.nan))
    rows.append(dict(Question="Turtle file size (kB)", Answers=round(ttl.stat().st_size / 1024, 1), Query_ms=np.nan))
    rows.append(dict(Question="Graph build time (s)", Answers=round(build_s, 2), Query_ms=np.nan))
    save_table(pd.DataFrame(rows), "T24_provenance_audit", caption="Evidence-graph audit: competency questions, re-execution check and overhead.", float_fmt="%.1f")
    return {"triples": len(g), "reexecution": f"{ok}/{n}"}

run_stage("provenance", stage_provenance, outputs=["prov/evidence_graph.ttl", "tables/T24_provenance_audit.csv"])
print(pd.read_csv(DIRS["tables"] / "T24_provenance_audit.csv").to_string(index=False))

# %% [markdown]
# ## Summary and export
# This step collects the headline numbers into `summary.json` and zips all figures, tables and the evidence graph to `DCFidelity_outputs.zip` on Drive.

# %%
#@title 28. Headline numbers and export
def stage_summary():
    m = manifest(); t6 = pd.read_csv(DIRS["tables"] / "T6_main_results.csv"); pop = pd.read_csv(DIRS["tables"] / "T16_population_headline.csv")
    summ = dict(generated=now_iso(), config=CFG, config_hash=CFG_HASH, data_sources={k: v["status"] for k, v in DATA_SOURCES.items()},
                SURROGATE_DATA_USED=any_surrogate(), facilities={k: v["truth_metrics"] for k, v in FAC.items()},
                stage_meta={k: v.get("meta", {}) for k, v in m.items()}, main_results=t6.to_dict("records"), population=pop.to_dict("records"),
                realistic_prevalence=pd.read_csv(DIRS["tables"] / "T26_prevalence_ratio_tests.csv").to_dict("records"))
    save_json(summ, ROOT / "summary.json")
    zpath = ROOT / "DCFidelity_outputs.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("figures", "tables", "prov"):
            for f in DIRS[sub].glob("*"):
                if f.is_file():
                    z.write(f, f"{sub}/{f.name}")
        z.write(ROOT / "summary.json", "summary.json"); z.write(MANIFEST_PATH, "manifest.json")
    return {"zip": str(zpath)}

run_stage("summary", stage_summary, outputs=["summary.json", "DCFidelity_outputs.zip"])
S = load_json(ROOT / "summary.json")
print("Surrogate data used:", S["SURROGATE_DATA_USED"], "(must be False before publishing)")
print(pd.DataFrame(S["main_results"]).query("Metric == 'PUE'")[["Method", "MAE", "Cov95", "CRPS", "GradeAcc"]].round(2).to_string(index=False))
print(pd.DataFrame(S["population"]).round(2).to_string(index=False))
print(f"\nAll outputs: {ROOT}\nZip: {ROOT / 'DCFidelity_outputs.zip'}")
