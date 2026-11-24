"""The W3C PROV-O evidence graph answers the five competency questions as reported in the paper."""
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("qeg", REPO / "scripts" / "query_evidence_graph.py")
qeg = importlib.util.module_from_spec(spec); spec.loader.exec_module(qeg)


def test_competency_questions():
    counts, n_triples = qeg.run_queries(REPO / "results" / "prov" / "evidence_graph.ttl", quiet=True)
    assert n_triples == 3426
    assert counts == qeg.EXPECTED


def test_frontier_pue_chain():
    from rdflib import Graph, URIRef
    g = Graph(); g.parse(str(REPO / "results" / "prov" / "evidence_graph.ttl"))
    est = URIRef("https://w3id.org/dcfidelity/run/e89f6761511f/estimate/Frontier/A/PUE")
    vals = {str(p).split("#")[-1].split("/")[-1]: o.toPython() for p, o in g.predicate_objects(est)}
    assert abs(vals["numericValue"] - 1.0523) < 1e-4
    assert vals["assignedGrade"] == "A"
