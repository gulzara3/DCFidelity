"""Answer the five competency questions (CQ1-CQ5) on the published W3C PROV-O evidence graph.

    python scripts/query_evidence_graph.py                 # summary for all five questions
    python scripts/query_evidence_graph.py --show 10       # also print the first 10 rows of each answer
    python scripts/query_evidence_graph.py --graph runs/full/prov/evidence_graph.ttl   # your own run

The queries live in queries/*.rq and can also be run in any SPARQL tool (e.g. Apache Jena, GraphDB).
For a graph from your own run, CQ1 names the run in its IRI; pass --run <config hash> to retarget it.
"""
import argparse
import time
from pathlib import Path

from rdflib import Graph

REPO = Path(__file__).resolve().parents[1]
PUBLISHED_RUN = "e89f6761511f"
# answers reported in the paper (Table S20 / results/tables/T24_provenance_audit.csv)
EXPECTED = {"cq1": 1, "cq2": 12, "cq3": 34, "cq4": 10, "cq5": 203}


def run_queries(graph_path, run=PUBLISHED_RUN, show=0, quiet=False):
    t0 = time.time()
    g = Graph()
    g.parse(str(graph_path))
    if not quiet:
        print(f"Loaded {graph_path} : {len(g):,} triples in {time.time() - t0:.2f} s\n")
    counts = {}
    for q in sorted((REPO / "queries").glob("cq*.rq")):
        text = q.read_text(encoding="utf-8").replace(PUBLISHED_RUN, run)
        t1 = time.time()
        rows = list(g.query(text))
        key = q.stem.split("_")[0]
        counts[key] = len(rows)
        if not quiet:
            title = q.read_text(encoding="utf-8").splitlines()[0].lstrip("# ")
            print(f"{title}\n  -> {len(rows)} answer(s) in {1000 * (time.time() - t1):.0f} ms")
            for r in rows[:show]:
                print("     ", " | ".join(str(v).replace(f"https://w3id.org/dcfidelity/run/{run}/", "run:") for v in r))
    return counts, len(g)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", default=str(REPO / "results" / "prov" / "evidence_graph.ttl"))
    ap.add_argument("--run", default=PUBLISHED_RUN, help="config hash of the run that produced the graph")
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    counts, n = run_queries(a.graph, a.run, a.show)
    if Path(a.graph).resolve() == (REPO / "results" / "prov" / "evidence_graph.ttl").resolve():
        ok = counts == EXPECTED and n == 3426
        print(f"\nMatches the paper (3,426 triples; answers {EXPECTED}): {'YES' if ok else 'NO'}")
        return 0 if ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
