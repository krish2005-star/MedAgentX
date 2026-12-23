"""Compare local knowledge artifacts using explicit development relevance judgments."""

import json
import math
import sys
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, process_time

try:
    from resource import RUSAGE_SELF, getrusage
except ImportError:
    getrusage = None

from app.kg.context import GraphConfig, GraphSession
from app.rag.context import RetrievalConfig, RetrievalSession
from app.rag.corpus import DEFAULT_CORPUS, digest, read_json
from app.rag.index import MODES, LEXICAL_MODES
from app.registry import SPECIALIST_REGISTRY
from evaluation import graph
from evaluation.retrieval import citation_validity, score_ranking


def latency(values):
    ordered = sorted(values)
    return {f"p{q}_seconds": ordered[math.ceil(len(ordered) * q / 100) - 1] for q in (50, 95)} if ordered else {}


def ranking(identifiers, grades, k):
    if not grades:
        grades = {"no-relevant-evidence": 0}
    return {**score_ranking(identifiers, grades, k),
            "hit_at_k": int(any(grades.get(identifier, 0) > 0 for identifier in identifiers[:k]))}


def means(rows, keys):
    result = {}
    for key in keys:
        values = [row[key] for row in rows if row.get(key) is not None]
        name = {"hit_at_k": "hit_rate_at_k", "reciprocal_rank_at_k": "mrr_at_k"}.get(key, key)
        result[name] = {"mean": sum(values) / len(values) if values else None, "count": len(values)}
    return result


def text_report(config, rows, known_ids):
    clock, cpu = monotonic(), process_time()
    session = RetrievalSession(config)
    index = session.get_index()
    build_wall = monotonic() - clock
    build_cpu = process_time() - cpu
    archive_bytes = None
    if config.mode not in LEXICAL_MODES:
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "index.json"
            index.save(path)
            archive_bytes = path.stat().st_size
    results = []
    for row in rows:
        grades = row["document_grades"]
        citations = row.get("cited_document_ids", [])
        semantic = row.get("citation_support", {})
        if (not isinstance(grades, dict) or not grades.keys() <= known_ids
                or any(type(value) is not int or value not in (0, 1, 2) for value in grades.values())
                or not isinstance(citations, list) or not all(isinstance(value, str) for value in citations)
                or not isinstance(semantic, dict) or not semantic.keys() <= set(citations)
                or any(type(value) is not bool for value in semantic.values())):
            raise ValueError("Invalid document judgments or citation annotations.")
        result = session.retrieve(row["query"], row.get("tasks", []), row["specialist"])
        identifiers = list(dict.fromkeys(hit.chunk.source.document_id for hit in result.hits))
        results.append({
            "id": row["id"], "status": result.status, "retrieved_documents": identifiers,
            "latency_seconds": result.latency_seconds,
            **ranking(identifiers, grades, config.top_k),
            "citation_in_context": citation_validity(citations, identifiers),
            "annotated_citation_support": sum(semantic.values()) / len(semantic) if semantic else None,
            "citation_annotation_count": len(semantic),
        })
    return {
        "provenance": index.provenance(),
        "manifest_bytes": config.corpus_path.stat().st_size,
        "serialized_index_bytes": archive_bytes,
        "index_build_wall_seconds": build_wall,
        "index_build_cpu_seconds": build_cpu,
        "query_latency": latency([item["latency_seconds"] for item in results]),
        "aggregate": means(results, ("precision_at_k", "recall_at_k", "hit_at_k", "reciprocal_rank_at_k", "ndcg_at_k",
                                     "judgment_coverage", "citation_in_context", "annotated_citation_support")),
        "queries": results,
    }


def graph_report(path, label, rows, k):
    session = GraphSession(GraphConfig(path))
    results = []
    try:
        for row in rows:
            scores = graph.evaluate(session, {"label": label, "queries": [row]})["queries"][0]
            stage = session.stages[row["specialist"]]
            links = {mention["node_ids"][0] for mention in stage["mentions"] if not mention["ambiguous"]}
            scores["entity_set_exact_match"] = int(links == set(row["node_ids"]))
            scores.update(ranking(stage["retrieved_evidence_ids"], {key: 1 for key in row["edge_ids"]}, k))
            results.append(scores)
        return {
            "artifact_bytes": path.stat().st_size,
            "provenance": {key: value for key, value in session.metadata().items() if key != "specialists"},
            "query_latency": latency([item["latency_seconds"] for item in results]),
            "aggregate": means(results, ("precision_at_k", "recall_at_k", "hit_at_k", "reciprocal_rank_at_k", "ndcg_at_k",
                                         "entity_set_exact_match", "link_precision", "link_recall",
                                         "edge_precision", "edge_recall", "citation_validity")),
            "queries": results,
        }
    finally:
        session.close()


def evaluate(judgments, candidate, *, baseline=DEFAULT_CORPUS, mode="hybrid", k=4, graph_path=None):
    from app.rag.corpus import load_corpus

    if judgments.get("purpose") != "development_retrieval" or not isinstance(judgments.get("label"), str):
        raise ValueError("This comparison requires a labeled development retrieval set.")
    rows, graph_rows = judgments["text_queries"], judgments.get("graph_queries", [])
    for group in (rows, graph_rows):
        seen = set()
        for row in group:
            identifier, query, role = row["id"], row["query"], row["specialist"]
            if (not isinstance(identifier, str) or not identifier.strip() or identifier in seen
                    or not isinstance(query, str) or not query.strip() or role not in SPECIALIST_REGISTRY
                    or not isinstance(row.get("tasks", []), list)
                    or not all(isinstance(task, str) for task in row.get("tasks", []))):
                raise ValueError("Invalid or duplicate development query.")
            seen.add(identifier)
    if not rows or bool(graph_rows) != (graph_path is not None):
        raise ValueError("Supply text queries and pair graph annotations with a local graph artifact.")
    known_ids = {source.document_id for path in (baseline, candidate) for source in load_corpus(path).sources}
    result = {"label": judgments["label"], "judgment_sha256": digest(judgments), "mode": mode, "k": k,
              "baseline": text_report(RetrievalConfig(mode=mode, top_k=k, corpus_path=baseline), rows, known_ids),
              "candidate": text_report(RetrievalConfig(mode=mode, top_k=k, corpus_path=candidate), rows, known_ids)}
    if graph_path:
        result["graph"] = graph_report(graph_path, judgments["label"], graph_rows, k)
    result["peak_process_rss"] = (
        {"value": getrusage(RUSAGE_SELF).ru_maxrss, "units": "bytes" if sys.platform == "darwin" else "KiB"}
        if getrusage else None
    )
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("judgments", type=Path)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--graph", type=Path)
    parser.add_argument("--mode", default="hybrid", choices=MODES)
    parser.add_argument("--top-k", type=int, default=4)
    args = parser.parse_args()
    try:
        output = evaluate(read_json(args.judgments, 2_000_000), args.candidate,
                          mode=args.mode, k=args.top_k, graph_path=args.graph)
    except (KeyError, ValueError, OSError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
