"""Score graph retrieval and entity linking against explicit, local annotations."""

import json
from argparse import ArgumentParser
from pathlib import Path

from app.kg.__main__ import add_retrieval_args, retrieval_config
from app.kg.context import GraphSession
from app.rag.corpus import digest, read_json

from .retrieval import citation_validity


def precision_recall(predicted, expected):
    proposed = set(predicted)
    gold = set(expected)
    hits = len(proposed & gold)
    return (hits / len(proposed) if proposed else None, hits / len(gold) if gold else None)


def evaluate(session, judgments):
    label, queries = judgments["label"], judgments["queries"]
    if not isinstance(label, str) or not label.strip() or not isinstance(queries, list) or not queries:
        raise ValueError("Provide a labeled, nonempty query list.")
    store = session.get_store()
    seen = set()
    results = []
    for item in queries:
        identifier = item["id"]
        if not isinstance(identifier, str) or not identifier.strip() or identifier in seen:
            raise ValueError("Query identifiers must be distinct strings.")
        seen.add(identifier)
        for name in ("node_ids", "edge_ids", "tasks", "cited_ids"):
            values = item.get(name, [])
            if not isinstance(values, list) or not all(isinstance(value, str) and value.strip() for value in values):
                raise ValueError("IDs and tasks must be arrays of strings.")
        if (not isinstance(item["query"], str) or not item["query"].strip()
                or "node_ids" not in item or "edge_ids" not in item):
            raise ValueError("Queries require text and explicit node and edge annotations.")
        if len(store.resolutions(item["node_ids"])) != len(set(item["node_ids"])):
            raise ValueError("Entity annotations must resolve in the graph.")
        if not store.has_edges(item["edge_ids"]):
            raise ValueError("Edge annotations must resolve in the graph.")
        evidence = session.retrieve(item["query"], item.get("tasks", []), item["specialist"])
        if evidence.status == "unavailable":
            raise ValueError("A graph query was unavailable.")
        meta = session.stages[item["specialist"]]
        linked = {m["node_ids"][0] for m in meta["mentions"] if not m["ambiguous"]}
        edges = meta["retrieved_evidence_ids"]
        link_precision, link_recall = precision_recall(linked, item["node_ids"])
        edge_precision, edge_recall = precision_recall(edges, item["edge_ids"])
        row = {
            "id": identifier, "link_precision": link_precision, "link_recall": link_recall,
            "edge_precision": edge_precision, "edge_recall": edge_recall,
            "ambiguity_rate": meta["ambiguous_mentions"] / len(meta["mentions"]) if meta["mentions"] else None,
            "graph_coverage": int(evidence.status == "available"),
            "graph_status": evidence.status, "graph_context_bytes": meta["context_bytes"],
            "latency_seconds": meta["latency_seconds"],
            "citation_validity": citation_validity(item.get("cited_ids", []), edges),
        }
        text_status = item.get("text_status")
        if text_status is not None:
            if text_status not in {"available", "insufficient", "unavailable", "disabled"}:
                raise ValueError("Invalid recorded text evidence status.")
            row["text_status"] = text_status
            row["text_available"] = int(text_status == "available")
        results.append(row)

    aggregate = {}
    for key in ("link_precision", "link_recall", "edge_precision", "edge_recall", "ambiguity_rate",
                "graph_coverage", "text_available", "graph_context_bytes", "latency_seconds", "citation_validity"):
        values = [row[key] for row in results if row.get(key) is not None]
        aggregate[key] = {"mean": sum(values) / len(values) if values else None, "count": len(values)}
    metadata = session.metadata()
    metadata.pop("specialists")
    return {"judgment_label": label, "judgment_sha256": digest(judgments), "graph": metadata,
            "queries": results, "aggregate": aggregate}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("judgments", type=Path)
    add_retrieval_args(parser)
    args = parser.parse_args()
    try:
        session = GraphSession(retrieval_config(args))
        try:
            output = evaluate(session, read_json(args.judgments, 2_000_000))
        finally:
            session.close()
    except (ValueError, OSError, KeyError, TypeError):
        parser.error("Invalid or unavailable graph input, annotations or configuration.")
    print(json.dumps(output, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
