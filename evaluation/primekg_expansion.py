"""Compare sealed local PrimeKG graphs with concept-level development judgments."""

import json
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic

from app.kg.context import GraphConfig, GraphSession
from app.kg.store import normalize
from app.rag.context import RetrievalConfig, RetrievalSession
from app.rag.corpus import digest, read_json
from app.registry import SPECIALIST_REGISTRY
from evaluation.knowledge_audit import latency, means, ranking


def edge_key(relation, left, right):
    return relation + "|" + "|".join(sorted((normalize(left), normalize(right))))


def compare(path, rows, *, clinical_ranking=False, k=4, corpus=None):
    settings = GraphConfig(path, clinical_ranking=clinical_ranking)
    graph = GraphSession(settings)
    started = monotonic()
    store = graph.get_store()
    open_seconds = monotonic() - started
    text = RetrievalSession(RetrievalConfig(corpus_path=corpus, mode="hybrid")) if corpus else None
    results = []
    try:
        for item in rows:
            role = item["specialist"]
            found = graph.retrieve(item["query"], [], role)
            stage = graph.stages[role]
            identifiers = {node for mention in stage["mentions"] if not mention["ambiguous"] for node in mention["node_ids"]}
            identifiers.update(stage.get("disambiguated_nodes", []))
            names = {normalize(node["name"]) for node in stage["matched_entities"] if node["key"] in identifiers}
            annotated = {normalize(name) for name in item["entities"]}
            ranked = list(dict.fromkeys(edge_key(
                edge["relation"], edge["source_node"]["name"], edge["target_node"]["name"],
            ) for edge in found.edges))
            grades = {edge_key(*parts): 1 for parts in item["relevant_edges"]}
            row = {"id": item["id"], "status": found.status, "reason": found.reason, "entities": sorted(names),
                   "link_exact_match": int(names == annotated), "entity_recall": len(names & annotated) / len(annotated)
                   if annotated else None, "entity_precision": len(names & annotated) / len(names) if names else None,
                   "graph_context_bytes": len(found.payload.encode()), "returned_edges": ranked,
                   "latency_seconds": stage["latency_seconds"], "has_graph": int(bool(ranked)),
                   "negative_context_emission": int(bool(ranked)) if not grades else None,
                   **ranking(ranked, grades, k)}
            if text is not None:
                context = text.retrieve(item["query"], [], role)
                row["text_status"] = context.status
                row["text_documents"] = list(dict.fromkeys(hit.chunk.source.document_id for hit in context.hits))
                row["both_modalities_available"] = int(context.status == found.status == "available")
            results.append(row)
        return {"artifact_bytes": path.stat().st_size, "graph_open_and_hash_seconds": open_seconds,
                "provenance": store.manifest, "clinical_ranking": clinical_ranking,
                "text_corpus": text.provenance if text else None,
                "latency_graph_query": latency([row["latency_seconds"] for row in results]),
                "aggregate": means(results, ("precision_at_k", "recall_at_k", "hit_at_k", "reciprocal_rank_at_k",
                                              "ndcg_at_k", "link_exact_match", "entity_precision", "entity_recall",
                                              "negative_context_emission", "both_modalities_available")),
                "queries": results}
    finally:
        graph.close()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("judgments", type=Path)
    parser.add_argument("--excerpt", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--full", type=Path)
    parser.add_argument("--baseline-corpus", type=Path, required=True)
    parser.add_argument("--expanded-corpus", type=Path, required=True)
    args = parser.parse_args()
    judged = read_json(args.judgments, 2_000_000)
    rows = judged["queries"]
    if (judged.get("purpose") != "author_labeled_graph_development" or not rows
            or len({item["id"] for item in rows}) != len(rows)
            or any(row["specialist"] not in SPECIALIST_REGISTRY for row in rows)):
        parser.error("Supply a unique, author-labeled graph development set.")
    result = {"judgments_sha256": digest(judged), "label": judged["label"], "k": 4,
              "original_excerpt": compare(args.excerpt, rows, corpus=args.baseline_corpus),
              "candidate_baseline_text": compare(args.candidate, rows, corpus=args.baseline_corpus),
              "candidate_expanded_text": compare(args.candidate, rows, corpus=args.expanded_corpus)}
    if args.full:
        result["full_default_ranking"] = compare(args.full, rows, corpus=args.expanded_corpus)
        result["full_clinical_ranking"] = compare(args.full, rows, clinical_ranking=True, corpus=args.expanded_corpus)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
