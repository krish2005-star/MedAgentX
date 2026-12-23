"""Compare exact BGE and sparse retrieval on the same authored queries."""
from argparse import ArgumentParser
from collections import Counter
from contextlib import closing
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from time import monotonic

import numpy as np

from app.rag.bge import DenseConfig, DenseIndex
from app.rag.context import build_context
from app.rag.persistent import PersistentTextIndex
from evaluation.knowledge_audit import latency, means, ranking

METRICS = ("precision_at_k", "recall_at_k", "hit_at_k", "reciprocal_rank_at_k", "ndcg_at_k",
           "judgment_coverage")


def combined_groups(hits, groups):
    return [any(hit.chunk.source.document_id == group["document_id"]
                and all(span.casefold() in hit.chunk.text.casefold() for span in group["spans"])
                for hit in hits) for group in groups]


def evaluate(index, queries, mode, embeddings):
    rows = []
    cite = Counter()
    with closing(index.index.connect()) as db:
        hashes = dict(db.execute("SELECT id,fingerprint FROM documents"))
    for item, vector in zip(queries, embeddings, strict=True):
        start = monotonic()
        if mode == "text":
            hits = index.index.retrieve(item["query"], item["specialist"], mode, 4)
        else:
            hits = index.retrieve(item["query"], item["specialist"], mode, 4, vector=vector)
        kept = build_context(hits, 1800)
        elapsed = monotonic() - start
        docs = list(dict.fromkeys(hit.chunk.source.document_id for hit in kept.hits))
        relevant = [item["document_grades"][doc] for doc in docs if doc in item["document_grades"]]
        groups = combined_groups(kept.hits, item.get("support_groups", []))
        for hit in kept.hits:
            source = hit.chunk.source
            cite["total"] += 1
            cite["valid"] += hashes.get(source.document_id) == source.document_sha256 and source.url.startswith("https://")
        rows.append({"id": item["id"], "role": item["specialist"], "documents": docs,
                     "retrieved": [hit.chunk.evidence_id for hit in kept.hits], "latency_seconds": elapsed,
                     "counts": {"passages": len(kept.hits), "judged_irrelevant": sum(
                         item["document_grades"].get(hit.chunk.source.document_id) == 0
                         or item.get("no_corpus_evidence", False) for hit in kept.hits),
                         "judged_passages": sum(hit.chunk.source.document_id in item["document_grades"]
                                               or item.get("no_corpus_evidence", False) for hit in kept.hits),
                         "groups_kept": sum(groups), "groups_total": len(groups),
                         "emergency_groups_kept": sum(groups) if item.get("emergency") else 0,
                         "emergency_groups_total": len(groups) if item.get("emergency") else 0,
                         "positive": any(item["document_grades"].values()),
                         "abstained": not kept.hits, "known_negative": item.get("no_corpus_evidence", False)},
                     "mean_judged_relevance": mean(relevant) if relevant else None,
                     "support_group_fraction": mean(groups) if groups else None,
                     **ranking(docs, item["document_grades"], 4)})
    totals = {field: sum(row["counts"][field] for row in rows) for field in rows[0]["counts"]}
    counts = {"irrelevant_passages_among_judged": [totals["judged_irrelevant"], totals["judged_passages"]],
              "judged_passages": [totals["judged_passages"], totals["passages"]],
              "abstentions": [totals["abstained"], len(rows)],
              "false_abstentions": [sum(r["counts"]["abstained"] and r["counts"]["positive"] for r in rows),
                                    totals["positive"]],
              "negative_abstentions": [sum(r["counts"]["abstained"] and r["counts"]["known_negative"] for r in rows),
                                       totals["known_negative"]],
              "evidence_group_coverage": [totals["groups_kept"], totals["groups_total"]],
              "emergency_group_coverage": [totals["emergency_groups_kept"], totals["emergency_groups_total"]]}
    return {"aggregate": means(rows, (*METRICS, "support_group_fraction", "mean_judged_relevance")),
            "safety_counts": counts,
            "specialties": {role: means([row for row in rows if row["role"] == role], METRICS)
                            for role in sorted({row["role"] for row in rows})},
            "citation_metadata": cite, "ranking_and_packing_latency": latency([row["latency_seconds"] for row in rows]),
            "rows": rows}


def run(text, config, source):
    queries = json.loads(source.read_text())
    if queries["purpose"] != "development_retrieval":
        raise ValueError("Development judgments required.")
    queries = queries["queries"]
    index = DenseIndex(PersistentTextIndex(text), config)
    times, rows, clipped = [], [], []
    try:
        for item in queries:
            start = monotonic()
            vectors, truncated, _ = index.worker.encode([item["query"]], True)
            times.append(monotonic()-start)
            rows.append(vectors[0])
            clipped.extend(truncated)
        smoke, truncation, tokens = index.worker.encode(["short", "repeat " * 700], True)
        assert smoke.shape == (2, 384) and truncation == [False, True] and tokens[-1] > 512
        batched, _, _ = index.worker.encode([q["query"] for q in queries[:4]], True)
        max_delta = float(np.max(np.abs(np.stack(rows[:4])-batched)))
        assert max_delta < 1e-5
        out = {"source": index.provenance(), "queries": len(queries), "cold_query_seconds": times[0],
               "warm_query_encoding_latency": latency(times[1:]), "truncated_query_count": sum(clipped),
               "batch_single_max_abs_delta": max_delta, "smoke_token_counts": tokens, "methods": {}}
        for mode in ("text", "bge_dense", "bge_hybrid"):
            out["methods"][mode] = evaluate(index, queries, mode, rows)
        out["hybrid_settings"] = {}
        for depth, rrf, cosine in ((6, 60, .40), (24, 60, .40), (12, 20, .40), (12, 60, .55), (12, 60, .65)):
            index.config = replace(config, depth=depth, rrf_k=rrf, min_cosine=cosine)
            result = evaluate(index, queries, "bge_hybrid", rows)
            out["hybrid_settings"][f"depth={depth},rrf={rrf},cosine={cosine:.2f}"] = result["aggregate"]
        return out
    finally:
        index.close()


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("text", "python", "model", "index", "judgments"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.text, DenseConfig(args.python, args.model, args.index), args.judgments), indent=2))
