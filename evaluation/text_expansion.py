"""Compare local persistent chunking strategies on author-labeled development probes."""

import json
from argparse import ArgumentParser
from pathlib import Path
from time import monotonic, process_time

from app.rag.context import build_context
from app.rag.corpus import digest, read_json
from app.rag.persistent import PersistentTextIndex, build
from evaluation.knowledge_audit import latency, means, ranking


def evaluate(index, judgments, k=4):
    if judgments.get("purpose") != "development_retrieval":
        raise ValueError("This command accepts only development judgments.")
    identifiers, rows = set(), []
    for row in judgments["queries"]:
        if row["id"] in identifiers:
            raise ValueError("Repeated query identifier.")
        identifiers.add(row["id"])
        started = monotonic()
        candidates = index.retrieve(row["query"], row["specialist"], "text", k)
        kept = build_context(candidates, 1800)
        elapsed = monotonic() - started
        documents = list(dict.fromkeys(item.chunk.source.document_id for item in kept.hits))
        # Anchors use content strings so chunk boundaries remain comparable. All
        # spans in a group must coexist in one returned chunk to count as complete.
        packed = [(hit.chunk.source.document_id, hit.chunk.text.casefold()) for hit in kept.hits]
        chunk_grades = {hit.chunk.evidence_id: max(
            (2 if all(text.casefold() in hit.chunk.text.casefold() for text in group["spans"]) else 1
             for group in row.get("support_groups", [])
             if hit.chunk.source.document_id == group["document_id"]
             and any(text.casefold() in hit.chunk.text.casefold() for text in group["spans"])),
            default=0,
        ) for hit in kept.hits}
        groups = row.get("support_groups", [])
        observed = [any(document == group["document_id"] and all(span.casefold() in text for span in group["spans"])
                        for document, text in packed) for group in groups]
        rows.append({"id": row["id"], "specialist": row["specialist"], "retrieved_documents": documents,
                     "latency_seconds": elapsed, "context_bytes": len(kept.payload.encode()),
                     "retrieved_chunk_grades": chunk_grades,
                     "packed_chunk_precision_at_k": sum(value > 0 for value in chunk_grades.values()) / k if groups else None,
                     "complete_support_group_fraction": sum(observed) / len(observed) if observed else None,
                     **ranking(documents, row["document_grades"], k)})
    return {"judgments_sha256": digest(judgments), "k": k, "index": index.provenance(),
            "aggregate": means(rows, ("precision_at_k", "recall_at_k", "hit_at_k", "reciprocal_rank_at_k",
                                      "ndcg_at_k", "judgment_coverage", "packed_chunk_precision_at_k",
                                      "complete_support_group_fraction")),
            "latency": latency([row["latency_seconds"] for row in rows]), "queries": rows}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("judgments", type=Path)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--words", type=int, default=45)
    args = parser.parse_args()
    judgments = read_json(args.judgments, 2_000_000)
    results = {}
    for strategy in ("fixed", "overlap", "paragraph", "section"):
        artifact = args.out_dir / f"{strategy}.sqlite"
        begin, cpu = monotonic(), process_time()
        report = build(args.input, artifact, "nih-streaming-development-v3", strategy, args.words)
        timing = {"wall_seconds": monotonic() - begin, "cpu_seconds": process_time() - cpu}
        results[strategy] = {**evaluate(PersistentTextIndex(artifact), judgments), "build": timing, "artifact_bytes": report["artifact_bytes"]}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
