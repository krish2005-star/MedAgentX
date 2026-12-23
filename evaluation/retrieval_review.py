"""Build a blinded evidence pool and summarize independently adjudicated judgments."""
import argparse
from dataclasses import replace
from contextlib import closing
import hashlib
import json
from pathlib import Path
from random import Random

from app.kg.context import GraphConfig, GraphSession
from app.rag.bge import DenseConfig, DenseIndex
from app.rag.context import build_context
from app.rag.corpus import digest
from app.rag.persistent import PersistentTextIndex
from app.rag.relevance import RelevancePolicy
from evaluation.knowledge_audit import means, ranking


def package(query_path, text, config, graphs, output_dir, *, seed, depth=4, legacy_inputs=()):
    probes = json.loads(query_path.read_text())
    index = DenseIndex(PersistentTextIndex(text), config)
    graph_sessions = {name: GraphSession(GraphConfig(path)) for name, path in graphs.items()}
    legacy = None
    if legacy_inputs:
        from app.rag.index import EvidenceIndex
        from evaluation.medlineplus_comparison import in_memory

        corpus = in_memory(legacy_inputs)
        with closing(index.index.connect()) as db:
            document_ids = {row[0] for row in db.execute("SELECT id FROM documents")}
        if {source.document_id for source in corpus.sources} != document_ids:
            raise ValueError("Legacy comparison must use the same document corpus.")
        legacy = EvidenceIndex.build(corpus)
    rng = Random(seed)
    packets, key = [], {}
    try:
        for item in probes:
            pool, arms, mentions = {}, {}, {}

            def add(modality, source_id, payload):
                blind_id = hashlib.sha256(f"{seed}:{item['id']}:{modality}:{source_id}".encode()).hexdigest()[:24]
                pool.setdefault(blind_id, {"id": blind_id, "modality": modality, **payload})
                return blind_id

            vectors, _, _ = index.worker.encode([item["query"]], True)
            for arm, mode, policy in (("bm25", "text", None), ("dense", "bge_dense", None),
                                      ("hybrid", "bge_hybrid", None),
                                      ("filtered", "bge_hybrid", RelevancePolicy())):
                index.config = replace(config, relevance=policy)
                hits = (index.index.retrieve(item["query"], item["role"], mode, depth) if mode == "text"
                        else index.retrieve(item["query"], item["role"], mode, depth, vector=vectors[0]))
                packed = build_context(hits, 1800).hits
                arms[arm] = [add("text", hit.chunk.evidence_id, {"title": hit.chunk.source.title,
                             "reference": hit.chunk.source.url, "excerpt": hit.chunk.text}) for hit in packed]
            if legacy is not None:
                for arm in ("sparse", "dense", "hybrid"):
                    hits = legacy.retrieve(item["query"], item["role"], arm, depth)
                    arms[f"legacy_{arm}"] = [
                        add("text", hit.chunk.evidence_id, {"title": hit.chunk.source.title,
                            "reference": hit.chunk.source.url, "excerpt": hit.chunk.text})
                        for hit in build_context(hits, 1800).hits
                    ]
            for arm, graph in graph_sessions.items():
                reply = graph.retrieve(item["query"], [], item["role"])
                arms[arm] = [add("graph", edge["evidence_id"], {
                    "source_node": edge["source_node"], "target_node": edge["target_node"],
                    "relation": edge["relation"]}) for edge in reply.edges[:depth]]
                mentions[arm] = graph.stages[item["role"]]["matched_entities"]
            entries = sorted(pool.values(), key=lambda row: row["id"])
            rng.shuffle(entries)
            packets.append({**item, "evidence": entries})
            key[item["id"]] = {"arms": arms, "matches": mentions, "family": item["family"]}
    finally:
        index.close()
        for session in graph_sessions.values():
            session.close()
    output_dir.mkdir(mode=0o700)
    (output_dir / "reviewer-packet.json").write_text(json.dumps(packets, indent=2) + "\n")
    (output_dir / "custodian-key.json").write_text(json.dumps({"query_sha256": digest(probes),
        "packet_sha256": digest(packets), "depth": depth, "queries": key}, indent=2) + "\n")
    template = {item["id"]: {"grades": {entry["id"]: None for entry in item["evidence"]},
                             "required_groups": [], "emergency_groups": [], "entity_gold": None,
                             "citation_assessments": [], "notes": ""} for item in packets}
    (output_dir / "blank-annotations.json").write_text(json.dumps(template, indent=2) + "\n")


def summarize(custodian, adjudicated):
    collected = {}
    for query, scope in custodian["queries"].items():
        if query not in adjudicated:
            continue
        row = adjudicated[query]
        grades = {key: value for key, value in row["grades"].items() if value in (0, 1, 2)}
        pooled = {key for ids in scope["arms"].values() for key in ids}
        if not set(grades) <= pooled:
            raise ValueError("Unexpected evidence identifier.")
        for arm, identifiers in scope["arms"].items():
            # Keep missing grades distinct. Recall and nDCG use adjudicated pooled gold only.
            observed = [grades[key] for key in identifiers if key in grades]
            scoped_gold = {key: grade for key, grade in grades.items() if any(
                key in other_ids and other.startswith("graph_")==arm.startswith("graph_")
                for other, other_ids in scope["arms"].items())}
            counts = {
                "judged": len(observed), "returned": len(identifiers), "irrelevant": observed.count(0),
                "abstention": int(not identifiers), "positive_query": int(any(scoped_gold.values())),
                "false_abstention": int(not identifiers and any(scoped_gold.values())),
            }
            for field in ("required_groups", "emergency_groups"):
                groups = row[field]
                counts[field] = (sum(bool(set(group)&set(identifiers)) for group in groups), len(groups))
            if arm.startswith("graph_") and row["entity_gold"] is not None:
                predicted = {entity["key"] for entity in scope["matches"][arm]}
                actual = set(row["entity_gold"])
                counts["entity_hits"] = len(predicted & actual)
                counts["entity_predictions"] = len(predicted)
                counts["entity_gold"] = len(actual)
                counts["entity_exact"] = int(predicted == actual)
            citations = [c for c in row["citation_assessments"] if c["evidence_id"] in identifiers]
            counts["citation_reviewed"] = len(citations)
            counts["citation_valid"] = sum(c["identifier_valid"] is True for c in citations)
            counts["citation_support"] = sum(c["semantic_support"] == "supported" for c in citations)
            # Report missing judgments through coverage; rank metrics require every returned item judged.
            collected.setdefault(arm, []).append({"query": query, "family": scope["family"],
                "counts": counts, **(ranking(identifiers, scoped_gold, custodian["depth"])
                                     if scoped_gold and len(observed) == len(identifiers) else {})})
    keys = ("precision_at_k", "recall_at_k", "hit_at_k", "reciprocal_rank_at_k", "ndcg_at_k")
    return {key: {"denominator_queries": len(rows), "aggregate": means(rows, keys), "rows": rows}
            for key, rows in collected.items()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("key", type=Path)
    cli.add_argument("adjudicated", type=Path)
    args = cli.parse_args()
    print(json.dumps(summarize(json.loads(args.key.read_text()), json.loads(args.adjudicated.read_text())), indent=2))
