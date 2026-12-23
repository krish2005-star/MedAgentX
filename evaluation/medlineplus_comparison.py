"""Compare frozen lexical and latent retrieval paths on development judgments."""
import argparse
from collections import Counter
import json
from pathlib import Path
import resource
from time import monotonic

from app.rag.context import build_context
from app.rag.corpus import Corpus, RetrievalError, Source, digest, load_corpus
from app.rag.index import EvidenceIndex
from app.rag.persistent import PersistentTextIndex, build, checked_document
from evaluation.knowledge_audit import latency, means, ranking
from evaluation.text_expansion import evaluate

METRICS = ("precision_at_k", "recall_at_k", "hit_at_k", "reciprocal_rank_at_k", "ndcg_at_k", "judgment_coverage")


def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def in_memory(paths):
    docs = [checked_document(json.loads(line)) for path in paths for line in path.read_text().splitlines()]
    sources, sections = [], []
    for doc in docs:
        fingerprint = digest(" ".join(p for _, group in doc["sections"] for p in group))
        source = Source(doc["id"], doc["title"], doc["publisher"], doc["url"], doc["rights"],
                        doc["accessed_on"], fingerprint)
        sources.append(source)
        sections.extend((source, heading, " ".join(group), tuple(doc["specialties"]))
                        for heading, group in doc["sections"])
    return Corpus("local-comparison", digest(docs), tuple(sources), tuple(sections))


def scores(index, mode, judgments, k=4):
    rows, elapsed = [], []
    expected = {item.document_id: item.document_sha256 for item in index.corpus.sources}
    citations = Counter()
    for sample in judgments["queries"]:
        start = monotonic()
        hits = build_context(index.retrieve(sample["query"], sample["specialist"], mode, k), 1800).hits
        elapsed.append(monotonic()-start)
        docs = list(dict.fromkeys(hit.chunk.source.document_id for hit in hits))
        for hit in hits:
            ref = hit.chunk.reference()
            citations["total"] += 1
            citations["valid"] += ref["document_sha256"] == expected[ref["document_id"]] and ref["url"].startswith("https://")
        rows.append({"id": sample["id"], "documents": docs, **ranking(docs, sample["document_grades"], k)})
    return {"aggregate": means(rows, METRICS), "latency": latency(elapsed), "citations": citations, "queries": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("judgments", type=Path)
    parser.add_argument("v1", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("notes", type=Path)
    parser.add_argument("release", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    judgments = json.loads(args.judgments.read_text())
    if judgments.get("purpose") != "development_retrieval":
        raise ValueError("Use author-labeled development queries only.")
    versions = {"v1": [args.v1], "v2": [args.v2], "v3": [args.v2, args.notes],
                "v4": [args.v2, args.notes, args.release]}
    result = {}
    for version, paths in versions.items():
        artifact = args.destination / f"{version}.sqlite"
        started = monotonic()
        manifest = build(paths, artifact, version)
        elapsed = monotonic()-started
        index = PersistentTextIndex(artifact)
        lexical = evaluate(index, judgments)
        expected = {}
        with index.connect() as db:
            expected.update(db.execute("SELECT id, fingerprint FROM documents"))
        counts = Counter()
        for row in judgments["queries"]:
            hits = build_context(index.retrieve(row["query"], row["specialist"], "text", 4), 1800).hits
            for hit in hits:
                ref = hit.chunk.reference()
                counts["total"] += 1
                counts["valid"] += ref["document_sha256"] == expected[ref["document_id"]] and ref["url"].startswith("https://")
        result[version] = {"fts5": {**lexical, "citations": counts, "build_wall_seconds": elapsed},
                           "persistent_bytes": manifest["artifact_bytes"], "legacy": {}}
        legacy = result[version]["legacy"]
        corpus = load_corpus() if version == "v1" else in_memory(paths)
        sections = len(corpus.sections)
        started = monotonic()
        try:
            engine = EvidenceIndex.build(corpus)
        except RetrievalError as error:
            legacy.update(status="blocked", reason=error.reason, sections=sections)
        else:
            artifact = args.destination / f"{version}-legacy.json"
            engine.save(artifact)
            legacy.update(status="complete", sections=sections, chunks=len(engine.chunks),
                          build_and_save_wall_seconds=monotonic()-started, artifact_bytes=artifact.stat().st_size,
                          **{mode: scores(engine, mode, judgments) for mode in ("sparse", "dense", "hybrid")})
        result[version]["process_peak_rss_kib_so_far"] = memory()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
