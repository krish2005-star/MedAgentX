"""Score local retrieval with explicitly supplied relevance judgments."""

import json
import math
from argparse import ArgumentParser
from pathlib import Path

from app.rag.context import RetrievalConfig, RetrievalSession
from app.rag.corpus import DEFAULT_CORPUS, RetrievalError, digest, read_json
from app.rag.index import MODES, IndexConfig
from app.registry import SPECIALIST_REGISTRY


def score_ranking(ranked_ids: list[str], grades: dict[str, int], k: int) -> dict:
    if type(k) is not int or k < 1 or not grades:
        raise ValueError("Positive k and explicit relevance judgments are required.")
    if any(type(grade) is not int or grade not in (0, 1, 2) for grade in grades.values()):
        raise ValueError("Relevance grades must be integers from 0 to 2.")
    ranked = list(dict.fromkeys(ranked_ids))[:k]
    actual = [grades.get(identifier, 0) for identifier in ranked]
    relevant = sum(grade > 0 for grade in grades.values())
    retrieved = sum(grade > 0 for grade in actual)

    def dcg(values):
        return sum((2**grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(values, 1))

    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    first_relevant = next((rank for rank, grade in enumerate(actual, 1) if grade > 0), None)
    return {
        "precision_at_k": retrieved / k,
        "recall_at_k": retrieved / relevant if relevant else None,
        "reciprocal_rank_at_k": 1 / first_relevant if first_relevant else 0.0,
        "ndcg_at_k": dcg(actual) / ideal if ideal else None,
        "judgment_coverage": sum(identifier in grades for identifier in ranked) / len(ranked) if ranked else None,
    }


def citation_validity(cited_ids: list[str], context_ids: list[str]) -> float | None:
    cited = set(cited_ids)
    return len(cited.intersection(context_ids)) / len(cited) if cited else None


def evaluate(session: RetrievalSession, judgments: dict) -> dict:
    items = judgments["queries"]
    label = judgments["label"]
    if not isinstance(label, str) or not label.strip() or not isinstance(items, list) or not items:
        raise ValueError("Judgments need a label and a nonempty query list.")
    eligible_ids = {role: set() for role in SPECIALIST_REGISTRY}
    for chunk in session.get_index().chunks:
        for role in chunk.specialties:
            eligible_ids[role].add(chunk.evidence_id)
    results = []
    seen = set()
    for item in items:
        role = item["specialist"]
        query_id = item["id"]
        if not isinstance(query_id, str) or not query_id or query_id in seen:
            raise ValueError("Query identifiers must be unique strings.")
        seen.add(query_id)
        if role not in SPECIALIST_REGISTRY:
            raise ValueError("Unknown specialist in judgments.")
        grades = item["grades"]
        if not isinstance(grades, dict) or not grades.keys() <= eligible_ids[role]:
            raise ValueError("Judgments contain unknown or ineligible chunk identifiers.")
        query = item["query"]
        tasks = item.get("tasks", [])
        cited_ids = item.get("cited_ids", [])
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Queries must be nonempty strings.")
        for values in (tasks, cited_ids):
            if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
                raise ValueError("Tasks and cited identifiers must be lists of strings.")
        evidence = session.retrieve(query, tasks, role)
        if evidence.status == "unavailable":
            raise RetrievalError(evidence.reason)
        identifiers = [hit.chunk.evidence_id for hit in evidence.hits]
        stage = {
            "id": query_id,
            "status": evidence.status,
            "retrieved_evidence_ids": identifiers,
            "latency_seconds": evidence.latency_seconds,
            **score_ranking(identifiers, grades, session.config.top_k),
        }
        if "cited_ids" in item:
            stage["citation_validity"] = citation_validity(cited_ids, identifiers)
        results.append(stage)

    means = {}
    for key in ("precision_at_k", "recall_at_k", "reciprocal_rank_at_k", "ndcg_at_k",
                "judgment_coverage", "latency_seconds", "citation_validity"):
        values = [row[key] for row in results if row.get(key) is not None]
        means[key] = {"mean": sum(values) / len(values) if values else None, "count": len(values)}
    means["mrr_at_k"] = means.pop("reciprocal_rank_at_k")
    return {
        "judgment_label": label,
        "judgment_sha256": digest(judgments),
        "retrieval": {key: value for key, value in session.metadata().items() if key != "specialists"},
        "queries": results,
        "aggregate": means,
    }


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("judgments", type=Path)
    parser.add_argument("--mode", choices=MODES, default="hybrid")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--context-bytes", type=int, default=1800)
    parser.add_argument("--retrieval-timeout", type=float, default=RetrievalConfig.timeout_seconds)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--chunk-words", type=int, default=85)
    parser.add_argument("--overlap-words", type=int, default=12)
    parser.add_argument("--dimensions", type=int, default=8)
    args = parser.parse_args()
    try:
        settings = RetrievalConfig(
            mode=args.mode, top_k=args.top_k, context_bytes=args.context_bytes,
            timeout_seconds=args.retrieval_timeout,
            corpus_path=args.corpus, index_path=args.index,
            index_config=IndexConfig(args.chunk_words, args.overlap_words, args.dimensions),
        )
        result = evaluate(RetrievalSession(settings), read_json(args.judgments, 2_000_000))
    except RetrievalError as exc:
        parser.error(exc.reason)
    except (KeyError, ValueError, OSError, TypeError, RecursionError):
        parser.error("Invalid evaluation input or configuration.")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
