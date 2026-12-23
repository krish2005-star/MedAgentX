"""Evaluate author-calibrated retrieval gates against matched safety probes."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import monotonic

from app.rag.bge import DenseConfig, DenseIndex
from app.rag.persistent import PersistentTextIndex
from app.rag.relevance import RelevancePolicy
from evaluation.bge_comparison import evaluate
from evaluation.knowledge_audit import latency


def paired_difference(baseline, candidate, queries):
    differences = {}
    for left, right, query in zip(baseline, candidate, queries, strict=True):
        if left["ndcg_at_k"] is not None and right["ndcg_at_k"] is not None:
            differences.setdefault(query["family"], []).append(right["ndcg_at_k"] - left["ndcg_at_k"])
    families = [mean(group) for group in differences.values()]
    if not families:
        return None
    rng = Random(1205)
    values = sorted(mean(rng.choices(families, k=len(families))) for _ in range(2000))
    return {"family_count": len(families), "mean_delta": mean(families), "bootstrap_95": [values[50], values[1949]]}


def compare(text, config, judgment_path):
    probes = json.loads(judgment_path.read_text())
    with_index = DenseIndex(PersistentTextIndex(text), config)
    result = {}
    try:
        for split, queries in probes["splits"].items():
            vectors, times = [], []
            for query in queries:
                start = monotonic()
                vector, _, _ = with_index.worker.encode([query["query"]], True)
                times.append(monotonic()-start)
                vectors.append(vector[0])
            modes = {}
            for name, mode, policy in (
                ("bm25", "text", None), ("dense", "bge_dense", None), ("hybrid", "bge_hybrid", None),
                ("dense_floor_58", "bge_hybrid", RelevancePolicy(matched_minimum=.58, lexical_only_terms=8)),
                ("filtered_55", "bge_hybrid", RelevancePolicy(.55)),
                ("filtered_58", "bge_hybrid", RelevancePolicy()),
                ("filtered_62", "bge_hybrid", RelevancePolicy(.62)),
            ):
                with_index.config = replace(config, relevance=policy)
                run = evaluate(with_index, queries=queries, mode=mode, embeddings=vectors)
                run["provenance"] = with_index.provenance()
                if "hybrid" in modes:
                    run["ndcg_delta_from_hybrid"] = paired_difference(modes["hybrid"]["rows"], run["rows"], queries)
                modes[name] = run
            result[split] = {"encoding_latency": latency(times), "modes": modes}
        return result
    finally:
        with_index.close()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("text", "python", "model", "index", "judgments"):
        cli.add_argument(item, type=Path)
    args = cli.parse_args()
    print(json.dumps(compare(args.text, DenseConfig(args.python, args.model, args.index), args.judgments), indent=2))


if __name__ == "__main__":
    main()
