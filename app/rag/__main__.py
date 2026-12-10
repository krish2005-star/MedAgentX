"""Build an index or inspect evidence without invoking a language model."""

import json
from argparse import ArgumentParser
from pathlib import Path

from app.registry import SPECIALIST_REGISTRY

from .context import RetrievalConfig, RetrievalSession
from .corpus import DEFAULT_CORPUS, load_corpus
from .index import MODES, EvidenceIndex, IndexConfig


def main() -> int:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--chunk-words", type=int, default=85)
    parser.add_argument("--overlap-words", type=int, default=12)
    parser.add_argument("--dimensions", type=int, default=8)
    commands = parser.add_subparsers(dest="action", required=True)
    build = commands.add_parser("build")
    build.add_argument("--index", type=Path, required=True)
    lookup = commands.add_parser("retrieve")
    lookup.add_argument("--index", type=Path)
    lookup.add_argument("--mode", choices=MODES, default="hybrid")
    lookup.add_argument("--top-k", type=int, default=4)
    lookup.add_argument("--context-bytes", type=int, default=1800)
    lookup.add_argument("--retrieval-timeout", type=float, default=RetrievalConfig.timeout_seconds)
    lookup.add_argument("--role", choices=SPECIALIST_REGISTRY, required=True)
    lookup.add_argument("--query", required=True, help="Use synthetic or de-identified text.")
    arguments = parser.parse_args()

    try:
        index_config = IndexConfig(arguments.chunk_words, arguments.overlap_words, arguments.dimensions)
        if arguments.action == "build":
            index = EvidenceIndex.build(load_corpus(arguments.corpus), index_config)
            index.save(arguments.index)
            print(json.dumps({
                "documents": len(index.corpus.sources), "chunks": len(index.chunks),
                "index_artifact_sha256": index.artifact_sha256, **index.provenance(),
            }, indent=2))
            return 0
        session = RetrievalSession(RetrievalConfig(
            mode=arguments.mode, corpus_path=arguments.corpus, index_path=arguments.index,
            index_config=index_config, top_k=arguments.top_k, context_bytes=arguments.context_bytes,
            timeout_seconds=arguments.retrieval_timeout,
        ))
    except ValueError as exc:
        parser.error(str(exc))

    evidence = session.retrieve(arguments.query, [], arguments.role)
    print(json.dumps({**session.metadata(), "context": json.loads(evidence.payload)}, indent=2))
    return int(evidence.status == "unavailable")


if __name__ == "__main__":
    raise SystemExit(main())
