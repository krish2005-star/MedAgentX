"""Build a local PrimeKG index or retrieve graph evidence without Gemini."""

import json
from argparse import ArgumentParser
from pathlib import Path

from app.registry import SPECIALIST_REGISTRY
from app.rag.corpus import read_json

from .context import GraphConfig, GraphSession
from .store import Dataset, GraphError


def add_retrieval_args(parser):
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--depth", type=int, default=GraphConfig.max_depth)
    parser.add_argument("--max-nodes", type=int, default=GraphConfig.max_nodes)
    parser.add_argument("--max-edges", type=int, default=GraphConfig.max_edges)
    parser.add_argument("--max-seeds", type=int, default=GraphConfig.max_seeds)
    parser.add_argument("--context-bytes", type=int, default=GraphConfig.context_bytes)
    parser.add_argument("--timeout", type=float, default=GraphConfig.timeout_seconds)
    parser.add_argument("--direction", choices=("both", "in", "out"), default="both")
    parser.add_argument("--relation", action="append", default=[])


def retrieval_config(args):
    return GraphConfig(
        args.artifact, max_depth=args.depth, max_nodes=args.max_nodes, max_edges=args.max_edges,
        max_seeds=args.max_seeds, context_bytes=args.context_bytes, timeout_seconds=args.timeout,
        direction=args.direction, relations=tuple(args.relation),
    )


def main():
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    build = subcommands.add_parser("build")
    build.add_argument("--csv", type=Path, required=True)
    build.add_argument("--artifact", type=Path, required=True)
    build.add_argument("--dataset", type=Path, required=True, help="JSON provenance manifest.")
    build.add_argument("--aliases", type=Path)
    build.add_argument("--relation", action="append", default=[])
    retrieve = subcommands.add_parser("retrieve")
    add_retrieval_args(retrieve)
    retrieve.add_argument("--role", choices=SPECIALIST_REGISTRY, required=True)
    retrieve.add_argument("--query", required=True, help="Use synthetic or de-identified case text.")
    retrieve.add_argument("--task", action="append", default=[])
    args = parser.parse_args()
    try:
        if args.command == "build":
            from .store import build_graph

            provenance = read_json(args.dataset, 262_144)
            dataset = Dataset(**provenance["dataset"])
            if "sha256" in provenance:
                from .store import file_hash

                if file_hash(args.csv) != provenance["sha256"]:
                    raise GraphError("graph_dataset_checksum_mismatch")
            result = build_graph(args.csv, args.artifact, dataset, aliases=args.aliases,
                                 relations=args.relation)
            print(json.dumps(result, indent=2))
            return 0
        session = GraphSession(retrieval_config(args))
        try:
            evidence = session.retrieve(args.query, args.task, args.role)
            print(json.dumps({**session.metadata(), "context": json.loads(evidence.payload)}, indent=2))
            return int(evidence.status == "unavailable")
        finally:
            session.close()
    except GraphError as exc:
        parser.error(str(exc))
    except (ValueError, OSError, KeyError, TypeError):
        parser.error("Invalid graph configuration or provenance manifest.")


if __name__ == "__main__":
    raise SystemExit(main())
