"""Retrieve bounded PrimeKG neighborhoods and pack separate graph evidence."""

import json
import math
import re
import sqlite3
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from time import monotonic

from app.registry import SPECIALIST_REGISTRY

from .clinical_retrieval import REVISION, rank_evidence
from .expansion import CANDIDATE_VERSION
from .linking import EXCLUDED_SEEDS, RULE_VERSION, link
from .store import GraphError, GraphStore

CLINICAL_VERSIONS = {CANDIDATE_VERSION, "2.1-medagentx-clinical-v2"}
CLINICAL_NODES = ("disease", "effect/phenotype", "drug", "anatomy")
CLINICAL_RELATIONS = ("disease_phenotype_positive", "disease_phenotype_negative", "disease_disease",
                      "indication", "contraindication", "off-label use")
ROLE_RELATIONS = {
    "Pulmonology": ("anatomy_anatomy", "anatomy_protein_present"),
    "Cardiology": ("anatomy_anatomy", "anatomy_protein_present", "drug_effect"),
    "Neurology": ("disease_protein", "drug_effect"),
    "Gastroenterology": ("anatomy_anatomy", "anatomy_protein_present", "drug_effect"),
    "GeneralMedicine": ("drug_effect", "drug_drug", "disease_protein", "pathway_protein"),
}
NODE_FIELDS_FOR_CONTEXT = ("native_id", "type", "name", "namespace")


@dataclass(frozen=True)
class GraphConfig:
    artifact_path: Path
    max_depth: int = 1
    max_nodes: int = 20
    max_edges: int = 10
    max_seeds: int = 5
    context_bytes: int = 1800
    timeout_seconds: float = 5.0
    direction: str = "both"
    relations: tuple[str, ...] = ()
    seed_types: tuple[str, ...] = CLINICAL_NODES
    phrase_words: int = 6
    aliases: bool = True
    synonyms: bool = True
    clinical_ranking: bool = False

    def __post_init__(self):
        for value, low, high in (
            (self.max_depth, 1, 3), (self.max_nodes, 2, 64), (self.max_edges, 1, 32),
            (self.max_seeds, 1, 12), (self.context_bytes, 2, 16_384), (self.phrase_words, 1, 8),
        ):
            if type(value) is not int or not low <= value <= high:
                raise ValueError("Invalid graph limit.")
        if self.direction not in {"in", "out", "both"} or self.max_seeds > self.max_nodes:
            raise ValueError("Invalid graph direction or seed limit.")
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 60:
            raise ValueError("Invalid graph timeout.")
        for labels in (self.relations, self.seed_types):
            if len(labels) > 30 or any(not re.fullmatch(r"[a-z][a-z0-9_ /-]{0,63}", label) for label in labels):
                raise ValueError("Invalid graph filter.")
        if not self.seed_types or type(self.aliases) is not bool or type(self.synonyms) is not bool or type(self.clinical_ranking) is not bool:
            raise ValueError("Invalid entity linking configuration.")


@dataclass(frozen=True)
class GraphContext:
    status: str
    payload: str = "[]"
    edges: tuple[dict, ...] = ()
    reason: str | None = None


def bounded_neighborhood(store, seeds, config, relations, check_deadline):
    visited = set(seeds)
    frontier = deque((seed, 0) for seed in seeds)
    edges = {}
    while frontier and len(edges) < config.max_edges:
        check_deadline()
        node, depth = frontier.popleft()
        if depth >= config.max_depth:
            continue
        for edge in store.neighbors(node, relations, config.direction, config.max_edges * 3):
            check_deadline()
            identifier = edge["evidence_id"]
            if identifier in edges:
                continue
            source, target = edge["source_node"]["key"], edge["target_node"]["key"]
            neighbor = target if source == node else source
            if neighbor not in visited:
                if len(visited) >= config.max_nodes:
                    continue
                visited.add(neighbor)
                frontier.append((neighbor, depth + 1))
            edges[identifier] = {**edge, "hop": depth + 1}
            if len(edges) == config.max_edges:
                break
    return list(edges.values()), len(visited)


def pack_graph(edges, limit, dataset):
    entries = []
    included = []
    used = 2
    for edge in edges:
        item = {
            "evidence_id": edge["evidence_id"], "relation": edge["relation"],
            "display_relation": edge["display_relation"], "dataset": dataset,
            **{side: {key: edge[side][key] for key in NODE_FIELDS_FOR_CONTEXT}
               for side in ("source_node", "target_node")},
        }
        entry = json.dumps(item, ensure_ascii=True, separators=(",", ":"))
        cost = len(entry.encode()) + bool(entries)
        if used + cost <= limit:
            entries.append(entry)
            included.append(edge)
            used += cost
    if not included:
        return GraphContext("insufficient", reason="graph_context_limit" if edges else "graph_no_eligible_edges")
    return GraphContext("available", "[" + ",".join(entries) + "]", tuple(included))


class GraphSession:
    def __init__(self, config: GraphConfig):
        self.config = config
        self.store = None
        self.load_error = None
        self.stages = {}

    def get_store(self):
        if self.load_error:
            raise GraphError(self.load_error)
        if self.store is None:
            try:
                self.store = GraphStore(self.config.artifact_path)
            except GraphError as exc:
                self.load_error = str(exc)
                raise
        return self.store

    def close(self):
        if self.store is not None:
            self.store.close()

    def retrieve(self, case, tasks, role, *, clock=monotonic, run_deadline=math.inf):
        if role not in SPECIALIST_REGISTRY:
            raise ValueError("Use a canonical specialist identifier.")
        start = clock()
        deadline = min(run_deadline, start + self.config.timeout_seconds)
        mentions, resolved, seeds, candidates = [], [], [], []
        visited_count = 0
        ranked, disambiguated = False, {}
        relations = self.config.relations or (*CLINICAL_RELATIONS, *ROLE_RELATIONS[role])

        def check_deadline():
            if clock() >= deadline:
                raise GraphError("graph_timeout")

        try:
            check_deadline()
            store = self.get_store()
            check_deadline()
            ranked = self.config.clinical_ranking or store.manifest["dataset"]["version"] in CLINICAL_VERSIONS
            mentions = link(store, case, tasks, self.config.seed_types, phrase_words=self.config.phrase_words,
                            aliases=self.config.aliases, synonyms=self.config.synonyms, scoped=ranked)
            if ranked:
                candidates, visited_count, seeds, node_map, disambiguated = rank_evidence(
                    store, mentions, self.config, relations, role, check_deadline)
                resolved = list(node_map.values())
                result = (pack_graph(candidates, self.config.context_bytes, store.manifest["dataset"])
                          if candidates else GraphContext("insufficient", reason=(
                              "graph_no_relevant_clinical_edges" if seeds else "graph_no_unambiguous_seeds")))
            else:
                resolved = store.resolutions(key for mention in mentions for key in mention.node_ids)
                check_deadline()
                eligible = [mention for mention in mentions if not mention.ambiguous and mention.status not in EXCLUDED_SEEDS]
                # Favor entities from assigned tasks, then directly reported observations.
                eligible.sort(key=lambda mention: (mention.origin != "task", mention.status != "reported_present"))
                seeds = list(dict.fromkeys(mention.node_ids[0] for mention in eligible))[:self.config.max_seeds]
                if seeds:
                    candidates, visited_count = bounded_neighborhood(store, seeds, self.config, relations, check_deadline)
                    result = pack_graph(candidates, self.config.context_bytes, store.manifest["dataset"])
                else:
                    result = GraphContext("insufficient", reason="graph_no_unambiguous_seeds")
            check_deadline()
        except (GraphError, sqlite3.Error) as exc:
            result = GraphContext("unavailable", reason=str(exc) if isinstance(exc, GraphError) else "graph_lookup_failed")
        stage = {
            "status": result.status, "reason": result.reason, "latency_seconds": clock() - start,
            "context_bytes": len(result.payload.encode()), "eligible_relations": sorted(set(relations)),
            "mentions": [mention.metadata() for mention in mentions],
            "matched_entities": resolved,
            "ambiguous_mentions": sum(mention.ambiguous for mention in mentions),
            "seed_node_ids": seeds, "visited_nodes": visited_count,
            "candidate_evidence_ids": [edge["evidence_id"] for edge in candidates] if result.status != "unavailable" else [],
            "retrieved_evidence_ids": [edge["evidence_id"] for edge in result.edges],
            "traversal_depth": max((edge["hop"] for edge in candidates), default=0),
            "sources": list(result.edges), "citation_status": "no_assessment",
        }
        if ranked:
            stage.update(retrieval_revision=REVISION, disambiguated_nodes=list(disambiguated.values()))
        self.stages[role] = stage
        return result

    def metadata(self):
        config = asdict(self.config)
        config.pop("artifact_path")
        if not config["clinical_ranking"]:
            config.pop("clinical_ranking")
        ranked = self.config.clinical_ranking or (
            self.store is not None and self.store.manifest["dataset"]["version"] in CLINICAL_VERSIONS
        )
        return {
            "settings": config, "linking_revision": RULE_VERSION, "sqlite_runtime_version": sqlite3.sqlite_version,
            **({"ranking_revision": REVISION} if ranked else {}),
            "provenance": self.store.manifest if self.store else None, "specialists": self.stages,
        }
