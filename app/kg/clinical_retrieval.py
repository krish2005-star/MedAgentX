"""Bounded evidence ranking for opt-in clinical PrimeKG artifacts."""

from collections import defaultdict
from itertools import chain

from .linking import EXCLUDED_SEEDS

REVISION = "clinical-evidence-ranking-v1"
POSITIVE = "disease_phenotype_positive"
DRUG_RELATIONS = {"indication", "contraindication", "off-label use"}
ROLE_PRIORITIES = {
    "Cardiology": ("contraindication", "indication", POSITIVE, "disease_phenotype_negative"),
    "Neurology": (POSITIVE, "disease_phenotype_negative", "contraindication", "indication"),
    "Pulmonology": (POSITIVE, "disease_phenotype_negative", "contraindication", "indication"),
    "Gastroenterology": (POSITIVE, "disease_phenotype_negative", "contraindication", "indication"),
    "GeneralMedicine": ("contraindication", POSITIVE, "indication", "disease_phenotype_negative"),
}


def direct_support(store, candidate, other, relations):
    placeholders = ", ".join("?" for _ in relations)
    return store.db.execute(f"""
        SELECT 1 FROM edges
        WHERE relation IN ({placeholders}) AND
              ((source=? AND target=?) OR (source=? AND target=?))
        LIMIT 1
    """, (*relations, candidate, other, other, candidate)).fetchone() is not None


def rank_evidence(store, mentions, config, relations, role, check_deadline):
    keys = {key for mention in mentions for key in mention.node_ids}
    resolved = {node["key"]: node for node in store.resolutions(keys)}
    denied = {key for mention in mentions if mention.origin == "case" and mention.status in EXCLUDED_SEEDS
              for key in mention.node_ids}
    observations = {
        mention.node_ids[0] for mention in mentions if not mention.ambiguous and mention.origin == "case"
        and mention.status in ("reported_present", "uncertain") and mention.node_ids[0] not in denied
    }
    terms = {key for key in observations if resolved.get(key, {}).get("type") == "effect/phenotype"}
    diseases = {key for key in observations if resolved.get(key, {}).get("type") == "disease"}
    priorities = ROLE_PRIORITIES[role]
    disambiguated = {}
    # The linker retains a bounded candidate list. Only resolve ambiguous mentions
    # when the store returned the complete set and one disease has corroboration.
    for mention in mentions:
        if (not mention.ambiguous or mention.truncated or mention.origin != "case"
                or mention.status not in ("reported_present", "uncertain")):
            continue
        check_deadline()
        compatible = [
            key for key in mention.node_ids if key not in denied and resolved.get(key, {}).get("type") == "disease"
            and sum(direct_support(store, key, term, (POSITIVE,)) for term in sorted(terms)[:config.max_seeds]) >= 2
        ]
        if len(compatible) == 1:
            observations.add(compatible[0])
            diseases.add(compatible[0])
            disambiguated[mention.node_ids] = compatible[0]

    eligible = [mention for mention in mentions if mention.status not in EXCLUDED_SEEDS
                and (not mention.ambiguous or mention.node_ids in disambiguated)]
    eligible.sort(key=lambda mention: (mention.origin != "case", mention.status != "reported_present",
                                       mention.method != "exact"))
    seeds = list(dict.fromkeys(disambiguated.get(item.node_ids, item.node_ids[0]) for item in eligible
                               if not item.ambiguous or item.node_ids in disambiguated))
    seeds = [key for key in seeds if key not in denied][:config.max_seeds]
    visited, frontier, edges, seen = set(seeds), seeds, [], set()
    admitted_types = {"disease", "drug", "effect/phenotype", "anatomy"}
    for depth in range(1, config.max_depth + 1):
        direct = defaultdict(list)
        for node in frontier:
            check_deadline()
            for relation in relations:
                if relation not in priorities and relation not in {"disease_disease", "off-label use",
                                                                    "disease_anatomy", "anatomy_disease"}:
                    continue
                # Balance relation classes before ranking and limit expansion from each seed.
                prioritized = tuple(sorted(observations - {node})[:config.max_seeds])
                linked = store.neighbors(node, (relation,), config.direction, config.max_edges,
                                         target_nodes=prioritized) if prioritized else ()
                bucket = store.neighbors(node, (relation,), config.direction, min(config.max_edges, 8))
                for edge in chain(linked, bucket):
                    left, right = edge["source_node"], edge["target_node"]
                    if {left["key"], right["key"]} & denied or not {left["type"], right["type"]} <= admitted_types:
                        continue
                    pair = (relation, *sorted((left["key"], right["key"])))
                    other = right if left["key"] == node else left
                    if relation in DRUG_RELATIONS:
                        # Require both named endpoints so disease-only queries do not
                        # produce speculative drug suggestions.
                        if {left["type"], right["type"]} != {"drug", "disease"} or not (
                            {left["key"], right["key"]} <= observations
                        ):
                            continue
                        orientation = int(left["type"] != "drug")
                    else:
                        orientation = int(right["type"] == "disease")
                    if relation == POSITIVE and {"disease", "effect/phenotype"} == {left["type"], right["type"]}:
                        disease = left["key"] if left["type"] == "disease" else right["key"]
                        supported = disease in diseases or sum(
                            direct_support(store, disease, term, (POSITIVE,)) for term in sorted(terms)[:config.max_seeds]
                        ) >= 2
                        if not supported:
                            continue
                    rank = (node not in observations, other["key"] not in observations,
                            priorities.index(relation) if relation in priorities else len(priorities),
                            orientation, edge["evidence_id"])
                    direct[pair].append((rank, other["key"], edge))
        neighbors = []
        for pair, values in sorted(direct.items(), key=lambda item: min(item[1], key=lambda value: value[0])[0]):
            check_deadline()
            if len(edges) == config.max_edges:
                break
            _, other, edge = min(values, key=lambda value: value[0])
            if pair in seen or other not in visited and len(visited) >= config.max_nodes:
                continue
            seen.add(pair)
            edges.append({**edge, "hop": depth})
            if other not in visited:
                visited.add(other)
                # Do not expand a descriptive phenotype or drug into a new disease branch.
                if edge["relation"] == "disease_disease":
                    neighbors.append(other)
        if not neighbors or len(edges) >= config.max_edges:
            break
        frontier = neighbors
    return edges, len(visited), seeds, resolved, disambiguated
