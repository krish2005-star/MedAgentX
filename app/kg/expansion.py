"""Audit the verified official PrimeKG CSV and build an opt-in clinical subset."""

import csv
import hashlib
import json
import re
from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path

from .store import COLUMNS, Dataset, _node, build_graph, file_hash, normalize

CANDIDATE_VERSION = "2.1-medagentx-clinical-v1"
EXPECTED_BYTES = 981_751_236
EXPECTED_MD5 = "aac8191d4fbc5bf09cdf8c3c78b4e75f"
SOURCE = "https://dataverse.harvard.edu/api/access/datafile/6180620"
RELATIONS = {"disease_phenotype_positive", "disease_phenotype_negative", "disease_disease",
             "indication", "contraindication", "off-label use", "anatomy_disease", "disease_anatomy"}
ANCHORS = {
    "Cardiology": ("myocardial infarction", "coronary artery disease", "angina", "heart failure",
                   "atrial fibrillation", "cardiomyopathy", "hypertension"),
    "Neurology": ("ischemic stroke", "cerebral infarction", "transient ischemic attack", "migraine",
                  "epilepsy", "parkinson disease", "multiple sclerosis"),
    "Pulmonology": ("asthma", "chronic obstructive pulmonary disease", "pulmonary embolism",
                    "interstitial lung disease", "pulmonary hypertension", "sleep apnea", "bronchiectasis"),
    "Gastroenterology": ("peptic ulcer", "gastroesophageal reflux disease", "crohn disease",
                         "ulcerative colitis", "gallstone", "cirrhosis", "irritable bowel syndrome"),
    "GeneralMedicine": ("anemia", "type 2 diabetes mellitus", "hypoglycemia", "chronic kidney disease",
                        "hypothyroidism", "hyperthyroidism", "iron deficiency"),
}
# An alias is admitted only if its exact canonical target is unique in the subset.
ALIASES = {
    "Dyspnea": ("shortness of breath", "breathlessness"),
    "Myocardial infarction": ("heart attack", "MI"),
    "Chronic obstructive pulmonary disease": ("COPD",),
    "Atrial fibrillation": ("AFib",),
    "Gastroesophageal reflux disease": ("GERD",),
    "Transient ischemic attack": ("TIA",),
    "Pulmonary embolism": ("PE",),
}
MISSING = {"", "nan", "na", "null", "none"}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Unexpected PrimeKG CSV header.")
        yield from reader


@lru_cache(maxsize=300_000)
def endpoint(values):
    data = dict(zip(COLUMNS[2:7], values, strict=True))
    return _node(data, "x")


def parse(row):
    if None in row or any(row[column] is None for column in COLUMNS):
        raise ValueError("Invalid row width.")
    relation, display = row["relation"].strip(), row["display_relation"].strip()
    if not re.fullmatch(r"[a-z][a-z0-9_ -]{0,63}", relation) or not 0 < len(display) <= 200 or not display.isprintable():
        raise ValueError("Invalid relation.")
    return relation, display, endpoint(tuple(row[key] for key in COLUMNS[2:7])), endpoint(tuple(row[key] for key in COLUMNS[7:12]))


def audit(path):
    nodes = {}
    indexes = {}
    raw_nodes, raw_indexes = set(), set()
    raw_types, raw_namespaces, raw_relations = Counter(), Counter(), Counter()
    invalid_pairs = defaultdict(Counter)
    counts = Counter()
    missing = Counter()
    invalid = Counter()
    named_terms = Counter()
    pairs = defaultdict(dict)
    endpoint_pairs = defaultdict(Counter)
    for row in rows(path):
        counts["rows"] += 1
        missing.update(key for key in COLUMNS if row[key] is None or row[key].strip().casefold() in MISSING)
        if None not in row and all(row[key] is not None for key in COLUMNS):
            raw_relations[row["relation"]] += 1
            for side in ("x", "y"):
                raw_indexes.add(row[f"{side}_index"])
                identity = tuple(row[f"{side}_{key}"] for key in ("type", "source", "id"))
                if identity not in raw_nodes:
                    raw_nodes.add(identity)
                    raw_types[identity[0]] += 1
                    raw_namespaces[identity[1]] += 1
        try:
            relation, display, left, right = parse(row)
        except ValueError as exc:
            invalid[str(exc)] += 1
            if None not in row and all(isinstance(row[key], str) and row[key].isascii() and row[key].isdecimal()
                                       for key in ("x_index", "y_index")):
                invalid_pairs[row["relation"]][tuple(sorted((int(row["x_index"]), int(row["y_index"]))))] += 1
            continue
        counts["valid_rows"] += 1
        for node in (left, right):
            if node[0] not in nodes:
                nodes[node[0]] = node
                indexes.setdefault(node[-1], node[0])
            else:
                if nodes[node[0]][-1] != node[-1]:
                    counts["identity_index_conflict_occurrences"] += 1
            if indexes.setdefault(node[-1], node[0]) != node[0]:
                counts["index_identity_conflict_occurrences"] += 1
        # PrimeKG source indices are independently audited for conflicts before using
        # them for direction counts. Entity counts use type, namespace and native ID.
        x, y = int(left[-1]), int(right[-1])
        if max(x, y) >= 2**32:
            raise ValueError("PrimeKG index exceeds audited range.")
        key = (min(x, y) << 32) | max(x, y)
        direction = 4 if x == y else 1 if x < y else 2
        directions = pairs[relation, display]
        old = directions.get(key, 0)
        counts["duplicate_directed_rows_by_index"] += bool(old & direction)
        directions[key] = old | direction
        endpoint_pairs[relation][f"{left[2]} → {right[2]}"] += 1
    node_types = Counter(node[2] for node in nodes.values())
    namespaces = Counter(node[4] for node in nodes.values())
    for node in nodes.values():
        named_terms[normalize(node[3])] += 1
    relations = defaultdict(Counter)
    for (relation, _display), directions in pairs.items():
        frequencies = Counter(directions.values())
        relations[relation].update({"unordered_records": len(directions), "reversed_pairs": frequencies[3],
                                    "one_way_pairs": frequencies[1] + frequencies[2], "self_links": frequencies[4]})
    return {"rows": dict(counts), "raw_unique_entities": len(raw_nodes), "raw_distinct_indexes": len(raw_indexes),
            "raw_node_types": dict(raw_types), "raw_node_namespaces": dict(raw_namespaces),
            "raw_relation_rows": dict(raw_relations),
            "invalid_rows_by_relation": {key: {"rows": sum(pairs.values()), "index_pairs": len(pairs)}
                                         for key, pairs in invalid_pairs.items()},
            "unique_entities": len(nodes), "distinct_indexes": len(indexes),
            "node_types": dict(node_types), "node_namespaces": dict(namespaces),
            "ambiguous_normalized_names": sum(count > 1 for count in named_terms.values()),
            "rows_by_relation_and_endpoint_types": {key: dict(value) for key, value in endpoint_pairs.items()},
            "directionality_by_relation_and_display": {key: dict(value) for key, value in relations.items()},
            "missing_fields": {key: missing[key] for key in COLUMNS}, "invalid_reasons": dict(invalid)}


def anchor_roles(name):
    text = " " + normalize(name) + " "
    return [role for role, terms in ANCHORS.items() if any(f" {term} " in text for term in terms)]


def build_subset(source, output, parent):
    csv_path, aliases_path = output / "clinical.csv", output / "clinical-aliases.json"
    graph_path = output / "clinical.sqlite"
    with csv_path.open("x", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, COLUMNS, lineterminator="\n")
        writer.writeheader()
        anchor_nodes = defaultdict(dict)
        role_relation_counts = defaultdict(Counter)
        terms = defaultdict(set)
        for row in rows(source):
            if row["relation"] not in RELATIONS:
                continue
            try:
                relation, _, left, right = parse(row)
            except ValueError:
                continue
            assigned = set()
            for node in (left, right):
                if node[2] == "disease":
                    for role in anchor_roles(node[3]):
                        anchor_nodes[role][node[0]] = node[3]
                        assigned.add(role)
            if not assigned:
                continue
            for role in assigned:
                role_relation_counts[role][relation] += 1
            for node in (left, right):
                terms[normalize(node[3])].add((node[1], node[2], node[4]))
            writer.writerow(row)
    aliases = []
    for target, synonyms in ALIASES.items():
        matches = terms[normalize(target)]
        if len(matches) == 1:
            native_id, kind, namespace = next(iter(matches))
            # Do not hide a distinct source name already using the abbreviation.
            aliases.extend({"type": kind, "namespace": namespace, "native_id": native_id,
                            "term": term, "kind": "synonym"} for term in synonyms if normalize(term) not in terms)
    with aliases_path.open("x", encoding="utf-8") as file:
        json.dump(aliases, file, indent=2)
    dataset = Dataset("PrimeKG clinical candidate", CANDIDATE_VERSION, SOURCE,
                      "CC0-1.0 deposit; preserve upstream names and terms; local research artifact", "actual")
    manifest = build_graph(csv_path, graph_path, dataset, aliases=aliases_path,
                           provenance={**parent, "version": "2.1", "doi": "10.7910/DVN/IXA7BM",
                                       "selection": "union of five specialty disease anchors and typed clinical edges"})
    return {"build": manifest, "dataset": asdict(dataset), "anchors_by_role": {
                role: sorted(set(values.values())) for role, values in anchor_nodes.items()
            }, "anchor_entity_counts": {role: len(nodes) for role, nodes in anchor_nodes.items()},
            "input_rows_by_role_and_relation": {role: dict(counts) for role, counts in role_relation_counts.items()}}


def verified(path):
    if path.stat().st_size != EXPECTED_BYTES:
        raise ValueError("PrimeKG byte count does not match the authorized file.")
    with path.open("rb") as file:
        md5 = hashlib.file_digest(file, "md5").hexdigest()
    if md5 != EXPECTED_MD5:
        raise ValueError("PrimeKG published checksum does not match.")
    return {"bytes": EXPECTED_BYTES, "md5": md5, "sha256": file_hash(path), "source": SOURCE}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("audit", "subset"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.operation == "subset" and args.output is None:
        parser.error("--output is required for the subset")
    parent = verified(args.source)
    report = audit(args.source) if args.operation == "audit" else build_subset(args.source, args.output, parent)
    print(json.dumps({"official_file": parent, **report}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
