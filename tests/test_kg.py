import csv
import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from app.kg.context import GraphConfig, GraphSession
from app.kg.store import COLUMNS, Dataset, GraphError, GraphStore, build_graph, digest
from evaluation.graph import evaluate

DATASET = Dataset("Synthetic graph test fixture", "1", "https://example.org/test-graph", "Test fixture", "synthetic")
ACTUAL = Path(__file__).resolve().parents[1] / "data" / "graph"


def row(relation, subject, object_):
    return relation, "fixture relation", *subject, *object_


@pytest.fixture
def graph_paths(tmp_path):
    cough = ("1", "A1", "effect/phenotype", "Cough", "fixture")
    airway = ("2", "B2", "disease", "Fixture airway condition", "fixture")
    chest = ("3", "C3", "effect/phenotype", "Chest pain", "fixture")
    first_twin = ("4", "D4", "disease", "Fixture shared label", "fixture")
    second_twin = ("5", "E5", "disease", "Fixture shared label", "fixture")
    drug = ("6", "F6", "drug", "Fixture medicine", "fixture")
    occurrence = "disease_phenotype_positive"
    edges = [
        row(occurrence, airway, cough), row(occurrence, airway, chest),
        row(occurrence, first_twin, chest), row(occurrence, second_twin, chest),
        row("drug_effect", drug, cough), row(occurrence, cough, airway),
        row(occurrence, airway, cough), row(occurrence, airway, (*cough[:3], "", cough[-1])),
        row("?", airway, cough),
    ]
    source = tmp_path / "fixture.csv"
    with source.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(edges)
    aliases = tmp_path / "aliases.json"
    aliases.write_text(json.dumps([
        {"type": "effect/phenotype", "namespace": "fixture", "native_id": "A1", "term": "tussis", "kind": "alias"},
        {"type": "effect/phenotype", "namespace": "fixture", "native_id": "C3", "term": "thoracic pain", "kind": "synonym"},
    ]))
    return source, tmp_path / "fixture.sqlite", aliases


@pytest.fixture
def artifact(graph_paths):
    source, path, aliases = graph_paths
    build_graph(source, path, DATASET, aliases=aliases)
    return path


def test_ingestion_counts_invalid_duplicate_and_filtered_rows(graph_paths):
    source, path, aliases = graph_paths
    manifest = build_graph(source, path, DATASET, aliases=aliases, relations=["disease_phenotype_positive"])
    assert manifest["dataset"]["kind"] == "synthetic"
    assert manifest["input_rows"] == 9
    assert manifest["input_distinct_node_indexes"] == 6
    assert manifest["invalid_rows"] == 2
    assert manifest["filtered_rows"] == 1
    assert manifest["duplicate_edges"] == 1
    assert (manifest["node_count"], manifest["edge_count"]) == (5, 5)
    assert manifest["relation_types"] == ["disease_phenotype_positive"]
    with closing(GraphStore(path)) as store:
        assert store.manifest == manifest
        assert store.resolutions([digest(("effect/phenotype", "fixture", "A1"))])[0]["native_id"] == "A1"
    with pytest.raises(GraphError, match="graph_output_exists"):
        build_graph(source, path, DATASET)


@pytest.mark.parametrize("header", ["relation,x_id", "relation,relation," + ",".join(COLUMNS)])
def test_bad_csv_schema_rejected_and_no_partial_artifact(graph_paths, header):
    source, path, _ = graph_paths
    source.write_text(header + "\nx,1\n")
    with pytest.raises(GraphError, match="graph_schema_invalid"):
        build_graph(source, path, DATASET)
    assert not path.exists()


def test_graph_aliases_require_valid_target(graph_paths):
    source, path, aliases = graph_paths
    aliases.write_text('[{"type":"disease","namespace":"fixture","native_id":"unknown","term":"test","kind":"alias"}]')
    with pytest.raises(GraphError, match="graph_aliases_invalid"):
        build_graph(source, path, DATASET, aliases=aliases)


def test_round_trip_namespaces_direction_and_integrity(artifact):
    cough = digest(("effect/phenotype", "fixture", "A1"))
    relation = ("disease_phenotype_positive",)
    with closing(GraphStore(artifact)) as store:
        inbound = list(store.neighbors(cough, relation, "in", 10))
        outbound = list(store.neighbors(cough, relation, "out", 10))
        assert inbound[0]["target_node"]["key"] == cough
        assert outbound[0]["source_node"]["key"] == cough
        assert inbound[0]["evidence_id"] != outbound[0]["evidence_id"]
        assert inbound[0]["source_node"]["primekg_index"] == "2"
    with artifact.open("ab") as handle:
        handle.write(b"corrupt")
    with pytest.raises(GraphError, match="graph_integrity_failed"):
        GraphStore(artifact)


@pytest.mark.parametrize("text,label,method", [
    ("Patient reports cough.", "reported_present", "exact"),
    ("Patient denies cough.", "negated", "exact"),
    ("Possible cough.", "hypothetical", "exact"),
    ("History of cough.", "historical", "exact"),
    ("Father has cough.", "family_history", "exact"),
    ("Tussis.", "uncertain", "alias"),
    ("Thoracic pain.", "uncertain", "synonym"),
])
def test_link_status_and_match_method(artifact, text, label, method):
    config = GraphConfig(artifact)
    with closing(GraphSession(config)) as graph:
        result = graph.retrieve(text, [], "Pulmonology")
        stage = graph.stages["Pulmonology"]
        assert stage["mentions"][0]["status"] == label
        assert stage["mentions"][0]["method"] == method
        if label in ("negated", "historical", "family_history"):
            assert result.reason == "graph_no_unambiguous_seeds"
            assert not stage["seed_node_ids"]
        else:
            assert result.status == "available"


@pytest.mark.parametrize("query,ambiguity,options", [
    ("Undefined-synthetic-token", 0, {}),
    ("Fixture shared label", 1, {}),
    ("Fixture shared label", 0, {"seed_types": ("effect/phenotype",)}),
    ("tussis", 0, {"aliases": False}),
    ("thoracic pain", 0, {"synonyms": False}),
])
def test_unknown_ambiguous_or_disabled_links_yield_no_seed(artifact, query, ambiguity, options):
    with closing(GraphSession(GraphConfig(artifact, **options))) as graph:
        result = graph.retrieve(query, [], "Neurology")
        assert result.reason == "graph_no_unambiguous_seeds"
        assert graph.stages["Neurology"]["ambiguous_mentions"] == ambiguity


def test_specialist_task_priority_and_role_filters(artifact):
    with closing(GraphSession(GraphConfig(artifact, max_seeds=1, context_bytes=4500))) as graph:
        first = graph.retrieve("chest pain", ["Evaluate cough."], "Cardiology")
        second = graph.retrieve("chest pain", ["Evaluate cough."], "Pulmonology")
        wanted = digest(("effect/phenotype", "fixture", "A1"))
        assert graph.stages["Cardiology"]["seed_node_ids"] == [wanted]
        assert any(edge["relation"] == "drug_effect" for edge in first.edges)
        assert all(edge["relation"] != "drug_effect" for edge in second.edges)
        assert any(m["status"] == "task_hypothesis" for m in graph.stages["Cardiology"]["mentions"])


def test_bounded_multihop_cycle_and_deterministic_ranking(artifact):
    base = GraphConfig(artifact, max_depth=1, context_bytes=8000, relations=("disease_phenotype_positive",))
    with closing(GraphSession(base)) as graph:
        one = graph.retrieve("cough", [], "Pulmonology")
        assert all(edge["hop"] == 1 for edge in one.edges)
        assert not any(edge["target_node"]["name"] == "Chest pain" for edge in one.edges)
    multi = replace(base, max_depth=3, max_edges=5, max_nodes=4, max_seeds=1)
    with closing(GraphSession(multi)) as graph:
        result = graph.retrieve("cough", [], "Pulmonology")
        assert any(edge["hop"] == 2 and edge["target_node"]["name"] == "Chest pain" for edge in result.edges)
        assert 1 < len(result.edges) <= 5
        assert len({edge["evidence_id"] for edge in result.edges}) == len(result.edges)
        assert graph.stages["Pulmonology"]["visited_nodes"] <= 4
        assert graph.retrieve("cough", [], "Pulmonology") == result


@pytest.mark.parametrize("scenario,reason", [
    ("missing", "graph_missing"), ("bounds", "graph_context_limit"), ("timeout", "graph_timeout"),
    ("relation", "graph_no_eligible_edges"), ("corrupt", "graph_integrity_failed"),
])
def test_failure_and_context_limits_sanitized(artifact, scenario, reason, tmp_path):
    cfg = GraphConfig(artifact, timeout_seconds=1)
    if scenario == "missing":
        cfg = replace(cfg, artifact_path=tmp_path / "sensitive-path-marker")
    if scenario == "bounds":
        cfg = replace(cfg, context_bytes=2)
    if scenario == "relation":
        cfg = replace(cfg, relations=("not_in_fixture",))
    if scenario == "corrupt":
        artifact.with_suffix(".sqlite.sha256").write_text("corrupt")
    options = {"clock": Mock(side_effect=[0, 0.2, 1.5, 1.6])} if scenario == "timeout" else {}
    with closing(GraphSession(cfg)) as graph:
        result = graph.retrieve("cough", [], "Pulmonology", **options)
        assert result.reason == reason and result.payload == "[]"
        assert "sensitive-path-marker" not in json.dumps(graph.metadata())


def test_actual_primekg_excerpt_shape_and_retrieval(tmp_path):
    csv_path = ACTUAL / "primekg-development-v2.1.csv"
    provenance = json.loads((ACTUAL / "primekg-development-v2.1.json").read_text())
    path = tmp_path / "actual.sqlite"
    indexed = build_graph(csv_path, path, Dataset(**provenance["dataset"]),
                          aliases=ACTUAL / "primekg-development-aliases.json")
    assert indexed["dataset_sha256"] == provenance["sha256"]
    assert indexed["dataset"]["kind"] == "actual"
    assert (indexed["node_count"], indexed["edge_count"]) == (34, 31)
    assert indexed["invalid_rows"] == 0
    with closing(GraphSession(GraphConfig(path))) as graph:
        result = graph.retrieve("reports shortness of breath", [], "Pulmonology")
        assert result.status == "available"
        assert all(edge["relation"] == "disease_phenotype_positive" for edge in result.edges)
        payload = json.loads(result.payload)
        assert any(
            edge["target_node"]["namespace"] == "HPO" and edge["target_node"]["native_id"] == "2094"
            for edge in payload
        )


def test_graph_evaluation_uses_explicit_node_and_edge_labels(artifact):
    with closing(GraphSession(GraphConfig(artifact, max_edges=1))) as graph:
        evidence = graph.retrieve("cough", [], "Pulmonology")
        node = graph.stages["Pulmonology"]["seed_node_ids"][0]
        edge = evidence.edges[0]["evidence_id"]
        fixture = {"label": "software fixture", "queries": [{
            "id": "fixture-1", "query": "cough", "specialist": "Pulmonology",
            "node_ids": [node], "edge_ids": [edge], "cited_ids": [edge, "unknown"], "text_status": "unavailable",
        }]}
        output = evaluate(graph, fixture)
        assert output["aggregate"]["link_recall"] == {"count": 1, "mean": 1.0}
        assert output["aggregate"]["edge_precision"] == {"count": 1, "mean": 1.0}
        assert output["aggregate"]["citation_validity"] == {"count": 1, "mean": 0.5}
        assert output["aggregate"]["text_available"] == {"count": 1, "mean": 0.0}
        assert len(output["judgment_sha256"]) == 64
        assert "query" not in output["queries"][0]
        fixture["queries"][0]["edge_ids"] = ["foreign"]
        with pytest.raises(ValueError, match="must resolve"):
            evaluate(graph, fixture)


def test_ranked_graph_requires_corroboration_and_preserves_relation_direction(tmp_path):
    from app.kg.expansion import CANDIDATE_VERSION

    disease = ("1", "D1", "disease", "Fixture airway condition", "fixture")
    other = ("2", "D2", "disease", "Fixture unrelated condition", "fixture")
    drug = ("3", "M1", "drug", "Fixture medicine", "fixture")
    cough = ("4", "P1", "effect/phenotype", "Cough", "fixture")
    wheeze = ("5", "P2", "effect/phenotype", "Wheeze", "fixture")
    occurrence = "disease_phenotype_positive"
    given = [
        row(occurrence, disease, cough), row(occurrence, cough, disease),
        row(occurrence, disease, wheeze), row(occurrence, other, cough),
        row("contraindication", drug, disease), row("contraindication", disease, drug),
        row("indication", drug, other),
    ]
    source, graph_path = tmp_path / "fixture.csv", tmp_path / "fixture.sqlite"
    with source.open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(COLUMNS)
        writer.writerows(given)
    build_graph(source, graph_path, replace(DATASET, version=CANDIDATE_VERSION),
                provenance={"selection": "test fixture"})
    with closing(GraphSession(GraphConfig(graph_path, context_bytes=8192))) as session:
        assert session.retrieve("Patient reports cough.", [], "Pulmonology").status == "insufficient"
        result = session.retrieve("Patient reports cough and wheeze.", [], "Pulmonology")
        assert len(result.edges) == 2
        assert all("Fixture airway condition" in (edge["source_node"]["name"], edge["target_node"]["name"])
                   for edge in result.edges)
        result = session.retrieve("Patient denies cough and reports fixture airway condition and fixture medicine.",
                                  [], "Cardiology")
        assert "Cough" not in result.payload
        assert sum(edge["relation"] == "contraindication" for edge in result.edges) == 1
        assert not any(edge["relation"] == "indication" for edge in result.edges)
        assert session.metadata()["provenance"]["parent_provenance"]["selection"] == "test fixture"
    with closing(GraphSession(GraphConfig(graph_path, direction="out", context_bytes=8192))) as session:
        result = session.retrieve("Patient reports fixture airway condition and fixture medicine.", [], "Cardiology")
        contraindications = [edge for edge in result.edges if edge["relation"] == "contraindication"]
        assert len(contraindications) == 1 and contraindications[0]["source_node"]["type"] == "drug"
