import json
from pathlib import Path

import pytest

from app.rag.context import RetrievalConfig, RetrievalSession
from app.rag.persistent import PersistentTextIndex, build, windows
from app.state import RunContext

PACK = Path(__file__).resolve().parents[1] / "data/evidence/nih-clinical-notes-v3.jsonl"


def test_streamed_index_preserves_source_and_filters_specialty(tmp_path):
    path = tmp_path / "text.sqlite"
    report = build([PACK], path, "development-test", words=45)
    assert report["documents"] == 8
    session = RetrievalSession(RetrievalConfig(mode="text", index_path=path))
    query = "Sudden trouble speaking stroke"
    evidence = session.retrieve(query, [], "Neurology")
    assert evidence.hits[0].chunk.source.document_id == "ninds-stroke-timing"
    assert evidence.hits[0].chunk.reference()["processing_scope"] == "local_only"
    assert "published_on" in evidence.hits[0].chunk.reference()
    assert not session.retrieve(query, [], "Cardiology").hits
    assert session.metadata()["provenance"]["artifact_sha256"] == report["artifact_sha256"]
    assert RetrievalSession(RetrievalConfig(mode="hybrid", index_path=path)).retrieve(query, [], "Neurology").status == "unavailable"
    with pytest.raises(ValueError, match="offline invocations"):
        RunContext(retrieval=RetrievalConfig(mode="text", index_path=path))
    with path.open("ab") as output:
        output.write(b"damage")
    assert RetrievalSession(RetrievalConfig(mode="text", index_path=path)).retrieve(query, [], "Neurology").reason == "persistent_index_invalid"


def test_duplicate_retains_cross_specialty_roles_and_conflicting_ids_fail_closed(tmp_path):
    rows = PACK.read_text().splitlines()
    duplicate = json.loads(rows[-1])
    duplicate["specialties"] = ["Cardiology"]
    duplicate["id"] += "-other"
    source = tmp_path / "second.jsonl"
    source.write_text(json.dumps(duplicate) + "\n")
    index = tmp_path / "combined.sqlite"
    report = build([PACK, source], index, "development-test")
    assert report["duplicate_documents"] == 1 and report["documents"] == 8
    result = PersistentTextIndex(index).retrieve("New weakness stroke warning signs", "Cardiology", "text", 4)
    assert any(hit.chunk.source.document_id == "ninds-stroke-timing" for hit in result)
    duplicate["id"] = "ninds-stroke-timing"
    duplicate["sections"][0]["paragraphs"][0] += " Edited."
    source.write_text(json.dumps(duplicate) + "\n")
    with pytest.raises(ValueError, match="conflicting content"):
        build([PACK, source], tmp_path / "conflict.sqlite", "development-test")
    assert not (tmp_path / "conflict.sqlite").exists()


@pytest.mark.parametrize("change", [{"purpose": "held_out"}, {"answer": "gold"}, {"external_processing": True}])
def test_admission_rejects_evaluation_and_external_records(tmp_path, change):
    record = json.loads(PACK.read_text().splitlines()[0])
    source = tmp_path / "bad.jsonl"
    source.write_text(json.dumps({**record, **change}) + "\n")
    with pytest.raises(ValueError, match="Invalid input record"):
        build([source], tmp_path / "candidate.sqlite", "development-test")


def test_context_first_preserves_qualification():
    paragraph = " ".join(["term"] * 18 + ["signal", "does", "not", "confirm", "the", "cause"])
    assert len(list(windows([paragraph], "fixed", 20))) == 2
    for strategy in ("section", "paragraph"):
        parts = list(windows([paragraph], strategy, 20))
        assert len(parts) == 1 and "signal does not confirm the cause" in parts[0][2]


def test_persistent_consensus_uses_only_packed_text_excerpts(tmp_path):
    from app.consensus.schemas import ConsensusConfig
    from app.main import run_planner
    from app.report.demo import _fixture

    index = tmp_path / "local.sqlite"
    build([PACK], index, "development-test")
    run = run_planner(
        "A synthetic case reports persistent cough and wheezing. Assess whether spirometry can help.",
        invoker=lambda request: _fixture(request, "full", ("Pulmonology",)),
        retrieval=RetrievalConfig(mode="text", index_path=index),
        consensus=ConsensusConfig(mode="adaptive"), report=True,
    )
    report = run["report"]
    assert report.validation_status == "passed"
    assert report.evidence
    packed = run["metadata"]["retrieval"]["specialists"]["Pulmonology"]["retrieved_evidence_ids"]
    assert report.evidence.keys() <= set(packed)
    assert all(item.excerpt for item in report.evidence.values())
