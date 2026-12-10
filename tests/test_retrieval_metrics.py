from math import log2

import pytest

from app.rag.context import RetrievalConfig, RetrievalSession
from evaluation.retrieval import citation_validity, evaluate, score_ranking


def test_ranking_metrics_use_graded_explicit_judgments():
    result = score_ranking(["unjudged", "grade-one", "grade-one", "nonrelevant"], {
        "grade-one": 1, "grade-two": 2, "nonrelevant": 0,
    }, 4)
    assert result == pytest.approx({
        "precision_at_k": 0.25,
        "recall_at_k": 0.5,
        "reciprocal_rank_at_k": 0.5,
        "ndcg_at_k": (1 / log2(3)) / (3 + 1 / log2(3)),
        "judgment_coverage": 2 / 3,
    })


def test_metrics_distinguish_empty_and_undefined():
    result = score_ranking([], {"nonrelevant": 0}, 4)
    assert result == {
        "precision_at_k": 0.0, "recall_at_k": None, "reciprocal_rank_at_k": 0.0,
        "ndcg_at_k": None, "judgment_coverage": None,
    }
    assert citation_validity([], ["id"]) is None
    assert citation_validity(["id", "unknown", "unknown"], ["id"]) == 0.5


@pytest.mark.parametrize("grades", [{}, {"a": True}, {"a": -1}, {"a": 3}])
def test_invalid_or_absent_judgments_are_rejected(grades):
    with pytest.raises(ValueError):
        score_ranking(["a"], grades, 1)


def test_evaluation_records_functional_fixture_metrics_and_provenance():
    session = RetrievalSession(RetrievalConfig(mode="sparse", top_k=1, context_bytes=2000))
    chunks = session.get_index().chunks
    tid = next(chunk.evidence_id for chunk in chunks if chunk.source.document_id == "ninds-tia")
    items = [{
        "id": "fixture-1",
        "query": "transient ischemic attack",
        "tasks": ["Assess transient ischemic attack symptoms."],
        "specialist": "Neurology",
        "grades": {tid: 2},
        "cited_ids": [tid, "absent-fixture-id"],
    }, {
        "id": "fixture-2",
        "query": "quuxxyz foobarbaz",
        "specialist": "Neurology",
        "grades": {tid: 1},
    }]
    result = evaluate(session, {"label": "functional test fixture", "queries": items})
    assert result["judgment_label"] == "functional test fixture"
    assert len(result["judgment_sha256"]) == 64
    assert result["retrieval"]["provenance"]["corpus_version"] == "medagentx-development-v1"
    assert result["aggregate"]["mrr_at_k"] == {"mean": 0.5, "count": 2}
    assert result["aggregate"]["citation_validity"] == {"mean": 0.5, "count": 1}
    assert result["aggregate"]["latency_seconds"]["count"] == 2
    assert all("query" not in row and "tasks" not in row for row in result["queries"])


def test_evaluation_rejects_ineligible_or_unknown_chunk_labels():
    session = RetrievalSession(RetrievalConfig(mode="sparse"))
    id_for_other_role = next(chunk.evidence_id for chunk in session.get_index().chunks
                             if "Neurology" not in chunk.specialties)
    with pytest.raises(ValueError, match="ineligible"):
        evaluate(session, {"label": "fixture", "queries": [{
            "id": "fixture-1", "query": "fixture", "specialist": "Neurology", "grades": {id_for_other_role: 2},
        }]})
