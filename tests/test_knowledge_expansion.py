import json
from pathlib import Path

import pytest

from app.rag.corpus import DEFAULT_CORPUS, digest, load_corpus
from app.rag.expansion import build_manifest
from evaluation.knowledge_audit import evaluate, ranking

PACK = Path(__file__).resolve().parents[1] / "data/evidence/nih-development-summaries-v2.json"


def test_expansion_preserves_baseline_provenance_and_refuses_overwrite(tmp_path):
    before = DEFAULT_CORPUS.read_bytes()
    target = tmp_path / "expanded.json"
    summary = build_manifest(PACK, target)
    original = load_corpus()
    candidate = load_corpus(target)
    assert summary["documents"] == 17
    assert candidate.sources[:len(original.sources)] == original.sources
    assert json.loads(target.read_text())["baseline_sha256"] == digest(json.loads(before))
    with pytest.raises(FileExistsError):
        build_manifest(PACK, target)
    assert DEFAULT_CORPUS.read_bytes() == before


@pytest.mark.parametrize("change", [
    {"kind": "heldout_evaluation"},
    {"answer": "benchmark field"},
    {"url": "https://www.nhlbi.nih.gov.evil.invalid/health/fake"},
    {"url": "https://www.nhlbi.nih.gov/health/sample?answers=1"},
])
def test_ingestion_rejects_non_reference_inputs(tmp_path, change):
    pack = json.loads(PACK.read_text())
    (pack if "kind" in change else pack["documents"][0]).update(change)
    source = tmp_path / "input.json"
    source.write_text(json.dumps(pack))
    with pytest.raises(ValueError):
        build_manifest(source, tmp_path / "candidate.json")
    assert not (tmp_path / "candidate.json").exists()


def test_retrieval_metrics_measure_missing_baseline_documents(tmp_path):
    target = tmp_path / "candidate.json"
    build_manifest(PACK, target)
    report = evaluate({
        "purpose": "development_retrieval",
        "label": "Synthetic retrieval unit fixture",
        "text_queries": [
            {"id": "one", "query": "black tarry stool and coffee grounds", "specialist": "Gastroenterology",
             "document_grades": {"niddk-gi-bleeding-symptoms": 2},
             "cited_document_ids": ["niddk-gi-bleeding-symptoms"],
             "citation_support": {"niddk-gi-bleeding-symptoms": True}}
        ],
    }, target, mode="text", k=4)
    assert report["baseline"]["aggregate"]["hit_rate_at_k"]["mean"] == 0
    assert report["candidate"]["aggregate"]["hit_rate_at_k"]["mean"] == 1
    assert report["candidate"]["queries"][0]["citation_in_context"] == 1
    assert report["candidate"]["queries"][0]["annotated_citation_support"] == 1
    assert ranking([], {}, 4)["recall_at_k"] is None
