import json
from dataclasses import replace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from app.rag.context import RetrievalConfig, RetrievalSession, build_context
from app.rag.corpus import RetrievalError, chunk_corpus, load_corpus
from app.rag.index import MODES, RRF_K, EvidenceIndex, IndexConfig


@pytest.fixture(scope="module")
def development_index():
    return EvidenceIndex.build(load_corpus())


def test_ingestion_normalizes_and_deduplicates_documents(tmp_path):
    path = tmp_path / "manifest.json"
    doc = {
        "id": "fixture", "title": "Example   source", "publisher": "Fixture publisher",
        "url": "https://example.org/fixture", "specialties": ["Cardiology"],
        "sections": {"Zeta": " First\n observation. ", "Alpha": " Ｏther  evidence. "},
    }
    manifest = {
        "version": "test-v1", "rights": "Synthetic fixture", "accessed_on": "2026-12-10",
        "documents": [
            doc, {**doc, "id": "duplicate", "sections": dict(reversed(list(doc["sections"].items())))},
            {**doc, "id": "separate-scope", "specialties": ["Neurology"]},
        ],
    }
    path.write_text(json.dumps(manifest))
    corpus = load_corpus(path)

    assert len(corpus.manifest_sha256) == 64
    assert [source.document_id for source in corpus.sources] == ["fixture", "separate-scope"]
    assert [section[2] for section in corpus.sections[:2]] == ["Other evidence.", "First observation."]
    reference = chunk_corpus(corpus, 20, 2)[0].reference()
    assert reference["title"] == "Example source"
    assert reference["section"] == "Alpha"
    assert reference["publisher"] == "Fixture publisher"
    assert reference["url"] == "https://example.org/fixture"
    assert reference["rights"] == "Synthetic fixture"
    assert reference["accessed_on"] == "2026-12-10"
    assert reference["document_sha256"] == corpus.sources[0].document_sha256

    doc["sections"] = dict(reversed(list(doc["sections"].items())))
    path.write_text(json.dumps(manifest))
    assert load_corpus(path) == corpus


def test_chunking_preserves_sections_boundaries_and_overlap():
    corpus = load_corpus()
    config = IndexConfig(chunk_words=25, overlap_words=6)
    chunks = chunk_corpus(corpus, config.chunk_words, config.overlap_words)
    assert chunks == chunk_corpus(corpus, config.chunk_words, config.overlap_words)
    assert len({chunk.evidence_id for chunk in chunks}) == len(chunks)
    for source, label, text, roles in corpus.sections:
        words = text.split()
        section = [item for item in chunks if item.source == source and item.section == label]
        assert section[0].start_word == 0
        assert section[-1].end_word == len(words)
        for number, chunk in enumerate(section):
            assert chunk.text.split() == words[chunk.start_word:chunk.end_word]
            assert 1 <= chunk.end_word - chunk.start_word <= config.chunk_words
            assert chunk.specialties == roles
            if number:
                assert section[number - 1].end_word - chunk.start_word == config.overlap_words


@pytest.mark.parametrize("mode,sparse_calls,dense_calls", [
    ("text", 1, 0), ("sparse", 1, 0), ("dense", 0, 1), ("hybrid", 1, 1),
])
def test_retrieval_session_executes_only_configured_rankers(monkeypatch, mode, sparse_calls, dense_calls):
    sparse = Mock(wraps=EvidenceIndex._sparse)
    dense = Mock(wraps=EvidenceIndex._dense)
    monkeypatch.setattr(EvidenceIndex, "_sparse", lambda self, *args: sparse(self, *args))
    monkeypatch.setattr(EvidenceIndex, "_dense", lambda self, *args: dense(self, *args))
    session = RetrievalSession(RetrievalConfig(mode=mode))
    with patch.object(EvidenceIndex, "build", wraps=EvidenceIndex.build) as build:
        result = session.retrieve("asthma wheezing breathing", [], "Pulmonology")
    assert result.status == "available"
    assert (sparse.call_count, dense.call_count, build.call_count) == (sparse_calls, dense_calls, dense_calls)
    metadata = session.metadata()
    assert metadata["mode"] == mode
    assert metadata["rrf_k"] == (RRF_K if mode == "hybrid" else None)
    corpus = load_corpus()
    provenance = metadata["provenance"]
    assert provenance["corpus_sha256"] == corpus.manifest_sha256
    assert provenance["document_hashes"] == {source.document_id: source.document_sha256 for source in corpus.sources}
    assert (provenance["embedding_dimensions"] is not None) == bool(dense_calls)
    assert (provenance["numpy_version"] is not None) == bool(dense_calls)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("role,query,source_id", [
    ("Pulmonology", "wheezing asthma breathing", "nhlbi-asthma-symptoms"),
    ("Cardiology", "chest pressure heart attack", "nhlbi-heart-attack-symptoms"),
    ("Neurology", "transient ischemic attack weakness numbness", "ninds-tia"),
    ("Gastroenterology", "acid reflux heartburn regurgitation", "niddk-gerd-symptoms"),
    ("GeneralMedicine", "hypoglycemia diabetes low blood glucose", "niddk-hypoglycemia"),
])
def test_retrieval_modes_and_specialty_filter(development_index, mode, role, query, source_id):
    hits = development_index.retrieve(query, role, mode, 2)
    assert 1 <= len(hits) <= 2
    assert any(hit.chunk.source.document_id == source_id for hit in hits)
    assert all(role in hit.chunk.specialties for hit in hits)
    assert development_index.retrieve(query, role, mode, 2) == hits


def test_hybrid_fuses_reciprocal_ranks(development_index):
    query = "wheezing asthma breathing coughing"
    role = "Pulmonology"
    sparse = development_index.retrieve(query, role, "sparse", 20)
    dense = development_index.retrieve(query, role, "dense", 20)
    hybrid = development_index.retrieve(query, role, "hybrid", 20)
    assert sparse and dense
    scores = {}
    for ranking in (sparse, dense):
        for rank, hit in enumerate(ranking, 1):
            identifier = hit.chunk.evidence_id
            scores[identifier] = scores.get(identifier, 0) + 1 / (RRF_K + rank)
    assert [hit.chunk.evidence_id for hit in hybrid] == sorted(scores, key=lambda key: (-scores[key], key))
    assert [hit.score for hit in hybrid] == pytest.approx([scores[hit.chunk.evidence_id] for hit in hybrid])


def test_retrieval_skips_duplicate_text_and_highly_overlapping_passages():
    corpus = load_corpus()
    source, section, _, roles = corpus.sections[0]
    passage = " ".join(["wheezing breathing asthma airways"] * 8)
    fixture = replace(corpus, sections=(
        (source, section, passage, roles),
        (source, "Repeated text", passage, roles),
    ))
    index = EvidenceIndex(fixture, IndexConfig(chunk_words=20, overlap_words=12))
    hits = index.retrieve("wheezing breathing asthma", roles[0], "sparse", 20)
    assert hits
    assert len({hit.chunk.text for hit in hits}) == len(hits)
    assert not any(index._mostly_overlaps(a.chunk, b.chunk) for i, a in enumerate(hits) for b in hits[i + 1:])


def test_index_roundtrip_and_provenance_validation(development_index, tmp_path):
    path = tmp_path / "index.json"
    development_index.save(path)
    restored = EvidenceIndex.load(path, load_corpus())
    assert restored.provenance() == development_index.provenance()
    assert restored.artifact_sha256 == development_index.artifact_sha256
    assert len(restored.artifact_sha256) == 64
    assert restored.provenance()["embedding_dimensions"] == 8
    for mode in MODES:
        assert restored.retrieve("asthma wheezing", "Pulmonology", mode, 4) == development_index.retrieve(
            "asthma wheezing", "Pulmonology", mode, 4,
        )
    with pytest.raises(RetrievalError, match="index_invalid"):
        EvidenceIndex.load(path, load_corpus(), IndexConfig(dimensions=7))
    with pytest.raises(RetrievalError, match="index_invalid"):
        EvidenceIndex.load(path, replace(load_corpus(), manifest_sha256="mismatch"))
    payload = json.loads(path.read_text())
    payload["data"]["vectors"][0][0] = 42
    path.write_text(json.dumps(payload))
    with pytest.raises(RetrievalError, match="index_invalid"):
        EvidenceIndex.load(path, load_corpus())


@pytest.mark.parametrize("query", ["", "the patient and the symptoms", "quuxxyz foobarbaz"])
def test_retrieval_is_insufficient_without_a_relevant_match(query):
    session = RetrievalSession(RetrievalConfig())
    evidence = session.retrieve(query, [], "Pulmonology")
    assert (evidence.status, evidence.reason, evidence.payload) == ("insufficient", "no_relevant_evidence", "[]")


def test_context_preserves_valid_json_and_includes_only_items_that_fit(development_index):
    hits = development_index.retrieve("asthma wheezing breathing", "Pulmonology", "hybrid", 4)
    full = build_context(hits, 16_384)
    first = build_context(hits[:1], 16_384)
    limit = len(first.payload.encode("utf-8"))
    bounded = build_context(hits, limit)

    assert len(full.hits) > 1
    assert bounded.hits[0] == hits[0]
    assert len(bounded.payload.encode("utf-8")) <= limit
    for entry, hit in zip(json.loads(bounded.payload), bounded.hits, strict=True):
        assert entry["evidence_id"] == hit.chunk.evidence_id
        assert entry["url"] == hit.chunk.source.url
        assert entry["excerpt"] == hit.chunk.text
    assert build_context(hits, 2).reason == "context_limit"


@pytest.mark.parametrize("component,raw,reason", [
    ("corpus_path", None, "corpus_missing"),
    ("corpus_path", '{"documents": []}', "corpus_invalid"),
    ("index_path", None, "index_missing"),
    ("index_path", "not an index", "index_invalid"),
])
def test_artifact_failures_are_sanitized(tmp_path, component, raw, reason):
    path = tmp_path / "private-file-name"
    if raw is not None:
        path.write_text(raw)
    session = RetrievalSession(RetrievalConfig(**{component: path}))
    for _ in range(2):
        evidence = session.retrieve("wheezing", [], "Pulmonology")
        assert (evidence.status, evidence.reason, evidence.payload) == ("unavailable", reason, "[]")
    assert str(path) not in json.dumps(session.metadata())


def test_embedding_failure_reports_unavailable_and_sparse_does_not_embed(monkeypatch):
    svd = Mock(side_effect=np.linalg.LinAlgError("internal fixture"))
    monkeypatch.setattr(np.linalg, "svd", svd)
    query = "wheezing asthma"
    dense = RetrievalSession(RetrievalConfig(mode="dense"))
    assert dense.retrieve(query, [], "Pulmonology").reason == "embedding_failed"
    for mode in ("text", "sparse"):
        sparse = RetrievalSession(RetrievalConfig(mode=mode))
        assert sparse.retrieve(query, [], "Pulmonology").status == "available"
        assert sparse.metadata()["provenance"]["embedding_dimensions"] is None
    assert svd.call_count == 1


@pytest.mark.parametrize("run_deadline", [10, 1.0])
def test_retrieval_discards_context_when_budget_expires(run_deadline):
    session = RetrievalSession(RetrievalConfig(mode="sparse", timeout_seconds=1.0))
    clock = Mock(side_effect=[0, 0.1, 1.1, 1.2])
    evidence = session.retrieve("asthma wheezing", [], "Pulmonology", clock=clock, run_deadline=run_deadline)
    assert evidence.reason == "retrieval_timeout"
    assert evidence.hits == ()
    assert evidence.latency_seconds == 1.2
