"""Verify dense artifact safety and mode boundaries without model downloads."""
import json

import numpy as np
import pytest

from app.rag import bge
from app.rag.context import RetrievalConfig
from app.rag.corpus import RetrievalError
from app.rag.index import Hit
from app.rag.persistent import PersistentTextIndex, build
from app.state import RunContext


def fixture(tmp_path, monkeypatch):
    notes = [{"purpose": "medical_reference", "id": f"note-{i}", "title": f"Topic {i}",
              "publisher": "NIH", "url": "https://www.nhlbi.nih.gov/reference",
              "accessed_on": "2026-12-15", "published_on": None, "revised_on": None, "reviewed_on": None,
              "rights": "Development fixture.", "local_processing": True, "external_processing": False,
              "specialties": [role], "sections": [{"heading": "Summary", "paragraphs": [text]}]}
             for i, (role, text) in enumerate((("Cardiology", "Rhythm and pulse"), ("Neurology", "Speech and movement")))]
    input_path = tmp_path / "notes.jsonl"
    input_path.write_text("".join(json.dumps(note) + "\n" for note in notes))
    text_path = tmp_path / "text.sqlite"
    build([input_path], text_path, "test")
    lex = PersistentTextIndex(text_path)
    dense_path = tmp_path / "dense"
    dense_path.mkdir()
    config = bge.DenseConfig(tmp_path / "python", tmp_path / "model", dense_path)
    monkeypatch.setattr(bge, "fingerprint", lambda _: {"dimensions": 384})
    chunks = bge.chunks_from(lex)
    matrix = np.zeros((2, 384), dtype=np.float32)
    for i, chunk in enumerate(chunks):
        matrix[i, 0 if chunk.specialties == ("Cardiology",) else 1] = 1
    manifest = {"format": bge.FORMAT, "model": {"dimensions": 384}, "runtime": {},
                "text_artifact_sha256": lex.artifact_sha256, "chunk_ids": [c.evidence_id for c in chunks]}
    (dense_path / "manifest.json").write_text(json.dumps(manifest))
    np.save(dense_path / "vectors.npy", matrix, allow_pickle=False)
    (dense_path / "sha256").write_text(bge.seal(dense_path))
    return lex, config


def test_exact_dense_scope_and_hybrid_rank_metadata(tmp_path, monkeypatch):
    lex, config = fixture(tmp_path, monkeypatch)
    index = bge.DenseIndex(lex, config)
    vector = np.zeros(384, dtype=np.float32)
    vector[0] = 1
    hits = index.retrieve("Rhythm pulse", "Cardiology", "bge_hybrid", 4, vector=vector)
    assert len(hits) == 1 and hits[0].chunk.specialties == ("Cardiology",)
    assert index.last_ranking["components"][hits[0].chunk.evidence_id] == {
        "sparse_rank": 1, "sparse_score": lex.rank_sparse("Rhythm pulse", "Cardiology", 1)[0].score,
        "dense_rank": 1, "dense_score": 1,
    }
    assert index.rank_dense(vector, "Neurology", 4) == []


def test_sealed_vectors_fail_closed(tmp_path, monkeypatch):
    lex, config = fixture(tmp_path, monkeypatch)
    with (config.index / "vectors.npy").open("ab") as output:
        output.write(b"changed")
    with pytest.raises(RetrievalError, match="bge_index_invalid"):
        bge.DenseIndex(lex, config)


def test_bge_requires_explicit_offline_artifacts(tmp_path):
    with pytest.raises(ValueError, match="explicit local text"):
        RetrievalConfig(mode="bge_dense")
    dense = bge.DenseConfig(tmp_path / "python", tmp_path / "model", tmp_path / "dense")
    options = RetrievalConfig(mode="bge_hybrid", index_path=tmp_path / "text.sqlite", dense=dense)
    with pytest.raises(ValueError, match="restricted to offline"):
        RunContext(None, lambda _: None, retrieval=options, guarded_provider=True)


def test_rrf_prefers_shared_candidate(tmp_path, monkeypatch):
    lex, _ = fixture(tmp_path, monkeypatch)
    first, second = bge.chunks_from(lex)
    ranked, trace = bge.fuse([Hit(first, 4), Hit(second, 3)], [Hit(second, .8)], 60)
    assert ranked[0].chunk == second
    assert trace[second.evidence_id]["sparse_rank"] == 2
    assert trace[second.evidence_id]["dense_rank"] == 1
