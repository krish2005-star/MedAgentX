"""Construct bounded, per-specialist evidence and safe execution metadata."""

import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import monotonic

from .corpus import DEFAULT_CORPUS, RetrievalError, load_corpus
from .index import BM25_B, BM25_K1, DENSE_MIN_COSINE, LEXICAL_MODES, MODES, RRF_K, EvidenceIndex, Hit, IndexConfig, Mode


@dataclass(frozen=True)
class RetrievalConfig:
    mode: Mode = "hybrid"
    corpus_path: Path = DEFAULT_CORPUS
    index_path: Path | None = None
    index_config: IndexConfig = IndexConfig()
    top_k: int = 4
    context_bytes: int = 1800
    timeout_seconds: float = 5
    all_specialties: bool = False

    def __post_init__(self):
        if self.mode not in MODES or type(self.top_k) is not int or not 1 <= self.top_k <= 20:
            raise ValueError("Invalid retrieval mode or top-k.")
        if type(self.context_bytes) is not int or not 2 <= self.context_bytes <= 16_384:
            raise ValueError("Invalid evidence-context byte limit.")
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 60:
            raise ValueError("Invalid retrieval timeout.")


@dataclass(frozen=True)
class EvidenceContext:
    status: str
    payload: str = "[]"
    hits: tuple[Hit, ...] = ()
    reason: str | None = None
    latency_seconds: float = 0.0


def build_context(hits: list[Hit], limit: int) -> EvidenceContext:
    included = []
    entries = []
    length = 2  # JSON brackets
    for hit in hits:
        chunk = hit.chunk
        entry = json.dumps({
            "evidence_id": chunk.evidence_id,
            "title": chunk.source.title,
            "publisher": chunk.source.publisher,
            "section": chunk.section,
            "url": chunk.source.url,
            "excerpt": chunk.text,
        }, ensure_ascii=True, separators=(",", ":"))
        additional = len(entry.encode()) + bool(entries)
        if length + additional <= limit:
            entries.append(entry)
            included.append(hit)
            length += additional
    if not included:
        return EvidenceContext("insufficient", reason="context_limit" if hits else "no_relevant_evidence")
    return EvidenceContext("available", "[" + ",".join(entries) + "]", tuple(included))


class RetrievalSession:
    def __init__(self, config: RetrievalConfig):
        self.config = config
        self.index = None
        self.index_error = None
        self.provenance = {}
        self.stages = {}

    def get_index(self) -> EvidenceIndex:
        if self.index_error is not None:
            raise RetrievalError(self.index_error)
        if self.index is None:
            try:
                corpus = load_corpus(self.config.corpus_path)
                self.provenance = {
                    "corpus_version": corpus.version,
                    "corpus_sha256": corpus.manifest_sha256,
                    "document_hashes": {source.document_id: source.document_sha256 for source in corpus.sources},
                }
                config = self.config.index_config
                if self.config.index_path is not None:
                    self.index = EvidenceIndex.load(self.config.index_path, corpus, config)
                elif self.config.mode in LEXICAL_MODES:
                    self.index = EvidenceIndex(corpus, config)
                else:
                    self.index = EvidenceIndex.build(corpus, config)
            except RetrievalError as exc:
                self.index_error = exc.reason
                raise
        return self.index

    def retrieve(
        self, case: str, tasks: list[str], role: str, *, clock=monotonic, run_deadline=math.inf,
    ) -> EvidenceContext:
        started = clock()
        deadline = min(run_deadline, started + self.config.timeout_seconds)
        hits = []
        try:
            if started >= deadline:
                raise RetrievalError("retrieval_timeout")
            index = self.get_index()
            if clock() >= deadline:
                raise RetrievalError("retrieval_timeout")
            query = "\n".join((case[:6000], "\n".join(tasks)[:2000]))
            hits = index.retrieve(query, None if self.config.all_specialties else role, self.config.mode, self.config.top_k)
            context = build_context(hits, self.config.context_bytes)
            if clock() >= deadline:
                raise RetrievalError("retrieval_timeout")
        except RetrievalError as exc:
            context = EvidenceContext("unavailable", reason=exc.reason)
        measured = EvidenceContext(
            context.status, context.payload, context.hits, context.reason, clock() - started,
        )
        self.stages[role] = {
            "status": measured.status,
            "reason": measured.reason,
            "latency_seconds": measured.latency_seconds,
            "context_bytes": len(measured.payload.encode()),
            "candidate_evidence_ids": [hit.chunk.evidence_id for hit in hits] if measured.status != "unavailable" else [],
            "retrieved_evidence_ids": [hit.chunk.evidence_id for hit in context.hits],
            "sources": [hit.chunk.reference() for hit in context.hits],
            "citation_status": "no_assessment",
        }
        return measured

    def metadata(self) -> dict:
        return {
            "mode": self.config.mode,
            **({"all_specialties": True} if self.config.all_specialties else {}),
            "top_k": self.config.top_k,
            "context_byte_limit": self.config.context_bytes,
            "timeout_seconds": self.config.timeout_seconds,
            "index_config": self.config.index_config.manifest(),
            "bm25": {"k1": BM25_K1, "b": BM25_B},
            "dense_min_cosine": DENSE_MIN_COSINE,
            "rrf_k": RRF_K if self.config.mode == "hybrid" else None,
            "reranker": None,
            "index_artifact_sha256": self.index.artifact_sha256 if self.index is not None else None,
            "provenance": self.index.provenance() if self.index is not None else self.provenance,
            "specialists": self.stages,
        }
