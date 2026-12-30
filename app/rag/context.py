"""Construct bounded, per-specialist evidence and safe execution metadata."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import TYPE_CHECKING

from .corpus import DEFAULT_CORPUS, RetrievalError, load_corpus
from .index import BM25_B, BM25_K1, DENSE_MIN_COSINE, LEXICAL_MODES, MODES, RRF_K, EvidenceIndex, Hit, IndexConfig, Mode

if TYPE_CHECKING:
    from .bge import DenseConfig

BGE_MODES = {"bge_dense", "bge_hybrid"}


@dataclass(frozen=True)
class RetrievalConfig:
    mode: Mode | str = "hybrid"
    corpus_path: Path = DEFAULT_CORPUS
    index_path: Path | None = None
    index_config: IndexConfig = IndexConfig()
    top_k: int = 4
    context_bytes: int = 1800
    timeout_seconds: float = 5
    all_specialties: bool = False
    dense: DenseConfig | None = None
    drug_label_path: Path | None = None

    def __post_init__(self):
        if self.mode not in set(MODES) | BGE_MODES or type(self.top_k) is not int or not 1 <= self.top_k <= 20:
            raise ValueError("Invalid retrieval mode or top-k.")
        if (self.mode in BGE_MODES) != (self.dense is not None) or (
            self.dense is not None and (self.index_path is None or self.index_path.suffix != ".sqlite")
        ):
            raise ValueError("BGE requires an explicit local text and dense artifact.")
        if type(self.context_bytes) is not int or not 2 <= self.context_bytes <= 16_384:
            raise ValueError("Invalid evidence-context byte limit.")
        if not math.isfinite(self.timeout_seconds) or not 0 < self.timeout_seconds <= 60:
            raise ValueError("Invalid retrieval timeout.")
        if self.drug_label_path is not None and not isinstance(self.drug_label_path, Path):
            raise ValueError("Drug-label retrieval requires an explicit local corpus path.")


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
        self.excerpts_by_role = {}
        self.drug_index = None
        self.drug_index_error = None
        self.drug_stages = {}

    def get_drug_index(self):
        if self.config.drug_label_path is None:
            return None
        if self.drug_index_error is not None:
            raise RetrievalError(self.drug_index_error)
        if self.drug_index is None:
            try:
                from .drugs import DrugLabelIndex

                self.drug_index = DrugLabelIndex(self.config.drug_label_path)
            except RetrievalError as exc:
                self.drug_index_error = exc.reason
                raise
        return self.drug_index

    def get_index(self) -> EvidenceIndex:
        if self.index_error is not None:
            raise RetrievalError(self.index_error)
        if self.index is None:
            try:
                if self.config.index_path is not None and self.config.index_path.suffix == ".sqlite":
                    from .persistent import PersistentTextIndex

                    if self.config.mode not in set(LEXICAL_MODES) | BGE_MODES:
                        raise RetrievalError("persistent_index_requires_lexical_mode")
                    self.index = PersistentTextIndex(self.config.index_path)
                    if self.index.manifest["chunking"] not in ("section", "paragraph"):
                        raise RetrievalError("persistent_chunking_requires_context_preservation")
                    if self.config.dense is not None:
                        from .bge import DenseIndex

                        self.index = DenseIndex(self.index, self.config.dense)
                    return self.index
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
        regular_hits = []
        drug_lookup = None
        drug_error = None
        drug_hits = []
        try:
            if started >= deadline:
                raise RetrievalError("retrieval_timeout")
            index = self.get_index()
            if clock() >= deadline:
                raise RetrievalError("retrieval_timeout")
            query = "\n".join((case[:6000], "\n".join(tasks)[:2000]))
            role_filter = None if self.config.all_specialties else role
            if self.config.dense is not None:
                hits = index.retrieve(query, role_filter, self.config.mode, self.config.top_k,
                                      timeout=max(0, deadline - clock()), expired=lambda: clock() >= deadline)
            elif self.config.index_path is not None and self.config.index_path.suffix == ".sqlite":
                hits = index.retrieve(query, role_filter, self.config.mode, self.config.top_k,
                                      expired=lambda: clock() >= deadline)
            else:
                hits = index.retrieve(query, role_filter, self.config.mode, self.config.top_k)
            regular_hits = hits
            try:
                drug_index = self.get_drug_index()
                if drug_index is not None:
                    drug_lookup = drug_index.lookup(case)
            except RetrievalError as exc:
                drug_error = exc.reason
            drug_hits = list(drug_lookup.hits) if drug_lookup is not None else []
            # Medication label excerpts are first so the shared byte budget does not
            # silently displace all medication-specific source context.
            context = build_context(drug_hits + regular_hits, self.config.context_bytes)
            if clock() >= deadline:
                raise RetrievalError("retrieval_timeout")
        except RetrievalError as exc:
            context = EvidenceContext("unavailable", reason=exc.reason)
        measured = EvidenceContext(
            context.status, context.payload, context.hits, context.reason, clock() - started,
        )
        self.excerpts_by_role = {**self.excerpts_by_role,
                                 role: {hit.chunk.evidence_id: hit.chunk.text for hit in measured.hits}}
        self.stages[role] = {
            "status": measured.status,
            "reason": measured.reason,
            "latency_seconds": measured.latency_seconds,
            "context_bytes": len(measured.payload.encode()),
            "candidate_evidence_ids": [hit.chunk.evidence_id for hit in drug_hits + regular_hits]
            if measured.status != "unavailable" else [],
            "retrieved_evidence_ids": [hit.chunk.evidence_id for hit in context.hits],
            "sources": [hit.chunk.reference() for hit in context.hits],
            "citation_status": "no_assessment",
        }
        if self.config.drug_label_path is not None:
            drug_ids = {hit.chunk.evidence_id for hit in drug_hits}
            included_drug_ids = [hit.chunk.evidence_id for hit in context.hits
                                 if hit.chunk.evidence_id in drug_ids]
            drug_status = drug_lookup.status if drug_lookup is not None else "unavailable"
            if drug_lookup is not None and drug_lookup.hits and not included_drug_ids:
                drug_status = "not_in_context_limit"
            self.drug_stages[role] = {
                **(drug_lookup.metadata() if drug_lookup is not None else {
                    "version": "openfda-local-label-retrieval-v1", "status": "unavailable",
                    "corpus_sha256": None, "file_sha256": None, "reported_count": 0,
                    "truncated": False, "medications": [],
                }),
                "reason": drug_error,
                "context_evidence_ids": included_drug_ids,
            }
            self.stages[role]["drug_label_status"] = drug_status
            self.stages[role]["drug_label_evidence_ids"] = included_drug_ids
        if self.config.dense is not None and measured.status != "unavailable":
            self.stages[role]["ranking"] = self.index.last_ranking
        return measured

    def close(self):
        if self.config.dense is not None and hasattr(self.index, "close"):
            self.index.close()

    def metadata(self) -> dict:
        result = {
            "mode": self.config.mode,
            **({"all_specialties": True} if self.config.all_specialties else {}),
            "top_k": self.config.top_k,
            "context_byte_limit": self.config.context_bytes,
            "timeout_seconds": self.config.timeout_seconds,
            "index_config": self.config.index_config.manifest(),
            "bm25": {"k1": BM25_K1, "b": BM25_B},
            "dense_min_cosine": self.config.dense.min_cosine if self.config.dense else DENSE_MIN_COSINE,
            "rrf_k": (self.config.dense.rrf_k if self.config.mode == "bge_hybrid"
                      else RRF_K if self.config.mode == "hybrid" else None),
            "reranker": None,
            "index_artifact_sha256": self.index.artifact_sha256 if self.index is not None else None,
            "provenance": self.index.provenance() if self.index is not None else self.provenance,
            "specialists": self.stages,
        }
        if self.config.drug_label_path is not None:
            result["drug_labels"] = {
                "version": "openfda-local-label-retrieval-v1",
                "configured_path": "private-local-corpus",
                "specialists": self.drug_stages,
            }
        return result
