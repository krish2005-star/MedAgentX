"""Small local BM25 and latent semantic cosine index."""

import json
import math
import re
from collections import Counter
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Literal, get_args

from .corpus import Chunk, Corpus, RetrievalError, chunk_corpus, digest, read_json

Mode = Literal["dense", "sparse", "hybrid", "text"]
MODES = get_args(Mode)
LEXICAL_MODES = ("text", "sparse")
EMBEDDING_ID = "tfidf-lsa"
EMBEDDING_REVISION = "v1"
DENSE_MIN_COSINE = 0.35
RRF_K = 60
BM25_K1 = 1.5
BM25_B = 0.75
MAX_INDEX_BYTES = 8_000_000
MAX_DENSE_CELLS = 1_000_000
STOPWORDS = frozenset("""
a about after all also an and appear are as assess at be because been before both by can case
clinical could during each evaluate findings for from has have how if in include information
into is it its may medical more most needed no of on or other patient possible provide
related relevant review same should some such take than that the their them then there
these they this through to under up use was were what when where which who will with would
year years old history symptoms symptom condition conditions differential concerns concern
""".split())


def terms(text: str) -> list[str]:
    return [word for word in re.findall(r"[^\W\d_]{2,}", text.casefold()) if word not in STOPWORDS]


@dataclass(frozen=True)
class IndexConfig:
    chunk_words: int = 85
    overlap_words: int = 12
    dimensions: int = 8

    def __post_init__(self):
        if any(type(value) is not int for value in (self.chunk_words, self.overlap_words, self.dimensions)):
            raise ValueError("Chunk and embedding settings must be integers.")
        if not (20 <= self.chunk_words <= 300 and 0 <= self.overlap_words < self.chunk_words):
            raise ValueError("Invalid chunk size or overlap.")
        if not 1 <= self.dimensions <= 64:
            raise ValueError("Invalid latent embedding dimensionality.")

    def manifest(self) -> dict:
        return {
            "chunk_words": self.chunk_words, "overlap_words": self.overlap_words, "dimensions": self.dimensions,
        }


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


class EvidenceIndex:
    def __init__(self, corpus: Corpus, config: IndexConfig):
        self.corpus = corpus
        self.config = config
        self.chunks = chunk_corpus(corpus, config.chunk_words, config.overlap_words)
        self.freqs = [Counter(terms(chunk.text)) for chunk in self.chunks]
        self.lengths = [sum(freq.values()) for freq in self.freqs]
        self.avg_length = max(1, sum(self.lengths) / len(self.chunks))
        counts = Counter(term for freq in self.freqs for term in freq)
        self.documents_per_term = counts
        self.vocabulary = {term: index for index, term in enumerate(sorted(counts))}
        if not self.vocabulary:
            raise RetrievalError("corpus_empty")
        if len(self.vocabulary) > 16_384:
            raise RetrievalError("corpus_too_large")
        size = len(self.chunks)
        self.idf = [1 + math.log((size + 1) / (counts[word] + 1)) for word in self.vocabulary]
        self.basis = None
        self.vectors = None
        self.numpy_version = None
        self.artifact_sha256 = None

    def _weighted_vector(self, freq, np):
        vector = np.zeros(len(self.vocabulary))
        for term, count in freq.items():
            pos = self.vocabulary.get(term)
            if pos is not None:
                vector[pos] = (1 + math.log(count)) * self.idf[pos]
        return vector

    @classmethod
    def build(cls, corpus: Corpus, config: IndexConfig = IndexConfig()) -> "EvidenceIndex":
        index = cls(corpus, config)
        if len(index.chunks) * len(index.vocabulary) > MAX_DENSE_CELLS:
            raise RetrievalError("corpus_too_large")
        try:
            import numpy as np

            matrix = np.array([index._weighted_vector(freq, np) for freq in index.freqs])
            # Keep a matrix small enough for an exact local SVD.
            _, singular, basis = np.linalg.svd(matrix, full_matrices=False)
            rank = int(np.count_nonzero(singular > singular[0] * 1e-10))
            if rank == 0:
                raise ValueError("Empty embedding space.")
            index.basis = basis[:min(config.dimensions, rank)]
            rows = matrix @ index.basis.T
            lengths = np.linalg.norm(rows, axis=1, keepdims=True)
            index.vectors = rows / np.where(lengths > 0, lengths, 1)
            index.numpy_version = np.__version__
        except (ImportError, ValueError, ArithmeticError, RuntimeError) as exc:
            raise RetrievalError("embedding_failed") from exc
        return index

    def provenance(self) -> dict:
        return {
            "corpus_version": self.corpus.version,
            "corpus_sha256": self.corpus.manifest_sha256,
            "document_hashes": {item.document_id: item.document_sha256 for item in self.corpus.sources},
            "index_config": self.config.manifest(),
            "embedding_id": EMBEDDING_ID,
            "embedding_revision": EMBEDDING_REVISION,
            "embedding_dimensions": len(self.basis) if self.basis is not None else None,
            "numpy_version": self.numpy_version,
        }

    def save(self, path: Path) -> None:
        if self.basis is None or self.vectors is None:
            raise RetrievalError("embedding_failed")
        payload = {
            "artifact_version": 1,
            "provenance": self.provenance(),
            "chunks": [chunk.evidence_id for chunk in self.chunks],
            "basis": self.basis.tolist(),
            "vectors": self.vectors.tolist(),
        }
        checksum = digest(payload)
        encoded = json.dumps({"sha256": checksum, "data": payload}, allow_nan=False).encode()
        if len(encoded) > MAX_INDEX_BYTES:
            raise RetrievalError("index_too_large")
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
                temporary = Path(handle.name)
                handle.write(encoded)
            temporary.replace(path)
            self.artifact_sha256 = checksum
        except OSError:
            raise RetrievalError("index_write_failed") from None
        finally:
            if temporary is not None:
                with suppress(OSError):
                    temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path, corpus: Corpus, config: IndexConfig = IndexConfig()) -> "EvidenceIndex":
        try:
            artifact = read_json(path, MAX_INDEX_BYTES)
            payload = artifact["data"]
            if payload["artifact_version"] != 1 or digest(payload) != artifact["sha256"]:
                raise ValueError("Unrecognized or corrupt index.")
            index = cls(corpus, config)
            if payload["chunks"] != [chunk.evidence_id for chunk in index.chunks]:
                raise ValueError("Chunk identifiers differ.")
            import numpy as np
            basis = np.asarray(payload["basis"], dtype=float)
            vectors = np.asarray(payload["vectors"], dtype=float)
            if basis.ndim != 2 or not 1 <= basis.shape[0] <= config.dimensions:
                raise ValueError("Invalid embedding dimensions.")
            expected = (len(index.chunks), basis.shape[0])
            if basis.shape[1] != len(index.vocabulary) or vectors.shape != expected:
                raise ValueError("Invalid index shape.")
            if not np.isfinite(basis).all() or not np.isfinite(vectors).all():
                raise ValueError("Invalid vector values.")
            index.basis = basis
            index.vectors = vectors
            index.numpy_version = payload["provenance"]["numpy_version"]
            if not isinstance(index.numpy_version, str) or not re.fullmatch(r"[0-9.]+", index.numpy_version):
                raise ValueError("Invalid embedding dependency version.")
            if payload["provenance"] != index.provenance():
                raise ValueError("Index provenance differs from corpus or configuration.")
            index.artifact_sha256 = artifact["sha256"]
            return index
        except FileNotFoundError:
            raise RetrievalError("index_missing") from None
        except ImportError:
            raise RetrievalError("embedding_failed") from None
        except (KeyError, OSError, TypeError, ValueError, AttributeError, RecursionError):
            raise RetrievalError("index_invalid") from None

    def _sparse(self, query: Counter, eligible: list[int]) -> list[tuple[int, float]]:
        scores = []
        count = len(self.chunks)
        for pos in eligible:
            freq = self.freqs[pos]
            scale = BM25_K1 * (1 - BM25_B + BM25_B * self.lengths[pos] / self.avg_length)
            score = 0.0
            for term in sorted(query.keys() & freq.keys()):
                n = self.documents_per_term[term]
                weight = math.log1p((count - n + 0.5) / (n + 0.5))
                score += weight * freq[term] * (BM25_K1 + 1) / (freq[term] + scale)
            if score > 0:
                scores.append((pos, score))
        return self._rank(scores)

    def _dense(self, query: Counter, eligible: list[int]) -> list[tuple[int, float]]:
        try:
            import numpy as np

            if self.basis is None:
                raise ValueError("The dense index was not built.")
            vector = self.basis @ self._weighted_vector(query, np)
            length = np.linalg.norm(vector)
            if length <= 1e-12:
                return []
            scores = self.vectors @ (vector / length)
            # Rounding prevents numerical noise from changing equivalent ranks.
            candidates = [(pos, round(float(scores[pos]), 10)) for pos in eligible]
            return self._rank([item for item in candidates if item[1] >= DENSE_MIN_COSINE])
        except (ImportError, ValueError, ArithmeticError, RuntimeError) as exc:
            raise RetrievalError("embedding_failed") from exc

    def _rank(self, scores: list[tuple[int, float]]) -> list[tuple[int, float]]:
        return sorted(scores, key=lambda item: (-item[1], self.chunks[item[0]].evidence_id))

    def retrieve(self, query: str, specialist: str | None, mode: Mode, top_k: int) -> list[Hit]:
        if mode not in MODES or not 1 <= top_k <= 20:
            raise ValueError("Invalid retrieval mode or top-k.")
        eligible = [i for i, chunk in enumerate(self.chunks) if specialist is None or specialist in chunk.specialties]
        tokens = Counter(terms(query))
        if not eligible or not tokens.keys() & self.vocabulary.keys():
            return []
        if mode == "dense":
            ranked = self._dense(tokens, eligible)
        elif mode in LEXICAL_MODES:
            ranked = self._sparse(tokens, eligible)
        else:
            fused = Counter()
            for ranking in (self._sparse(tokens, eligible), self._dense(tokens, eligible)):
                for rank, (pos, _) in enumerate(ranking, 1):
                    fused[pos] += 1 / (RRF_K + rank)
            ranked = self._rank(list(fused.items()))
        hits = []
        seen = set()
        for pos, score in ranked:
            chunk = self.chunks[pos]
            if chunk.text.casefold() in seen:
                continue
            if any(self._mostly_overlaps(chunk, hit.chunk) for hit in hits):
                continue
            seen.add(chunk.text.casefold())
            hits.append(Hit(chunk, score))
            if len(hits) == top_k:
                break
        return hits

    @staticmethod
    def _mostly_overlaps(first: Chunk, second: Chunk) -> bool:
        if first.source.document_id != second.source.document_id or first.section != second.section:
            return False
        overlap = min(first.end_word, second.end_word) - max(first.start_word, second.start_word)
        shorter = min(first.end_word - first.start_word, second.end_word - second.start_word)
        return 2 * overlap >= shorter
