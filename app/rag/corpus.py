"""Ingestion and deterministic chunks for local evidence manifests."""

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from app.registry import SPECIALIST_REGISTRY

DEFAULT_CORPUS = Path(__file__).resolve().parents[2] / "data/evidence/development-v1.json"
MAX_MANIFEST_BYTES = 2_000_000


class RetrievalError(ValueError):
    """Retrieval failure with a safe, stable reason code."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(reason)


def digest(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def read_json(path: Path, limit: int) -> dict:
    with path.open("rb") as source:
        body = source.read(limit + 1)
    if len(body) > limit:
        raise ValueError("JSON artifact exceeds local size limit.")
    result = json.loads(body)
    if not isinstance(result, dict):
        raise ValueError("Expected a JSON object.")
    return result


@dataclass(frozen=True)
class Source:
    document_id: str
    title: str
    publisher: str
    url: str
    rights: str
    accessed_on: str
    document_sha256: str
    source_record_sha256: str | None = None
    source_identifiers: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True)
class Chunk:
    evidence_id: str
    source: Source
    section: str
    start_word: int
    end_word: int
    text: str
    specialties: tuple[str, ...]

    def reference(self) -> dict:
        result = {
            "evidence_id": self.evidence_id,
            "document_id": self.source.document_id,
            "title": self.source.title,
            "publisher": self.source.publisher,
            "url": self.source.url,
            "rights": self.source.rights,
            "accessed_on": self.source.accessed_on,
            "document_sha256": self.source.document_sha256,
            "section": self.section,
            "words": [self.start_word, self.end_word],
        }
        if self.source.source_record_sha256 is not None:
            result["source_record_sha256"] = self.source.source_record_sha256
        if self.source.source_identifiers:
            result["source_identifiers"] = dict(self.source.source_identifiers)
        return result


@dataclass(frozen=True)
class Corpus:
    version: str
    manifest_sha256: str
    sources: tuple[Source, ...]
    sections: tuple[tuple[Source, str, str, tuple[str, ...]], ...]


def load_corpus(path: Path = DEFAULT_CORPUS) -> Corpus:
    try:
        manifest = read_json(path, MAX_MANIFEST_BYTES)
        version = _required_text(manifest["version"], 100)
        rights = _required_text(manifest.get("rights", ""), 500)
        accessed_on = _required_text(manifest.get("accessed_on", ""), 50)
        sources = []
        sections = []
        seen_ids = set()
        seen_content = set()
        documents = manifest["documents"]
        if not isinstance(documents, list) or not 1 <= len(documents) <= 128:
            raise ValueError("Expected a small local corpus.")
        for document in documents:
            identifier = document["id"]
            if not isinstance(identifier, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", identifier):
                raise ValueError("Invalid document identifier.")
            if identifier in seen_ids:
                raise ValueError("Repeated document identifier.")
            seen_ids.add(identifier)
            title = _required_text(document["title"], 250)
            publisher = _required_text(document["publisher"], 250)
            url = _required_text(document["url"], 900)
            parsed = urlparse(url)
            if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError("Invalid source URL.")
            raw_roles = document["specialties"]
            if not isinstance(raw_roles, list) or not raw_roles or set(raw_roles) - SPECIALIST_REGISTRY.keys():
                raise ValueError("Invalid specialty tags.")
            roles = tuple(sorted(set(raw_roles)))
            raw_sections = document["sections"]
            if not isinstance(raw_sections, dict) or not raw_sections:
                raise ValueError("Empty document.")
            parts = {_required_text(label, 160): _required_text(body, 25_000)
                     for label, body in raw_sections.items()}
            if len(parts) != len(raw_sections):
                raise ValueError("Repeated normalized section labels.")
            # Retain identically worded sources with different specialty eligibility.
            fingerprint = digest((sorted(parts.values()), roles))
            if fingerprint in seen_content:
                continue
            seen_content.add(fingerprint)
            source = Source(
                identifier, title, publisher, url, _required_text(document.get("rights", rights), 500),
                _required_text(document.get("accessed_on", accessed_on), 50), digest(parts),
                _optional_digest(document.get("source_record_sha256")),
                _optional_identifiers(document.get("source_identifiers")),
            )
            sources.append(source)
            sections.extend((source, label, body, roles) for label, body in sorted(parts.items()))
        return Corpus(version, digest(manifest), tuple(sources), tuple(sections))
    except FileNotFoundError:
        raise RetrievalError("corpus_missing") from None
    except (KeyError, OSError, TypeError, ValueError, AttributeError, RecursionError):
        raise RetrievalError("corpus_invalid") from None


def _required_text(value: str, limit: int) -> str:
    if not isinstance(value, str) or len(value) > limit:
        raise ValueError("Invalid source text.")
    value = normalized(value)
    if not value or len(value) > limit:
        raise ValueError("Invalid source text.")
    return value


def _optional_digest(value):
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Invalid source-record fingerprint.")
    return value


def _optional_identifiers(value):
    if value is None:
        return ()
    if (not isinstance(value, dict) or len(value) > 8
            or any(not isinstance(key, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", key)
                   or not isinstance(item, str) or not item or len(item) > 200
                   for key, item in value.items())):
        raise ValueError("Invalid source identifiers.")
    return tuple(sorted(value.items()))


def chunk_corpus(corpus: Corpus, size: int, overlap: int) -> tuple[Chunk, ...]:
    if size < 1 or not 0 <= overlap < size:
        raise ValueError("Invalid chunk size or overlap.")
    result = []
    for source, label, body, roles in corpus.sections:
        words = body.split()
        start = 0
        while start < len(words):
            end = min(start + size, len(words))
            if end < len(words):
                for candidate in range(end, start + max(overlap, size // 2), -1):
                    if words[candidate - 1].rstrip(')"\'').endswith((".", "!", "?")):
                        end = candidate
                        break
            body_text = " ".join(words[start:end])
            identifier = digest((source.document_id, label, start, end, body_text))
            result.append(Chunk(f"ev-{identifier[:24]}", source, label, start, end, body_text, roles))
            if len(result) > 256:
                raise RetrievalError("corpus_too_large")
            if end == len(words):
                break
            start = end - overlap
    return tuple(result)
