"""Streaming local-only medical summary ingestion and a sealed SQLite BM25 index."""

import hashlib
import json
import sqlite3
from argparse import ArgumentParser
from contextlib import closing
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from app.kg.store import file_hash
from app.rag.corpus import Chunk, RetrievalError, Source, digest, normalized
from app.rag.index import Hit, terms
from app.registry import SPECIALIST_REGISTRY

SCHEMA = """
CREATE TABLE documents(id TEXT PRIMARY KEY, fingerprint TEXT UNIQUE, metadata TEXT NOT NULL);
CREATE TABLE chunks(rowid INTEGER PRIMARY KEY, evidence_id TEXT UNIQUE, document_id TEXT NOT NULL,
                    heading TEXT, start_word INTEGER, end_word INTEGER, body TEXT, roles TEXT,
                    FOREIGN KEY(document_id) REFERENCES documents(id));
CREATE VIRTUAL TABLE search USING fts5(title, heading, body, tokenize='unicode61');
CREATE TABLE roles(chunk_id INTEGER REFERENCES chunks(rowid), specialty TEXT, PRIMARY KEY(specialty, chunk_id));
CREATE TABLE duplicate_sources(document_id TEXT REFERENCES documents(id), metadata TEXT NOT NULL);
CREATE TABLE metadata(body TEXT NOT NULL);
"""
STRATEGIES = {"fixed", "overlap", "paragraph", "section"}
HOSTS = {"www.nhlbi.nih.gov", "www.niddk.nih.gov", "www.ninds.nih.gov", "medlineplus.gov"}
MAX_ROW_BYTES = 256_000
FIELDS = {"purpose", "id", "title", "publisher", "url", "accessed_on", "published_on", "revised_on",
          "rights", "local_processing", "external_processing", "specialties", "sections", "reviewed_on"}


@dataclass(frozen=True)
class IndexedChunk(Chunk):
    published_on: str | None
    revised_on: str | None
    reviewed_on: str | None

    def reference(self):
        return {**super().reference(), "published_on": self.published_on, "revised_on": self.revised_on,
                "reviewed_on": self.reviewed_on, "processing_scope": "local_only"}


def indexed_chunk(row):
    identifier, doc, heading, start, end, body, roles, sha, meta = row
    source = json.loads(meta)
    src = Source(doc, source["title"], source["publisher"], source["url"],
                 source["rights"], source["accessed_on"], sha)
    return IndexedChunk(identifier, src, heading, start, end, body, tuple(json.loads(roles)),
                        source["published_on"], source["revised_on"], source["reviewed_on"])


def unique_members(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Duplicate JSON members.")
    return data


def checked_document(value):
    if (not isinstance(value, dict) or set(value) != FIELDS or value["purpose"] != "medical_reference"
            or value["local_processing"] is not True or value["external_processing"] is not False):
        raise ValueError("Only reviewed local medical references are accepted.")
    from re import fullmatch
    if not isinstance(value["id"], str) or not fullmatch(r"[a-z0-9][a-z0-9-]{0,79}", value["id"]):
        raise ValueError("Invalid reference ID.")
    url = urlsplit(value["url"])
    if url.scheme != "https" or url.netloc not in HOSTS or url.query or url.fragment:
        raise ValueError("Use a reviewed canonical source URL.")
    for key in ("accessed_on", "published_on", "revised_on"):
        if value[key] is not None or key == "accessed_on":
            if date.fromisoformat(value[key]).isoformat() != value[key]:
                raise ValueError("Use an ISO full date.")
    review = value["reviewed_on"]
    if review is not None:
        candidate = review + "-01" if fullmatch(r"\d{4}-\d{2}", review) else review
        if date.fromisoformat(candidate).isoformat() != candidate:
            raise ValueError("Use an ISO date or YYYY-MM for review dates.")
    if not isinstance(value["specialties"], list) or not value["specialties"] or set(value["specialties"]) - SPECIALIST_REGISTRY.keys():
        raise ValueError("Invalid specialty assignments.")
    if not all(isinstance(value[key], str) and normalized(value[key]) for key in ("title", "publisher", "rights")):
        raise ValueError("Attribution and rights are required.")
    if not isinstance(value["sections"], list) or not value["sections"]:
        raise ValueError("Sections are required.")
    seen = set()
    sections = []
    for section in value["sections"]:
        if set(section) != {"heading", "paragraphs"}:
            raise ValueError("Unexpected section fields.")
        title = normalized(section["heading"])
        if not title or title in seen or not isinstance(section["paragraphs"], list) or not section["paragraphs"]:
            raise ValueError("Supply unique section headings and complete paragraphs.")
        seen.add(title)
        paras = [normalized(paragraph) for paragraph in section["paragraphs"]]
        if any(not paragraph or len(paragraph.split()) > 240 or any(ord(c) < 32 for c in paragraph) for paragraph in paras):
            raise ValueError("Invalid or oversize paragraph requires review.")
        sections.append((title, paras))
    return {**value, "specialties": sorted(set(value["specialties"])), "sections": sections}


def windows(paragraphs, strategy, words):
    if strategy in {"fixed", "overlap"}:
        tokens = " ".join(paragraphs).split()
        step = words if strategy == "fixed" else words - words // 5
        for start in range(0, len(tokens), step):
            end = min(start + words, len(tokens))
            yield start, end, " ".join(tokens[start:end])
            if end == len(tokens):
                break
        return
    start = count = 0
    batch = []
    for paragraph in paragraphs:
        length = len(paragraph.split())
        if batch and (strategy == "paragraph" or length + count > words):
            yield start, start + count, " ".join(batch)
            start += count
            batch, count = [], 0
        batch.append(paragraph)
        count += length
    if batch:
        yield start, start + count, " ".join(batch)


def build(inputs, artifact, version, strategy="section", words=85):
    if strategy not in STRATEGIES or type(words) is not int or not 20 <= words <= 240 or not version.strip():
        raise ValueError("Invalid index version or chunking configuration.")
    seal = artifact.with_suffix(artifact.suffix + ".sha256")
    if artifact.exists() or seal.exists():
        raise FileExistsError("Choose a new index path.")
    counts = {"documents": 0, "chunks": 0, "duplicate_documents": 0, "invalid_records": 0}
    hashes = []
    with TemporaryDirectory(dir=artifact.parent) as directory:
        index_path = Path(directory) / "index.sqlite"
        with closing(sqlite3.connect(index_path)) as db:
            db.executescript(SCHEMA)
            db.execute("PRAGMA foreign_keys=ON")
            for source in inputs:
                fingerprint = hashlib.sha256()
                records = 0
                with source.open("rb") as stream:
                    while line := stream.readline(MAX_ROW_BYTES + 1):
                        if len(line) > MAX_ROW_BYTES:
                            raise ValueError("Input record exceeds its byte limit.")
                        fingerprint.update(line)
                        records += 1
                        try:
                            doc = checked_document(json.loads(line, object_pairs_hook=unique_members))
                            content = digest(normalized(" ".join(p for _, group in doc["sections"] for p in group)))
                            existing = db.execute("SELECT fingerprint FROM documents WHERE id=?", (doc["id"],)).fetchone()
                            if existing and existing[0] != content:
                                raise ValueError("A stable document ID has conflicting content.")
                            metadata = {k: v for k, v in doc.items() if k != "sections"}
                            cursor = db.execute("INSERT OR IGNORE INTO documents VALUES (?, ?, ?)",
                                                (doc["id"], content, json.dumps(metadata)))
                            if not cursor.rowcount:
                                canonical, earlier = db.execute(
                                    "SELECT id,metadata FROM documents WHERE fingerprint=?", (content,)
                                ).fetchone()
                                db.execute("INSERT INTO duplicate_sources VALUES (?, ?)", (canonical, json.dumps(metadata)))
                                merged = sorted(set(json.loads(earlier)["specialties"]) | set(doc["specialties"]))
                                db.execute("UPDATE chunks SET roles=? WHERE document_id=?", (json.dumps(merged), canonical))
                                roles = [(role, canonical) for role in merged]
                                db.executemany("INSERT OR IGNORE INTO roles SELECT rowid,? FROM chunks WHERE document_id=?", roles)
                                earlier = json.loads(earlier)
                                earlier["specialties"] = merged
                                db.execute("UPDATE documents SET metadata=? WHERE id=?", (json.dumps(earlier), canonical))
                                counts["duplicate_documents"] += 1
                                continue
                        except (TypeError, ValueError, KeyError, AttributeError) as exc:
                            counts["invalid_records"] += 1
                            raise ValueError(f"Invalid input record {records} in {source.name}: {exc}") from None
                        counts["documents"] += 1
                        for heading, paragraphs in doc["sections"]:
                            for start, end, text in windows(paragraphs, strategy, words):
                                evidence_id = "ev-" + digest((doc["id"], heading, start, end, text))[:24]
                                chunk = db.execute("INSERT INTO chunks VALUES (NULL, ?, ?, ?, ?, ?, ?, ?)",
                                                   (evidence_id, doc["id"], heading, start, end, text,
                                                    json.dumps(doc["specialties"]))).lastrowid
                                db.execute("INSERT INTO search(rowid,title,heading,body) VALUES (?, ?, ?, ?)",
                                           (chunk, doc["title"], heading, text))
                                db.executemany("INSERT INTO roles VALUES (?, ?)", ((chunk, role) for role in doc["specialties"]))
                                counts["chunks"] += 1
                        if records % 512 == 0:
                            db.commit()
                hashes.append({"file": source.name, "sha256": fingerprint.hexdigest(), "records": records})
            if not counts["chunks"]:
                raise ValueError("No reference chunks found.")
            manifest = {"index_format": "sqlite-fts5-v1", "corpus_version": version,
                        "retrieval_mode": "sqlite-fts5-bm25", "chunking": strategy, "words": words,
                        "inputs": hashes, **counts}
            db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(manifest),))
            db.commit()
        index_hash = file_hash(index_path)
        check = Path(directory) / "sha256"
        check.write_text(index_hash + "\n", encoding="ascii")
        artifact.hardlink_to(index_path)
        try:
            seal.hardlink_to(check)
        except OSError:
            artifact.unlink()
            raise
    return {**manifest, "artifact_sha256": index_hash, "artifact_bytes": artifact.stat().st_size}


class PersistentTextIndex:
    def __init__(self, path):
        self.path = path
        try:
            self.artifact_sha256 = path.with_suffix(path.suffix + ".sha256").read_text(encoding="ascii").strip()
            if file_hash(path) != self.artifact_sha256:
                raise ValueError("Checksum mismatch.")
            with closing(self.connect()) as db:
                self.manifest = json.loads(db.execute("SELECT body FROM metadata").fetchone()[0])
                if self.manifest["index_format"] != "sqlite-fts5-v1":
                    raise ValueError("Unknown index format.")
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError) as exc:
            raise RetrievalError("persistent_index_invalid") from exc

    def connect(self):
        return sqlite3.connect(self.path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)

    def provenance(self):
        return {**self.manifest, "artifact_sha256": self.artifact_sha256}

    def retrieve(self, query, role, mode, top_k, *, expired=None):
        from app.rag.index import LEXICAL_MODES
        if mode not in LEXICAL_MODES or not 1 <= top_k <= 20:
            raise RetrievalError("persistent_index_requires_lexical_mode")
        return self.rank_sparse(query, role, top_k, expired=expired)

    def rank_sparse(self, query, role, depth, *, expired=None):
        if type(depth) is not int or not 1 <= depth <= 100:
            raise ValueError("Invalid sparse candidate depth.")
        query_terms = list(dict.fromkeys(terms(query)))[:64]
        if not query_terms:
            return []
        expression = " OR ".join('"' + term + '"' for term in query_terms)
        try:
            with closing(self.connect()) as db:
                if expired is not None:
                    db.set_progress_handler(expired, 1000)
                rows = db.execute("""
                    SELECT c.evidence_id,c.document_id,c.heading,c.start_word,c.end_word,c.body,c.roles,
                           d.fingerprint,d.metadata,bm25(search, 2.0, 1.5, 1.0) AS rank
                    FROM search JOIN chunks c ON c.rowid=search.rowid JOIN documents d ON d.id=c.document_id
                    WHERE search MATCH ? AND (? IS NULL OR EXISTS
                      (SELECT 1 FROM roles r WHERE r.specialty=? AND r.chunk_id=c.rowid))
                    ORDER BY rank,c.evidence_id LIMIT ?
                """, (expression, role, role, depth))
                return [Hit(indexed_chunk(row[:-1]), -row[-1]) for row in rows]
        except (ValueError, sqlite3.Error) as exc:
            raise RetrievalError("persistent_retrieval_failed") from exc


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--strategy", choices=sorted(STRATEGIES), default="section")
    parser.add_argument("--words", type=int, default=85)
    args = parser.parse_args()
    try:
        print(json.dumps(build(args.inputs, args.artifact, args.version, args.strategy, args.words), indent=2))
    except (KeyError, TypeError, ValueError, OSError, sqlite3.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
