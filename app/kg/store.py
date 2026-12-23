"""Ingest PrimeKG CSV rows into a local, read-only-at-query-time SQLite index."""

import csv
import hashlib
import json
import re
import sqlite3
import unicodedata
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from app.rag.corpus import digest

COLUMNS = ("relation", "display_relation", *(
    f"{side}_{field}" for side in ("x", "y") for field in ("index", "id", "type", "name", "source")
))
NODE_FIELDS = ("key", "native_id", "type", "name", "namespace", "primekg_index")
SCHEMA = """
CREATE TABLE nodes(key TEXT PRIMARY KEY, native_id TEXT, type TEXT, name TEXT, namespace TEXT, primekg_index TEXT);
CREATE TABLE edges(id TEXT PRIMARY KEY, source TEXT REFERENCES nodes(key), target TEXT REFERENCES nodes(key),
                   relation TEXT, display TEXT);
CREATE TABLE terms(term TEXT, node TEXT REFERENCES nodes(key), priority INTEGER, PRIMARY KEY(term, node));
CREATE TABLE metadata(json TEXT NOT NULL);
CREATE INDEX from_node ON edges(source, relation, id);
CREATE INDEX to_node ON edges(target, relation, id);
"""
GRAPH_FORMAT = 1
TERM_KINDS = ("exact", "alias", "synonym")


class GraphError(ValueError):
    """Graph failure with a diagnostic safe to include in run metadata."""


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


def file_hash(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@dataclass(frozen=True)
class Dataset:
    name: str
    version: str
    source: str
    license: str
    kind: str

    def __post_init__(self):
        if self.kind not in {"actual", "synthetic"} or not self.source.startswith("https://"):
            raise ValueError("Supply an HTTPS dataset source and actual or synthetic provenance.")
        if any(not isinstance(value, str) or not value.strip() or len(value) > 400
               for value in asdict(self).values()):
            raise ValueError("Dataset provenance fields are required and bounded.")


def _node(row: dict, side: str) -> tuple[str, ...]:
    native_id, kind, name, namespace, index = (
        row[f"{side}_{field}"].strip() for field in ("id", "type", "name", "source", "index")
    )
    if not re.fullmatch(r"[a-z][a-z0-9_/]{0,63}", kind) or not index.isascii() or not index.isdecimal():
        raise ValueError("Invalid node type or index.")
    if not all(0 < len(value) <= 500 and value.isprintable() for value in (native_id, name, namespace)):
        raise ValueError("Invalid node fields.")
    return digest((kind, namespace, native_id)), native_id, kind, name, namespace, index


def _insert_term(db, term, node, priority):
    key = normalize(term)
    if key and len(key.split()) <= 8:
        db.execute("""
            INSERT INTO terms VALUES (?, ?, ?)
            ON CONFLICT(term, node) DO UPDATE SET priority=min(priority, excluded.priority)
        """, (key, node, priority))


def _load_aliases(db, path):
    if path is None:
        return None, 0
    if path.stat().st_size > 1_000_000:
        raise GraphError("graph_aliases_invalid")
    try:
        aliases = json.loads(path.read_bytes())
        if not isinstance(aliases, list):
            raise ValueError
        for entry in aliases:
            key = digest(tuple(entry[field] for field in ("type", "namespace", "native_id")))
            term, match = entry["term"], entry["kind"]
            if match not in {"alias", "synonym"} or not isinstance(term, str) or not 0 < len(term) <= 200:
                raise ValueError
            if not 1 <= len(normalize(term).split()) <= 8 or db.execute(
                "SELECT 1 FROM nodes WHERE key = ?", (key,),
            ).fetchone() is None:
                raise ValueError
            _insert_term(db, term, key, TERM_KINDS.index(match))
    except (ValueError, TypeError, KeyError):
        raise GraphError("graph_aliases_invalid") from None
    return file_hash(path), len(aliases)


def _ingest(db, path, dataset, aliases, relations, provenance=None):
    counts = dict(input_rows=0, invalid_rows=0, filtered_rows=0, duplicate_edges=0,
                  node_name_variants=0, node_index_conflicts=0)
    seen_indexes = set()
    db.executescript(SCHEMA)
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        if rows.fieldnames is None or not set(COLUMNS) <= set(rows.fieldnames) or len(set(rows.fieldnames)) != len(rows.fieldnames):
            raise GraphError("graph_schema_invalid")
        for row in rows:
            counts["input_rows"] += 1
            try:
                if None in row or any(row[column] is None for column in COLUMNS):
                    raise ValueError
                relation, display = row["relation"].strip(), row["display_relation"].strip()
                if not re.fullmatch(r"[a-z][a-z0-9_ -]{0,63}", relation) or not 0 < len(display) <= 200 or not display.isprintable():
                    raise ValueError
                subject, object_ = _node(row, "x"), _node(row, "y")
            except ValueError:
                counts["invalid_rows"] += 1
                continue
            seen_indexes.update((subject[-1], object_[-1]))
            if relations and relation not in relations:
                counts["filtered_rows"] += 1
                continue
            for node in (subject, object_):
                cursor = db.execute("INSERT OR IGNORE INTO nodes VALUES (?, ?, ?, ?, ?, ?)", node)
                if cursor.rowcount:
                    _insert_term(db, node[3], node[0], 0)
                else:
                    name, index = db.execute("SELECT name, primekg_index FROM nodes WHERE key=?", (node[0],)).fetchone()
                    if name != node[3]:
                        counts["node_name_variants"] += 1
                        _insert_term(db, node[3], node[0], 1)
                    if index != node[-1]:
                        counts["node_index_conflicts"] += 1
            edge_id = "kg-" + digest((subject[0], object_[0], relation, display))[:24]
            cursor = db.execute("INSERT OR IGNORE INTO edges VALUES (?, ?, ?, ?, ?)",
                                (edge_id, subject[0], object_[0], relation, display))
            counts["duplicate_edges"] += cursor.rowcount == 0
    aliases_hash, alias_count = _load_aliases(db, aliases)
    node_count = db.execute("SELECT count(*) FROM nodes").fetchone()[0]
    edge_count = db.execute("SELECT count(*) FROM edges").fetchone()[0]
    if not edge_count:
        raise GraphError("graph_no_valid_edges")
    manifest = {
        "format_version": GRAPH_FORMAT, "dataset": asdict(dataset), "dataset_sha256": file_hash(path),
        "sqlite_build_version": sqlite3.sqlite_version,
        "aliases_sha256": aliases_hash, "aliases_count": alias_count,
        "input_distinct_node_indexes": len(seen_indexes), **counts,
        "node_count": node_count, "edge_count": edge_count,
        "node_types": [row[0] for row in db.execute("SELECT DISTINCT type FROM nodes ORDER BY type")],
        "relation_types": [row[0] for row in db.execute("SELECT DISTINCT relation FROM edges ORDER BY relation")],
        "selected_relations": sorted(relations),
    }
    if provenance is not None:
        manifest["parent_provenance"] = provenance
    db.execute("INSERT INTO metadata VALUES (?)", (json.dumps(manifest, sort_keys=True),))
    db.commit()
    return manifest


def build_graph(csv_path: Path, output: Path, dataset: Dataset, *, aliases=None, relations=(), provenance=None) -> dict:
    seal = output.with_suffix(output.suffix + ".sha256")
    if output.exists() or seal.exists():
        raise GraphError("graph_output_exists")
    try:
        with TemporaryDirectory(dir=output.parent) as directory:
            artifact = Path(directory) / "graph.sqlite"
            checksum = Path(directory) / "sha256"
            with closing(sqlite3.connect(artifact)) as db:
                db.execute("PRAGMA foreign_keys=ON")
                manifest = _ingest(db, csv_path, dataset, aliases, set(relations), provenance)
            sha = file_hash(artifact)
            checksum.write_text(sha + "\n", encoding="ascii")
            # Hard links publish complete files without overwriting an existing artifact.
            output.hardlink_to(artifact)
            try:
                seal.hardlink_to(checksum)
            except OSError:
                output.unlink()
                raise
            return {**manifest, "artifact_sha256": sha}
    except GraphError:
        raise
    except FileNotFoundError:
        raise GraphError("graph_build_file_missing") from None
    except (OSError, csv.Error, UnicodeError, sqlite3.Error):
        raise GraphError("graph_build_failed") from None


class GraphStore:
    def __init__(self, artifact: Path):
        self.db = None
        try:
            seal = artifact.with_suffix(artifact.suffix + ".sha256")
            with seal.open("r", encoding="ascii") as handle:
                expected = handle.read(66).strip()
            if not re.fullmatch(r"[0-9a-f]{64}", expected) or file_hash(artifact) != expected:
                raise GraphError("graph_integrity_failed")
            self.db = sqlite3.connect(artifact.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
            self.db.execute("PRAGMA trusted_schema=OFF")
            payload = self.db.execute("SELECT json FROM metadata").fetchone()
            manifest = json.loads(payload[0])
            if manifest["format_version"] != GRAPH_FORMAT:
                raise GraphError("graph_format_unsupported")
            self.manifest = {**manifest, "artifact_sha256": expected}
        except FileNotFoundError:
            self.close()
            raise GraphError("graph_missing") from None
        except (sqlite3.Error, TypeError, KeyError, ValueError, OSError) as exc:
            self.close()
            if isinstance(exc, GraphError):
                raise
            raise GraphError("graph_invalid") from None

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None

    def terms(self, phrases, node_types, priorities, *, limit=2):
        keys = sorted(phrases)
        matches = {}
        for i in range(0, len(keys), 200):
            batch = keys[i:i + 200]
            placeholders = ", ".join("?" for _ in batch)
            allowed = ", ".join("?" for _ in node_types)
            methods = ", ".join("?" for _ in priorities)
            rows = self.db.execute(f"""
                SELECT t.term, n.key, n.type, t.priority
                FROM terms t JOIN nodes n ON n.key = t.node
                WHERE t.term IN ({placeholders}) AND n.type IN ({allowed}) AND t.priority IN ({methods})
                ORDER BY t.term, t.priority, n.key
            """, (*batch, *node_types, *priorities))
            for term, key, kind, priority in rows:
                if len(matches.setdefault(term, [])) < limit:
                    matches[term].append((key, kind, priority))
        return matches

    def resolutions(self, identifiers):
        keys = sorted(set(identifiers))
        resolved = []
        for i in range(0, len(keys), 200):
            batch = keys[i:i + 200]
            placeholders = ", ".join("?" for _ in batch)
            for row in self.db.execute(f"SELECT * FROM nodes WHERE key IN ({placeholders}) ORDER BY key", batch):
                resolved.append(dict(zip(NODE_FIELDS, row, strict=True)))
        return resolved

    def has_edges(self, identifiers):
        keys = sorted(set(identifiers))
        for i in range(0, len(keys), 200):
            batch = keys[i:i + 200]
            placeholders = ", ".join("?" for _ in batch)
            count = self.db.execute(f"SELECT count(*) FROM edges WHERE id IN ({placeholders})", batch).fetchone()[0]
            if count != len(batch):
                return False
        return True

    def neighbors(self, node, relations, direction, limit, *, target_nodes=()):
        allowed = ", ".join("?" for _ in relations)
        predicate = {"out": "e.source = ?", "in": "e.target = ?", "both": "(e.source = ? OR e.target = ?)"}[direction]
        fields = ", ".join(f"{side}.{field}" for side in ("src", "dst") for field in NODE_FIELDS)
        parameters = (node, node) if direction == "both" else (node,)
        if target_nodes:
            targets = ", ".join("?" for _ in target_nodes)
            predicate = f"({predicate}) AND (CASE WHEN e.source=? THEN e.target ELSE e.source END IN ({targets}))"
            parameters = (*parameters, node, *target_nodes)
        for row in self.db.execute(f"""
            SELECT e.id, e.relation, e.display, {fields}
            FROM edges e JOIN nodes src ON e.source = src.key JOIN nodes dst ON e.target = dst.key
            WHERE {predicate} AND e.relation IN ({allowed})
            ORDER BY e.relation, e.id LIMIT ?
        """, (*parameters, *relations, limit)):
            yield {
                "evidence_id": row[0], "relation": row[1], "display_relation": row[2],
                "source_node": dict(zip(NODE_FIELDS, row[3:9], strict=True)),
                "target_node": dict(zip(NODE_FIELDS, row[9:15], strict=True)),
            }
