"""Build a narrow PrimeKG candidate from selected, original directed links."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from app.kg.store import GraphStore, file_hash

EDGES = {
    "kg-0a9b98bd51d520a1d89fa80c",  # stroke disorder → Ischemic stroke
    "kg-153a813ca4c496c6dad083bf",  # gastric ulcer (disease) → Peptic ulcer
    "kg-54e8c04aefa1a33ffc2454fd",  # original reciprocal edge
}


def build_candidate(parent_path, full_path, output):
    if output.exists() or output.with_suffix(".sqlite.sha256").exists():
        raise FileExistsError(output)
    with closing(GraphStore(parent_path)) as parent, closing(GraphStore(full_path)) as full:
        placeholders = ",".join("?" for _ in EDGES)
        edges = full.db.execute(f"SELECT * FROM edges WHERE id IN ({placeholders}) ORDER BY id",
                                sorted(EDGES)).fetchall()
        if {r[0] for r in edges} != EDGES:
            raise ValueError("A pinned edge is missing from full PrimeKG.")
        with TemporaryDirectory(dir=output.parent) as tmp:
            target = Path(tmp) / "candidate.sqlite"
            with closing(sqlite3.connect(target)) as db:
                parent.db.backup(db)
                db.execute("PRAGMA foreign_keys=ON")
                for node in sorted({key for _, left, right, _, _ in edges for key in (left, right)}):
                    row = full.db.execute("SELECT * FROM nodes WHERE key=?", (node,)).fetchone()
                    db.execute("INSERT OR IGNORE INTO nodes VALUES (?,?,?,?,?,?)", row)
                    db.executemany("INSERT OR IGNORE INTO terms VALUES (?,?,?)",
                                   full.db.execute("SELECT * FROM terms WHERE node=? AND priority=0 ORDER BY term", (node,)))
                db.executemany("INSERT OR IGNORE INTO edges VALUES (?,?,?,?,?)", edges)
                manifest = dict(parent.manifest)
                del manifest["artifact_sha256"]
                manifest.update(dataset={**manifest["dataset"], "version": "2.1-medagentx-clinical-v2",
                                         "name": "PrimeKG clinical candidate v2"},
                                node_count=db.execute("SELECT count(*) FROM nodes").fetchone()[0],
                                edge_count=db.execute("SELECT count(*) FROM edges").fetchone()[0],
                                extension={"parent_sha256": parent.manifest["artifact_sha256"],
                                           "full_sha256": full.manifest["artifact_sha256"],
                                           "selected_source_edge_ids": sorted(EDGES),
                                           "terms": "publisher exact labels only"})
                db.execute("UPDATE metadata SET json=?", (json.dumps(manifest, sort_keys=True),))
                assert not db.execute("PRAGMA foreign_key_check").fetchall()
                db.commit()
            signature = file_hash(target)
            stamp = Path(tmp) / "sha256"
            stamp.write_text(signature + "\n")
            output.hardlink_to(target)
            try:
                output.with_suffix(".sqlite.sha256").hardlink_to(stamp)
            except OSError:
                output.unlink()
                raise
    return {**manifest, "artifact_sha256": signature}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("parent", "full", "output"):
        parser.add_argument(option, type=Path)
    args = parser.parse_args()
    print(json.dumps(build_candidate(args.parent, args.full, args.output), indent=2))
