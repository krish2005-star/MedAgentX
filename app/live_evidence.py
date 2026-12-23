"""A sealed, separately reviewed evidence package for the synthetic provider pilot."""

from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from app.kg.store import GraphStore, file_hash
from app.rag.corpus import read_json

VERSION = "medagentx-synthetic-provider-evidence-v1"
MAX_BYTES = 2_000_000
FILES = ("text.json", "graph.sqlite", "graph.sqlite.sha256", "permissions.json")
APPROVED_INVENTORY = Path(__file__).resolve().parents[1] / "data/phase13a/evidence-fingerprints.json"


def asset_hashes(directory):
    paths = [directory / name for name in FILES]
    if any(path.is_symlink() or path.stat().st_size > MAX_BYTES for path in paths):
        raise ValueError("Live evidence artifact is unavailable.")
    return {path.name: file_hash(path) for path in paths}


@dataclass(frozen=True)
class LiveEvidence:
    directory: Path
    hashes: dict[str, str]

    @property
    def text(self):
        return self.directory / "text.json"

    @property
    def graph(self):
        return self.directory / "graph.sqlite"

    def validate(self, retrieval, graph):
        if (retrieval is None or graph is None
                or retrieval.corpus_path != self.text or graph.artifact_path != self.graph
                or retrieval.index_path is not None or asset_hashes(self.directory) != self.hashes
                or self.hashes != read_json(APPROVED_INVENTORY, 8192)):
            raise ValueError("Live evidence is outside the approved scope.")
        corpus = read_json(self.text, MAX_BYTES)
        permissions = read_json(self.directory / "permissions.json", MAX_BYTES)
        if (corpus.get("version") != VERSION or permissions.get("scope") != VERSION
                or permissions.get("provider") != "gemini-developer-api"
                or permissions.get("purpose") != "synthetic-research-only"):
            raise ValueError("Live evidence permissions are unavailable.")
        items = corpus.get("documents", [])
        if (not items or any(item.get("external_processing") != "requires_stage_approval" for item in items)
                or sorted(item["id"] for item in items) != permissions.get("text_ids")):
            raise ValueError("Live text contains ineligible sources.")
        store = GraphStore(self.graph)
        try:
            edges = [row[0] for row in store.db.execute("SELECT id FROM edges ORDER BY id")]
            if (store.manifest["dataset"]["version"] != VERSION or not edges
                    or edges != permissions.get("graph_edge_ids")):
                raise ValueError("Live graph contains ineligible relationships.")
        finally:
            store.close()


@contextmanager
def snapshot(directory, expected):
    """Read each approved asset once and use only the private verified snapshot."""
    if set(expected) != set(FILES):
        raise ValueError("Live evidence approval has an invalid asset list.")
    with TemporaryDirectory(prefix="medagentx-live-evidence-") as scratch:
        target = Path(scratch)
        for name in FILES:
            path = directory / name
            if path.is_symlink():
                raise ValueError("Live evidence cannot use a symbolic link.")
            with path.open("rb") as file:
                data = file.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES or sha256(data).hexdigest() != expected[name]:
                raise ValueError("Live evidence asset fingerprint mismatch.")
            copy = target / name
            copy.write_bytes(data)
            copy.chmod(0o400)
        yield LiveEvidence(target, dict(expected))
