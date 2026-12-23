"""Local BGE worker client and a sealed exact cosine index."""
import argparse
from contextlib import closing
from dataclasses import dataclass
import json
import os
from pathlib import Path
from selectors import DefaultSelector, EVENT_READ
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np

from app.kg.store import file_hash
from .bge_worker import DIMENSIONS, INSTRUCTION, MAX_BATCH, MAX_TOKENS
from .corpus import RetrievalError, digest, normalized, read_json
from .index import Hit
from .persistent import PersistentTextIndex, indexed_chunk
from .relevance import RelevancePolicy, eligible

MODEL = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
PINNED = {
    "model.safetensors": "3c9f31665447c8911517620762200d2245a2518d6e7208acc78cd9db317e21ad",
    "config.json": "3992bf890728a92476c700e6e657fd696eb94160",
    "tokenizer.json": "688882a79f44442ddc1f60d70334a7ff5df0fb47",
    "tokenizer_config.json": "37fca74771bc76a8e01178ce3a6055a0995f8093",
}
MAX_ROWS = 20_000
MODES = {"bge_dense", "bge_hybrid"}
WORKER = Path(__file__).with_name("bge_worker.py")
FORMAT = "bge-exact-v1"


@dataclass(frozen=True)
class DenseConfig:
    python: Path
    model: Path
    index: Path
    threads: int = 2
    depth: int = 12
    rrf_k: int = 60
    min_cosine: float = 0.40
    relevance: RelevancePolicy | None = None
    isolate_network: bool = False

    def __post_init__(self):
        if (not 1 <= self.threads <= 8 or not 1 <= self.depth <= 100 or not 1 <= self.rrf_k <= 1000
                or not 0 <= self.min_cosine < 1):
            raise ValueError("Invalid local BGE configuration.")


def fingerprint(path):
    from hashlib import sha1

    hashes = {}
    for name, expected in PINNED.items():
        file = path / name
        hashes[name] = file_hash(file)
        identity = (hashes[name] if len(expected) == 64 else
                    sha1(f"blob {file.stat().st_size}\0".encode() + file.read_bytes()).hexdigest())
        if identity != expected:
            raise ValueError("Pinned model file failed integrity check.")
    return {"model": MODEL, "revision": REVISION, "files_sha256": hashes, "worker_sha256": file_hash(WORKER),
            "pooling": "cls", "dimensions": DIMENSIONS, "norm": "l2", "max_tokens": MAX_TOKENS,
            "query_instruction": INSTRUCTION}


class Worker:
    def __init__(self, config):
        self.config = config
        self.process = None
        self.buffer = b""
        self.runtime = None
        self.peak_resident_kib = 0

    def _receive(self, deadline):
        with DefaultSelector() as selector:
            selector.register(self.process.stdout, EVENT_READ)
            while b"\n" not in self.buffer:
                if not selector.select(max(0, deadline - monotonic())):
                    raise RetrievalError("bge_worker_timeout")
                chunk = os.read(self.process.stdout.fileno(), 65536)
                if not chunk or len(self.buffer) + len(chunk) > 1_100_000:
                    raise RetrievalError("bge_worker_protocol_failed")
                self.buffer += chunk
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def encode(self, texts, query, timeout=30):
        deadline = monotonic() + timeout
        try:
            if self.process is None:
                env = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_HUB_DISABLE_TELEMETRY": "1",
                       "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": str(self.config.threads),
                       "OPENBLAS_NUM_THREADS": str(self.config.threads), "HF_HUB_DISABLE_XET": "1"}
                command = [str(self.config.python.absolute()), "-I", "-u", str(WORKER),
                           str(self.config.model.absolute()), str(self.config.threads)]
                if self.config.isolate_network:
                    venv = str(self.config.python.absolute().parent.parent)
                    model = str(self.config.model.absolute())
                    command = ["/usr/bin/bwrap", "--die-with-parent", "--unshare-user", "--unshare-net",
                               "--unshare-pid", "--ro-bind", "/usr", "/usr", "--ro-bind", "/lib", "/lib",
                               "--ro-bind", "/lib64", "/lib64", "--dev", "/dev", "--proc", "/proc",
                               "--tmpfs", "/tmp", "--chdir", "/tmp", "--ro-bind", venv, venv,
                               "--ro-bind", model, model, "--ro-bind", str(WORKER), str(WORKER), "--", *command]
                self.process = subprocess.Popen(command,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
                self.runtime = self._receive(deadline)
                if self.runtime.get("ready") is not True:
                    raise RetrievalError("bge_worker_not_ready")
            body = json.dumps({"texts": texts, "query": query}).encode() + b"\n"
            if len(body) > 1_100_000:
                raise ValueError("Oversize embedding request.")
            self.process.stdin.write(body)
            self.process.stdin.flush()
            result = self._receive(deadline)
            if self.config.isolate_network:
                from app.local_llm import _process_rss

                _, peak = _process_rss(self.process.pid)
                self.peak_resident_kib = max(self.peak_resident_kib, peak)
            vectors = np.asarray(result["vectors"], dtype=np.float32)
            truncation = result["truncated"]
            if (vectors.shape != (len(texts), DIMENSIONS) or not np.isfinite(vectors).all()
                    or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
                    or len(truncation) != len(texts)):
                raise ValueError("Unexpected embedding response.")
            return vectors, truncation, result["token_counts"]
        except (OSError, KeyError, TypeError, ValueError, RetrievalError) as exc:
            self.close()
            if isinstance(exc, RetrievalError):
                raise
            raise RetrievalError("bge_worker_failed") from exc

    def close(self):
        if self.process is not None:
            self.process.kill()
            self.process.communicate()
            self.process = None
            self.buffer = b""

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def chunks_from(index):
    with closing(index.connect()) as db:
        rows = db.execute("""
            SELECT c.evidence_id,c.document_id,c.heading,c.start_word,c.end_word,c.body,c.roles,
                   d.fingerprint,d.metadata FROM chunks c JOIN documents d ON d.id=c.document_id
            ORDER BY c.evidence_id LIMIT ?
        """, (MAX_ROWS + 1,)).fetchall()
    if not rows or len(rows) > MAX_ROWS:
        raise RetrievalError("bge_corpus_bounds")
    return [indexed_chunk(row) for row in rows]


def seal(index_dir):
    return digest({name: file_hash(index_dir / name) for name in ("manifest.json", "vectors.npy")})


def build(text_path, config, batch_size=8):
    if not 1 <= batch_size <= MAX_BATCH:
        raise ValueError("Invalid batch size.")
    if config.index.exists():
        raise FileExistsError(config.index)
    start = monotonic()
    model = fingerprint(config.model)
    index = PersistentTextIndex(text_path)
    chunks = chunks_from(index)
    documents = [normalized(f"{c.source.title}\n{c.section}\n{c.text}") for c in chunks]
    unique = list(dict.fromkeys(documents))
    vectors_by_text = {}
    truncation = []
    encode_start = monotonic()
    with Worker(config) as worker:
        for offset in range(0, len(unique), batch_size):
            texts = unique[offset:offset + batch_size]
            vectors, clipped, _ = worker.encode(texts, False)
            truncation.extend(text for text, was_clipped in zip(texts, clipped) if was_clipped)
            vectors_by_text.update(zip(texts, vectors, strict=True))
        runtime = worker.runtime
    embed_seconds = monotonic() - encode_start
    manifest = {"format": FORMAT, "model": model, "runtime": runtime, "threads": config.threads,
                "batch_size": batch_size, "text_artifact_sha256": index.artifact_sha256,
                "corpus_version": index.manifest["corpus_version"], "chunk_ids": [c.evidence_id for c in chunks],
                "unique_inputs": len(unique), "truncated_chunks": [c.evidence_id for c, text in zip(chunks, documents)
                                                                   if text in truncation]}
    with TemporaryDirectory(dir=config.index.parent) as parent:
        staged = Path(parent) / "index"
        staged.mkdir()
        np.save(staged / "vectors.npy", np.stack([vectors_by_text[text] for text in documents]), allow_pickle=False)
        (staged / "manifest.json").write_text(json.dumps(manifest, sort_keys=True) + "\n")
        signature = seal(staged)
        (staged / "sha256").write_text(signature + "\n")
        staged.rename(config.index)
    return {"chunks": len(chunks), "unique_inputs": len(unique), "encoding_seconds": embed_seconds,
            "total_seconds": monotonic() - start, "artifact_sha256": signature,
            "truncated_chunks": manifest["truncated_chunks"],
            "artifact_bytes": sum(p.stat().st_size for p in config.index.iterdir())}


def fuse(sparse, dense, k):
    ranks = {}
    hits = {}
    for name, component in (("sparse", sparse), ("dense", dense)):
        for position, hit in enumerate(component, 1):
            evidence_id = hit.chunk.evidence_id
            hits[evidence_id] = hit
            ranks.setdefault(evidence_id, {}).update({f"{name}_rank": position, f"{name}_score": hit.score})
    if not sparse or not dense:
        return (dense or sparse), ranks
    scores = {key: sum(1/(k+entry[field]) for field in ("sparse_rank", "dense_rank") if field in entry)
              for key, entry in ranks.items()}
    return [Hit(hits[i].chunk, scores[i]) for i in sorted(scores, key=lambda i: (-scores[i], i))], ranks


class DenseIndex:
    def __init__(self, index, config):
        self.index, self.config = index, config
        self.worker = Worker(config)
        self.last_ranking = {}
        try:
            self.manifest = read_json(config.index / "manifest.json", 2_000_000)
            expected_file_bytes = len(self.manifest["chunk_ids"]) * DIMENSIONS * 4
            vector_path = config.index / "vectors.npy"
            if expected_file_bytes > MAX_ROWS * DIMENSIONS * 4 or not expected_file_bytes <= vector_path.stat().st_size <= expected_file_bytes + 4096:
                raise ValueError("Vector file size mismatch.")
            self.artifact_sha256 = seal(config.index)
            if (self.artifact_sha256 != (config.index / "sha256").read_text().strip()
                    or self.manifest["format"] != FORMAT or self.manifest["model"] != fingerprint(config.model)
                    or self.manifest["text_artifact_sha256"] != index.artifact_sha256):
                raise ValueError("Dense index does not match its source.")
            self.chunks = chunks_from(index)
            if [chunk.evidence_id for chunk in self.chunks] != self.manifest["chunk_ids"]:
                raise ValueError("Dense chunk IDs do not match.")
            self.vectors = np.load(vector_path, mmap_mode="r", allow_pickle=False)
            if (self.vectors.shape != (len(self.chunks), DIMENSIONS) or self.vectors.dtype != np.float32
                    or not np.isfinite(self.vectors).all()
                    or not np.allclose(np.linalg.norm(self.vectors, axis=1), 1, atol=1e-5)):
                raise ValueError("Invalid dense vector dimensions or norms.")
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise RetrievalError("bge_index_invalid") from exc

    def provenance(self):
        return {**self.index.provenance(), "embedding": self.manifest["model"], "embedding_runtime": self.manifest["runtime"],
                "dense_artifact_sha256": self.artifact_sha256, "threads": self.config.threads,
                "candidate_depth": self.config.depth, "rrf_k": self.config.rrf_k, "min_cosine": self.config.min_cosine,
                **({"relevance_policy": self.config.relevance.metadata()} if self.config.relevance else {}),
                **({"embedding_peak_resident_kib": self.worker.peak_resident_kib, "embedding_network_isolated": True}
                   if self.config.isolate_network else {})}

    def retrieve(self, query, role, mode, top_k, *, timeout=10, expired=None, vector=None, truncated=False):
        if mode not in MODES:
            raise ValueError("Unsupported BGE mode.")
        self.last_ranking = {}
        if not query.strip():
            return []
        if vector is None:
            rows, clipping, _ = self.worker.encode([query], True, timeout=timeout)
            if self.worker.runtime != self.manifest["runtime"]:
                self.worker.close()
                raise RetrievalError("bge_runtime_mismatch")
            vector, truncated = rows[0], clipping[0]
        dense = self.rank_dense(vector, role, max(self.config.depth, top_k))
        sparse = (self.index.rank_sparse(query, role, max(self.config.depth, top_k), expired=expired)
                  if mode == "bge_hybrid" else [])
        ranked, ranks = fuse(sparse, dense, self.config.rrf_k)
        filtered = {}
        seen = set()
        final = []
        for hit in ranked:
            identifier = hit.chunk.evidence_id
            if self.config.relevance is not None:
                reason = eligible(self.config.relevance, query, hit.chunk, ranks[identifier])
                if reason:
                    filtered[identifier] = reason
                    continue
            text = normalized(hit.chunk.text).casefold()
            if text not in seen:
                seen.add(text)
                final.append(hit)
                if len(final) == top_k:
                    break
        self.last_ranking = {"query_truncated": truncated, "components": ranks,
                             "selected": [hit.chunk.evidence_id for hit in final]}
        if self.config.relevance is not None:
            self.last_ranking.update(filtered=filtered, abstained=not final)
        return final

    def rank_dense(self, vector, role, depth):
        values = self.vectors @ vector
        selected = [(i, float(score)) for i, score in enumerate(values)
                    if score >= self.config.min_cosine and (role is None or role in self.chunks[i].specialties)]
        return [Hit(self.chunks[i], score) for i, score in sorted(selected, key=lambda pair: (-pair[1], pair[0]))[:depth]]

    def close(self):
        self.worker.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("text", "python", "model", "index"):
        cli.add_argument(key, type=Path)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--batch-size", type=int, default=8)
    args = cli.parse_args()
    print(json.dumps(build(args.text, DenseConfig(args.python, args.model, args.index, args.threads), args.batch_size),
                     indent=2))
