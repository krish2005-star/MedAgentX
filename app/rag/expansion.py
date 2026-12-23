"""Build a versioned local knowledge manifest from a reviewed NIH summary pack."""

import json
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from .corpus import DEFAULT_CORPUS, MAX_MANIFEST_BYTES, chunk_corpus, digest, load_corpus, read_json
from .index import IndexConfig

BASE_FIELDS = {"id", "title", "publisher", "url", "specialties", "sections"}
SOURCE_PUBLISHERS = {
    "www.nhlbi.nih.gov": "NHLBI, NIH",
    "www.niddk.nih.gov": "NIDDK, NIH",
    "www.ninds.nih.gov": "NINDS, NIH",
}
RIGHTS = "Original MedAgentX factual summary of a cited NIH page. No copied article text or third-party assets."


def build_manifest(pack_path: Path, output: Path):
    baseline = read_json(DEFAULT_CORPUS, MAX_MANIFEST_BYTES)
    pack = read_json(pack_path, MAX_MANIFEST_BYTES)
    if set(pack) != {"kind", "version", "accessed_on", "documents"} or pack["kind"] != "medical_reference_summaries":
        raise ValueError("A dedicated medical reference summary pack is required.")
    if not isinstance(pack["documents"], list) or not pack["documents"] or pack["version"] == baseline["version"]:
        raise ValueError("Supply new source summaries and a distinct corpus version.")
    documents = []
    for document in pack["documents"]:
        if not isinstance(document, dict) or set(document) != BASE_FIELDS:
            raise ValueError("Reference descriptors cannot contain cases, answers, annotations or other fields.")
        url = urlsplit(document["url"])
        if (url.netloc not in SOURCE_PUBLISHERS or url.scheme != "https" or url.query or url.fragment
                or document["publisher"] != SOURCE_PUBLISHERS[url.netloc]
                or not url.path.startswith(("/health/", "/health-information/"))):
            raise ValueError("Use a canonical, approved NIH source URL and its publisher.")
        documents.append(document)
    manifest = {
        "version": pack["version"], "rights": RIGHTS, "accessed_on": pack["accessed_on"],
        "baseline_sha256": digest(baseline), "source_pack_sha256": digest(pack),
        "documents": [
            {**document, "rights": document.get("rights", baseline["rights"]),
             "accessed_on": document.get("accessed_on", baseline["accessed_on"])}
            for document in baseline["documents"]
        ] + documents,
    }
    encoded = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    with TemporaryDirectory() as directory:
        staged = Path(directory) / "corpus.json"
        staged.write_text(encoded, encoding="utf-8")
        corpus = load_corpus(staged)
        chunks = chunk_corpus(corpus, IndexConfig().chunk_words, IndexConfig().overlap_words)
        if len(corpus.sources) != len(manifest["documents"]):
            raise ValueError("Duplicate reference content requires review.")
    with output.open("x", encoding="utf-8") as file:
        file.write(encoded)
    return {"version": corpus.version, "sha256": corpus.manifest_sha256, "documents": len(corpus.sources),
            "chunks": len(chunks), "bytes": len(encoded.encode())}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("source_pack", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(build_manifest(args.source_pack, args.output), indent=2))
    except (KeyError, OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
