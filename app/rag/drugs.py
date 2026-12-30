"""Exact, offline retrieval from a bounded OpenFDA drug-label snapshot.

Only an explicit ``Medications:`` intake field is considered. This adapter does
not extract drug names from symptoms and never contacts a provider at runtime.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import os
from pathlib import Path
import re
import stat

from .corpus import (MAX_MANIFEST_BYTES, Chunk, RetrievalError, chunk_corpus,
                     digest, load_corpus, read_json)
from .index import Hit

VERSION = "openfda-local-label-retrieval-v1"
MAX_REPORTED_MEDICATIONS = 8
MAX_LABELS_PER_MEDICATION = 2
SECTION_ORDER = (
    "Contraindications", "Warnings and precautions", "Drug interactions",
    "Adverse reactions", "Indications and usage",
)
DOSE_SUFFIX = re.compile(
    r"^\s+\d+(?:\.\d+)?\s*(?:mg|mcg|μg|g|ml|mL|units?|iu|meq)\b.*$", re.I,
)
HEX = re.compile(r"^[a-f0-9]{64}$")


def normalize_medication(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


def reported_medications(case_text: str) -> tuple[list[str], bool]:
    """Read only the explicitly labelled medication field from PatientIntake text."""
    match = re.search(r"(?im)^\s*medications\s*:\s*(.*?)(?=\n\s*[A-Z][A-Za-z ]{1,48}:|\Z)", case_text)
    if match is None:
        return [], False
    raw = match.group(1).strip()
    if not raw or normalize_medication(raw) in {"none", "no medications", "not reported", "unknown"}:
        return [], True
    entries = [part.strip() for part in re.split(r"[;,|\n]+", raw) if part.strip()]
    return entries[:MAX_REPORTED_MEDICATIONS], len(entries) > MAX_REPORTED_MEDICATIONS


@dataclass(frozen=True)
class DrugLookup:
    status: str
    hits: tuple[Hit, ...]
    corpus_sha256: str | None
    file_sha256: str | None
    medications: tuple[dict, ...]
    reported_count: int
    truncated: bool = False

    def metadata(self) -> dict:
        return {
            "version": VERSION,
            "status": self.status,
            "corpus_sha256": self.corpus_sha256,
            "file_sha256": self.file_sha256,
            "reported_count": self.reported_count,
            "truncated": self.truncated,
            "medications": [dict(item) for item in self.medications],
        }


class DrugLabelIndex:
    def __init__(self, path: Path):
        try:
            info = path.lstat()
            seal_path = path.with_suffix(path.suffix + ".sha256")
            seal_info = seal_path.lstat()
            parent_info = path.parent.lstat()
            if (not stat.S_ISREG(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077
                    or not stat.S_ISREG(seal_info.st_mode) or seal_info.st_uid != os.getuid()
                    or seal_info.st_mode & 0o077 or not stat.S_ISDIR(parent_info.st_mode)
                    or parent_info.st_uid != os.getuid() or parent_info.st_mode & 0o077):
                raise RetrievalError("drug_corpus_permissions")
            body = path.read_bytes()
            if len(body) > MAX_MANIFEST_BYTES:
                raise ValueError("drug_corpus_too_large")
            file_digest = hashlib.sha256(body).hexdigest()
            expected = seal_path.read_text(encoding="ascii").strip()
            if not HEX.fullmatch(expected) or expected != file_digest:
                raise RetrievalError("drug_corpus_seal_mismatch")
            manifest = json.loads(body)
            if not isinstance(manifest, dict) or manifest.get("version") != "openfda-label-subset-v1":
                raise RetrievalError("drug_corpus_version_mismatch")
            raw_documents = manifest.get("documents")
            if not isinstance(raw_documents, list) or not 1 <= len(raw_documents) <= 64:
                raise RetrievalError("drug_corpus_invalid")
            corpus = load_corpus(path)
            source_ids = {source.document_id for source in corpus.sources}
            corpus_source_hashes = {source.document_id: source.source_record_sha256 for source in corpus.sources}
            aliases: dict[str, list[str]] = {}
            active_ingredients: dict[str, str] = {}
            for document in raw_documents:
                identifier = document.get("id")
                ingredient = document.get("active_ingredient")
                raw_aliases = document.get("aliases")
                source_hash = document.get("source_record_sha256")
                if (identifier not in source_ids or not isinstance(ingredient, str) or not ingredient
                        or not isinstance(raw_aliases, list) or not raw_aliases or not HEX.fullmatch(source_hash or "")
                        or corpus_source_hashes.get(identifier) != source_hash):
                    raise ValueError("drug_corpus_invalid")
                active_ingredients[identifier] = normalize_medication(ingredient)
                if not isinstance(document.get("sections"), dict) or not document["sections"]:
                    raise ValueError("drug_corpus_invalid")
                for alias in raw_aliases:
                    if not isinstance(alias, str) or not alias or len(alias) > 180:
                        raise ValueError("drug_corpus_invalid")
                    key = normalize_medication(alias)
                    if key:
                        aliases.setdefault(key, []).append(identifier)
            chunks = chunk_corpus(corpus, size=120, overlap=0)
            chunks = tuple(
                replace(chunk, source=replace(
                    chunk.source,
                    source_identifiers=tuple((key, str(document[key])) for key in
                                             ("openfda_record_id", "spl_set_id", "effective_time")
                                             if document.get(key)),
                ))
                for chunk in chunks
                for document in (next(item for item in raw_documents if item["id"] == chunk.source.document_id),)
            )
            self.path = path
            self.corpus = corpus
            self.file_sha256 = file_digest
            self.aliases = {name: tuple(dict.fromkeys(ids)) for name, ids in aliases.items()}
            self.active_ingredients = active_ingredients
            self.chunks = chunks
            self.document_metadata = {item["id"]: item for item in raw_documents}
            self.by_document_section: dict[tuple[str, str], list[Chunk]] = {}
            for chunk in chunks:
                self.by_document_section.setdefault((chunk.source.document_id, chunk.section), []).append(chunk)
        except FileNotFoundError:
            raise RetrievalError("drug_corpus_missing") from None
        except RetrievalError:
            raise
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError,
                AttributeError, RecursionError):
            raise RetrievalError("drug_corpus_invalid") from None

    def lookup(self, case_text: str) -> DrugLookup:
        names, truncated = reported_medications(case_text)
        if not names:
            status = "not_reported" if not truncated else "truncated"
            return DrugLookup(status, (), self.corpus.manifest_sha256, self.file_sha256, (), 0, truncated)
        outcomes = []
        hits_by_section: dict[str, list[Hit]] = {label: [] for label in SECTION_ORDER}
        for reported in names:
            key = normalize_medication(reported)
            matched_alias = key if key in self.aliases else None
            if matched_alias is None:
                prefix_matches = [alias for alias in self.aliases
                                  if key.startswith(alias + " ") and DOSE_SUFFIX.fullmatch(key[len(alias):])]
                if prefix_matches:
                    matched_alias = max(prefix_matches, key=len)
            document_ids = list(self.aliases.get(matched_alias, ())) if matched_alias else []
            ingredient_keys = {self.active_ingredients[item] for item in document_ids}
            if len(ingredient_keys) > 1:
                outcomes.append({"reported_name": reported, "status": "ambiguous"})
                continue
            if not document_ids:
                outcomes.append({"reported_name": reported, "status": "unknown"})
                continue
            document_ids.sort(key=lambda item: str(self.document_metadata[item].get("effective_time", "")), reverse=True)
            selected = document_ids[:MAX_LABELS_PER_MEDICATION]
            available_sections = []
            retrieved_sections = []
            for document_id in selected:
                doc_meta = self.document_metadata[document_id]
                available = [section for section in doc_meta.get("sections", {}) if isinstance(section, str)]
                available_sections.extend(item for item in available if item not in available_sections)
                for label in SECTION_ORDER:
                    chunks = self.by_document_section.get((document_id, label))
                    if chunks:
                        hits_by_section[label].append(Hit(chunks[0], 1.0))
                        retrieved_sections.append(label)
            outcomes.append({
                "reported_name": reported,
                "status": "matched" if retrieved_sections else "matched_without_supported_sections",
                "active_ingredient": self.document_metadata[selected[0]]["active_ingredient"],
                "label_document_ids": selected,
                "sections_available": list(dict.fromkeys(available_sections)),
                "sections_retrieved": list(dict.fromkeys(retrieved_sections)),
            })
        hits = tuple(hit for label in SECTION_ORDER for hit in hits_by_section[label])
        if hits:
            status = "available"
        elif any(item["status"] == "ambiguous" for item in outcomes):
            status = "ambiguous"
        else:
            status = "not_found"
        return DrugLookup(status, hits, self.corpus.manifest_sha256, self.file_sha256,
                          tuple(outcomes), len(names), truncated)
