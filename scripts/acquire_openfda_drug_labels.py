"""Acquire a small, provenance-recorded OpenFDA label subset for offline use.

This is an explicit maintenance command. Patient cases and medication names from
the portal are never sent to the API; only the fixed names below are queried.
The runtime reads the resulting local JSON and does not call OpenFDA.
"""

from __future__ import annotations

from datetime import date
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

TARGETS = (
    "acetaminophen", "albuterol", "amoxicillin", "apixaban", "atorvastatin",
    "lisinopril", "metformin", "omeprazole", "sertraline", "warfarin",
)
FIELDS = (
    ("indications_and_usage", "Indications and usage"),
    ("contraindications", "Contraindications"),
    ("warnings_and_precautions", "Warnings and precautions"),
    ("adverse_reactions", "Adverse reactions"),
    ("drug_interactions", "Drug interactions"),
)
MAX_RESPONSE_BYTES = 4_000_000
MAX_SECTION_CHARS = 6_000
MAX_OUTPUT_BYTES = 1_800_000
BASE = "https://api.fda.gov/drug/label.json"


def normalized(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.casefold()).split())


def fetch(name: str) -> tuple[dict, bytes]:
    params = urllib.parse.urlencode({
        "search": f'openfda.generic_name:"{name}"',
        "limit": "10",
        "sort": "effective_time:desc",
    })
    request = urllib.request.Request(BASE + "?" + params,
                                     headers={"User-Agent": "MedAgentX-academic-offline-acquisition/1"})
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"OpenFDA request for {name} failed with HTTP {exc.code}.") from None
    if len(body) > MAX_RESPONSE_BYTES:
        raise RuntimeError(f"OpenFDA response for {name} exceeded the acquisition byte limit.")
    try:
        data = json.loads(body)
        if not isinstance(data.get("results"), list) or not data["results"]:
            raise ValueError("No results.")
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        raise RuntimeError(f"OpenFDA response for {name} was not a valid result set.") from None
    return data, body


def as_strings(value) -> list[str]:
    if isinstance(value, str):
        values = [value]
    elif isinstance(value, list):
        values = value
    else:
        return []
    return [" ".join(item.split()) for item in values
            if isinstance(item, str) and item.strip() and len(item) <= 100_000]


def select_record(name: str, rows: list[dict]) -> tuple[dict, str] | None:
    target = normalized(name)
    candidates = []
    for row in rows:
        openfda = row.get("openfda")
        if not isinstance(openfda, dict):
            continue
        generic = as_strings(openfda.get("generic_name"))
        exact_ingredient = next((item for item in generic
                                 if normalized(item) == target or
                                 (normalized(item).startswith(target + " ") and " and " not in normalized(item))), None)
        if exact_ingredient is not None:
            candidates.append((str(row.get("effective_time", "")), row, exact_ingredient))
    if not candidates:
        return None
    _, row, ingredient = max(candidates, key=lambda item: item[0])
    return row, ingredient


def write_private(path: Path, data: bytes) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as target:
        target.write(data)
        target.flush()
        os.fsync(target.fileno())


def main() -> int:
    root = Path.home() / ".local/share/medagentx/drug-labels"
    output = Path(sys.argv[1]).expanduser() if len(sys.argv) > 1 else root / "openfda-v1.json"
    if len(sys.argv) > 2:
        print("usage: acquire_openfda_drug_labels.py [private-output.json]", file=sys.stderr)
        return 2
    output.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(output.parent, 0o700)
    if output.exists() or output.with_suffix(output.suffix + ".sha256").exists():
        print("Refusing to overwrite an existing local drug-label snapshot.", file=sys.stderr)
        return 2

    documents = []
    queries = []
    source_updated = set()
    for name in TARGETS:
        result, raw = fetch(name)
        selected = select_record(name, result["results"])
        source_updated.add(str(result.get("meta", {}).get("last_updated", "unreported")))
        if selected is None:
            queries.append({"query": name, "status": "no_exact_single-ingredient-label-in-first-10"})
            continue
        row, ingredient = selected
        response_sha256 = hashlib.sha256(raw).hexdigest()
        record_sha256 = hashlib.sha256(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        openfda = row["openfda"]
        set_ids = as_strings(openfda.get("spl_set_id"))
        if len(set_ids) != 1 or not re.fullmatch(r"[a-f0-9-]{36}", set_ids[0], re.I):
            queries.append({"query": name, "status": "missing_spl_set_id"})
            continue
        sections = {}
        for field, label in FIELDS:
            values = as_strings(row.get(field))
            if not values:
                continue
            text = "\n\n".join(values)
            clipped = len(text) > MAX_SECTION_CHARS
            sections[label + (" (excerpt; truncated)" if clipped else "")] = text[:MAX_SECTION_CHARS]
        if not sections:
            queries.append({"query": name, "status": "no_supported_label_sections"})
            continue
        record_id = str(row.get("id", ""))
        if not record_id:
            queries.append({"query": name, "status": "missing_record_id"})
            continue
        aliases = sorted(set(as_strings(openfda.get("brand_name"))
                             + as_strings(openfda.get("generic_name")) + [name]))
        source_url = BASE + "?" + urllib.parse.urlencode({
            "search": f'openfda.spl_set_id:"{set_ids[0]}"', "limit": "1"})
        document = {
            "id": "openfda-label-" + set_ids[0],
            "title": "FDA drug label: " + (as_strings(openfda.get("brand_name")) or [ingredient])[0],
            "publisher": "U.S. Food and Drug Administration (openFDA)",
            "url": source_url,
            "rights": "openFDA Terms: CC0 1.0 unless a source-specific notice says otherwise; local excerpt.",
            "specialties": ["Cardiology", "Pulmonology", "Neurology", "Gastroenterology", "GeneralMedicine"],
            "aliases": aliases,
            "active_ingredient": ingredient,
            "openfda_record_id": record_id,
            "spl_set_id": set_ids[0],
            "effective_time": str(row.get("effective_time", "")),
            "source_record_sha256": record_sha256,
            "sections": sections,
        }
        documents.append(document)
        queries.append({"query": name, "status": "selected", "record_id": record_id,
                        "spl_set_id": set_ids[0], "effective_time": document["effective_time"],
                        "response_sha256": response_sha256, "source_record_sha256": record_sha256,
                        "section_names": list(sections)})

    if not documents:
        print("No usable OpenFDA labels were returned; no snapshot was written.", file=sys.stderr)
        return 1
    manifest = {
        "version": "openfda-label-subset-v1",
        "rights": "openFDA Terms: CC0 1.0 unless a source-specific notice says otherwise; see source references.",
        "accessed_on": date.today().isoformat(),
        "source_last_updated_values": sorted(source_updated),
        "acquisition": {"endpoint": BASE, "selection_policy": "10 newest API matches; newest exact single-ingredient generic match; max 10 fixed ingredient queries; no patient input", "query_limit": 10},
        "queries": queries,
        "documents": documents,
    }
    encoded = (json.dumps(manifest, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if len(encoded) > MAX_OUTPUT_BYTES:
        print("Curated snapshot exceeded the output-size limit; nothing was written.", file=sys.stderr)
        return 1
    write_private(output, encoded)
    digest = hashlib.sha256(encoded).hexdigest()
    write_private(output.with_suffix(output.suffix + ".sha256"), (digest + "\n").encode())
    print(json.dumps({"path": str(output), "sha256": digest, "bytes": len(encoded),
                      "selected_documents": len(documents), "queries": queries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
