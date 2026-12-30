"""Evaluation-only DDXPlus conversion and private development subset writing."""

import hashlib
import json
import os
from pathlib import Path

from app.report.patient import PatientIntake

from .datasets import Dataset, model_facing_input


_UNAVAILABLE = (
    "The source does not independently populate a structured medical-condition list, duration, severity, "
    "progression, medication list, allergies, vital signs, or investigation results. Any source antecedents "
    "above are retained as reported observations and are not a complete medical history."
)


def _observation(evidence):
    question = evidence.get("question")
    answer = evidence.get("answer")
    code = evidence.get("code", "unknown")
    if question and answer is not None:
        return f"{question} Answer recorded: {answer}."
    if question:
        return f"{question} The source did not provide a decoded answer value."
    return f"Source evidence {code}; description is unavailable in the evidence catalog."


def ddxplus_to_patient_intake(row):
    """Convert only source observations to the existing synthetic PatientIntake schema."""
    if not isinstance(row, dict) or row.get("kind") != "ddxplus":
        raise ValueError("Expected a normalized DDXPlus record.")
    source = model_facing_input(row)
    evidence = source.get("evidences")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("DDXPlus source observations are missing.")
    initial_code = source.get("initial_evidence")
    initial = next((item for item in evidence if item.get("code") == initial_code), None)
    if initial is None:
        raise ValueError("DDXPlus initial complaint is missing from source observations.")

    complaint = _observation(initial)
    symptoms = [_observation(item) for item in evidence
                if item is not initial and item.get("is_antecedent") is not True]
    antecedents = [_observation(item) for item in evidence
                   if item is not initial and item.get("is_antecedent") is True]

    # Keep all observed material. If it cannot fit the pre-existing intake field limits,
    # reject the record for this adapter instead of silently truncating patient evidence.
    symptom_text = " ".join(symptoms) or None
    additional_parts = []
    if antecedents:
        additional_parts.append("Source-reported history/antecedents: " + " ".join(antecedents))
    additional_parts.append(_UNAVAILABLE)
    additional = " ".join(additional_parts)
    fields = {
        "age": source.get("age"),
        "gender": {"M": "Male", "F": "Female"}.get(source.get("sex")),
        "chief_complaint": complaint,
        "symptoms": symptom_text,
        "additional": additional,
        "synthetic": True,
    }
    try:
        return PatientIntake.model_validate(fields)
    except Exception as exc:
        raise ValueError("DDXPlus source observations do not fit the approved PatientIntake contract.") from exc


def _write_private(path, payload):
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def write_private_subsets(dataset: Dataset, directory: str | Path, *, source_doi: str, seed: int):
    """Write input/reference files separately to a fresh ignored local directory."""
    if not isinstance(dataset, Dataset) or not dataset.sampling:
        raise ValueError("Expected a streaming-sampled DDXPlus dataset.")
    if not source_doi or not isinstance(seed, int):
        raise ValueError("Dataset source DOI and sampling seed are required.")
    target = Path(directory)
    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    if target.stat().st_mode & 0o077:
        target.rmdir()
        raise PermissionError("Subset directory must be owner-only.")

    split_manifests = {}
    for split in sorted(dataset.sampling["splits"]):
        rows = [row for row in dataset.rows if row["split"] == split]
        input_rows, reference_rows = [], []
        for row in rows:
            intake = ddxplus_to_patient_intake(row)
            input_rows.append({"case_id": row["id"], "intake": intake.model_dump(mode="json")})
            reference_rows.append({"case_id": row["id"], "reference": row["reference"]})
        input_name = f"{split}-model-inputs.jsonl"
        reference_name = f"{split}-evaluator-references.jsonl"
        input_bytes = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in input_rows).encode()
        reference_bytes = "".join(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n" for item in reference_rows).encode()
        _write_private(target / input_name, input_bytes)
        _write_private(target / reference_name, reference_bytes)
        split_manifests[split] = {
            **dataset.sampling["splits"][split],
            "selected_sources": [
                {"case_id": row["id"], "source_row": row.get("source_row")}
                for row in rows
            ],
            "selected_source_rows": sorted(row["source_row"] for row in rows),
            "selected_case_ids": sorted(row["id"] for row in rows),
            "model_input_file": input_name,
            "model_input_sha256": hashlib.sha256(input_bytes).hexdigest(),
            "reference_file": reference_name,
            "reference_sha256": hashlib.sha256(reference_bytes).hexdigest(),
        }
    manifest = {
        "dataset_version": dataset.version,
        "source_doi": source_doi,
        "sampling_algorithm": dataset.sampling["algorithm"],
        "seed": seed,
        "selection_criteria": "Source row passes DDXPlus normalization and lossless PatientIntake conversion; evaluator references remain in separate files.",
        "source_sha256": dataset.hashes,
        "splits": split_manifests,
        "reference_labels_are_simulator_generated": True,
        "formal_statistical_conclusions": False,
        "held_out_test_split_accessed": False,
    }
    payload = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    _write_private(target / "manifest.json", payload)
    return manifest
