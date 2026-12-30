"""Run controlled workflows on the frozen DDXPlus 24/12 subsets, then score them."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import stat

from evaluation.benchmarks.ddxplus_controlled import execute_controlled_split
from evaluation.benchmarks.runner import (
    DDXPLUS_ACQUISITION_MANIFEST_SHA256,
    DDXPLUS_SOURCE_SHA256,
    DDXPLUS_SUBSET_MANIFEST_SHA256,
    RunConfig,
    run,
)

VERSION = "10.6084/m9.figshare.22687585.v2"
COUNTS = {"train": 24, "validation": 12}


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_private(path: Path, payload: bytes) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "wb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _preflight(subset: Path, source_manifest_path: Path) -> tuple[dict, dict]:
    if _sha(subset / "manifest.json") != DDXPLUS_SUBSET_MANIFEST_SHA256:
        raise ValueError("Original DDXPlus subset manifest fingerprint mismatch.")
    if _sha(source_manifest_path) != DDXPLUS_ACQUISITION_MANIFEST_SHA256:
        raise ValueError("DDXPlus acquisition manifest fingerprint mismatch.")
    subset_manifest = json.loads((subset / "manifest.json").read_text(encoding="utf-8"))
    source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
    if (subset_manifest.get("dataset_version") != VERSION or subset_manifest.get("seed") != 20261227
            or subset_manifest.get("held_out_test_split_accessed") is not False
            or subset_manifest.get("source_sha256") != DDXPLUS_SOURCE_SHA256
            or source_manifest.get("scope") != "development and validation only"
            or source_manifest.get("doi") != VERSION or source_manifest.get("license") != "CC-BY-4.0"):
        raise ValueError("Pinned DDXPlus version/scope/source binding is unexpected.")
    source_names = {
        "release_conditions.json": DDXPLUS_SOURCE_SHA256["condition_catalog"],
        "release_evidences.json": DDXPLUS_SOURCE_SHA256["evidence_catalog"],
        "release_train_patients.zip": DDXPLUS_SOURCE_SHA256["train"],
        "release_validate_patients.zip": DDXPLUS_SOURCE_SHA256["validation"],
    }
    file_records = source_manifest.get("files", {})
    for name, digest in source_names.items():
        path = source_manifest_path.parent / name
        if file_records.get(name, {}).get("sha256") != digest or _sha(path) != digest:
            raise ValueError(f"DDXPlus source artifact failed checksum verification: {name}")
    split_ids = {}
    for split, count in COUNTS.items():
        item = subset_manifest.get("splits", {}).get(split, {})
        if item.get("selected") != count or len(item.get("selected_case_ids", [])) != count:
            raise ValueError(f"Original DDXPlus {split} identity/count record is invalid.")
        input_path = subset / item.get("model_input_file", "")
        if _sha(input_path) != item.get("model_input_sha256"):
            raise ValueError(f"Original DDXPlus {split} model-input checksum mismatch.")
        split_ids[split] = set(item["selected_case_ids"])
    if split_ids["train"] & split_ids["validation"]:
        raise ValueError("Original DDXPlus train and validation identities overlap.")
    return subset_manifest, source_manifest


def run_phase4b(subset_directory: Path, source_manifest_path: Path, output_directory: Path) -> dict:
    subset, source_path, output = (path.resolve() for path in (subset_directory, source_manifest_path, output_directory))
    subset_manifest, _ = _preflight(subset, source_path)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    os.chmod(output, 0o700)
    if stat.S_IMODE(output.stat().st_mode) != 0o700:
        raise PermissionError("Phase 4B output directory must be owner-only.")

    produced, scored = {}, {}
    source_hash = _sha(source_path)
    # The producer only opens model-input rows. References are not loaded until
    # after both split workflows have finished and the scoring phase begins.
    for split, count in COUNTS.items():
        prediction_path = output / f"{split}-predictions.json"
        produced[split] = execute_controlled_split(subset, split, prediction_path)

    for split, count in COUNTS.items():
        entry = subset_manifest["splits"][split]
        config_payload = {
            "schema_version": 1,
            "dataset": {
                "kind": "ddxplus", "version": VERSION, "split": split,
                "path": str(subset / entry["model_input_file"]),
                "sha256": entry["model_input_sha256"],
                "subset_manifest": str(subset / "manifest.json"),
                "subset_manifest_sha256": DDXPLUS_SUBSET_MANIFEST_SHA256,
                "evaluator_references": str(subset / entry["reference_file"]),
                "evaluator_references_sha256": entry["reference_sha256"],
                "source_manifest": str(source_path), "source_manifest_sha256": source_hash,
            },
            "task": "differential_recovery", "component": "controlled-workflow",
            "model_profile": "fixed-general-medicine-abstention-v1", "execution_mode": "controlled",
            "seed": 20261227, "sample_count": count,
            "metrics": {"label_semantics": "simulator-generated DDXPlus references"},
            "evidence": {"retrieval": "not configured for controlled response pipeline fixture"},
            "artifacts": {"predictions": str(output / f"{split}-predictions.json"),
                          "predictions_sha256": produced[split]["predictions_sha256"]},
            "output_directory": str(output / f"{split}-score"),
        }
        config_path = output / f"{split}-config.json"
        _write_private(config_path, json.dumps(config_payload, indent=2, sort_keys=True).encode() + b"\n")
        scored[split] = run(RunConfig.from_dict(config_payload, base_directory=output))

    result = {
        "schema_version": 1,
        "protocol": "Phase 4B controlled DDXPlus execution-to-evaluation integration",
        "dataset_version": VERSION,
        "subset_manifest_sha256": DDXPLUS_SUBSET_MANIFEST_SHA256,
        "source_manifest_sha256": source_hash,
        "seed": 20261227,
        "execution_mode": "controlled fixtures",
        "held_out_accessed": False,
        "training": {"producer": produced["train"], "scores": scored["train"]["results"]},
        "validation": {"producer": produced["validation"], "scores": scored["validation"]["results"]},
        "interpretation": "Pipeline plumbing only. Fixed mocked abstentions are not genuine model performance, benchmark performance, or clinical accuracy.",
    }
    _write_private(output / "phase4b-result.json", json.dumps(result, indent=2, sort_keys=True).encode() + b"\n")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset-directory", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output-directory", type=Path, required=True)
    args = parser.parse_args(argv)
    result = run_phase4b(args.subset_directory, args.source_manifest, args.output_directory)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
