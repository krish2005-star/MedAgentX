"""Controlled workflow producer for the preserved private DDXPlus subsets.

The workflow loop reads only the model-input JSONL. Evaluator-reference JSONL is
not opened in this module and is consumed later by the separate offline scorer.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import stat
import time

from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.main import run_planner
from app.report.patient import PatientIntake
from evaluation.benchmarks.runner import DDXPLUS_SUBSET_MANIFEST_SHA256

SUBSET_VERSION = "10.6084/m9.figshare.22687585.v2"
SEED = 20261227
COUNTS = {"train": 24, "validation": 12}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_inputs(subset_directory: Path, split: str) -> tuple[dict, list[dict]]:
    manifest_path = subset_directory / "manifest.json"
    if (stat.S_IMODE(subset_directory.lstat().st_mode) != 0o700
            or stat.S_IMODE(manifest_path.lstat().st_mode) != 0o600
            or not stat.S_ISREG(manifest_path.lstat().st_mode)):
        raise PermissionError("Preserved DDXPlus subset directory/files must remain owner-only.")
    if _sha256(manifest_path) != DDXPLUS_SUBSET_MANIFEST_SHA256:
        raise ValueError("The preserved DDXPlus subset manifest does not match its pinned fingerprint.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (split not in COUNTS or manifest.get("dataset_version") != SUBSET_VERSION
            or manifest.get("seed") != SEED or manifest.get("held_out_test_split_accessed") is not False):
        raise ValueError("Only the preserved DDXPlus train or validation subset is permitted.")
    selected = manifest.get("splits", {}).get(split)
    if not isinstance(selected, dict) or selected.get("selected") != COUNTS[split]:
        raise ValueError("The pinned DDXPlus subset count is invalid.")
    input_path = subset_directory / selected["model_input_file"]
    if (stat.S_IMODE(input_path.lstat().st_mode) != 0o600 or not stat.S_ISREG(input_path.lstat().st_mode)):
        raise PermissionError("DDXPlus model-input file must be an owner-only regular file.")
    if _sha256(input_path) != selected.get("model_input_sha256"):
        raise ValueError("The DDXPlus model-input file fingerprint does not match its manifest.")
    rows = [json.loads(line) for line in input_path.read_text(encoding="utf-8").splitlines()]
    if (len(rows) != COUNTS[split] or {row.get("case_id") for row in rows}
            != set(selected.get("selected_case_ids", []))):
        raise ValueError("The DDXPlus model-input case identities do not match the manifest.")
    return selected, rows


def _controlled_invoker(request):
    """A fixed abstaining response policy, independent of evaluator references."""
    if request.stage == "planner":
        return ModelResponse({
            "case_summary": "Controlled pipeline exercise using the submitted synthetic observations.",
            "complexity": "LOW",
            "selected_specialists": ["GeneralMedicine"],
            "routing_rationale": "Fixed controlled-test route; no routing performance is measured.",
            "requires_multi_specialist": False,
            "specialist_tasks": [{"specialist": "GeneralMedicine",
                                  "tasks": ["Summarize the reported observations and identify missing information."]}],
        })
    return ModelResponse({
        "specialist": request.stage,
        "assessment": "The controlled response does not establish a specific medical condition.",
        "rationale": "This fixed response is used only to exercise workflow and report plumbing.",
        "possible_conditions": [],
        "supporting_findings": ["The patient intake contains the submitted synthetic observations."],
        "missing_information": ["A differential is not provided by this controlled response."],
        "risk_level": "UNCERTAIN",
        "limitations": ["Controlled software fixture; not a genuine model assessment."],
    })


def execute_controlled_split(subset_directory: Path, split: str, prediction_path: Path) -> dict:
    subset_directory = subset_directory.resolve()
    selected, inputs = _read_inputs(subset_directory, split)
    output_parent = prediction_path.resolve().parent
    output_parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(output_parent, 0o700)
    if stat.S_IMODE(output_parent.stat().st_mode) != 0o700 or prediction_path.exists():
        raise PermissionError("Prediction output requires a fresh owner-only directory and file path.")

    predictions = {}
    for row in sorted(inputs, key=lambda item: item["case_id"]):
        intake = PatientIntake.model_validate(row["intake"])
        if not intake.synthetic:
            raise ValueError("DDXPlus converted inputs must remain synthetic.")
        calls = []

        def invoker(request):
            calls.append(request.stage)
            return _controlled_invoker(request)

        started = time.monotonic()
        result = run_planner(
            intake.case_text(), invoker=invoker, case_id=row["case_id"], report=True,
            consensus=ConsensusConfig(mode="deterministic"),
            critic=CriticConfig(mode="deterministic"),
        )
        elapsed = time.monotonic() - started
        canonical = result.get("report")
        if canonical is not None:
            canonical.model_validate(canonical.model_dump())
        predictions[row["case_id"]] = {
            "status": result.get("metadata", {}).get("status", "invalid"),
            "differential": [],
            "report": canonical.model_dump(mode="json") if canonical is not None else None,
            "execution": {
                "controlled_mock_invocations": len(calls),
                "controlled_mock_stages": calls,
                "genuine_model_invocations": 0,
                "provider_requests": 0,
                "workflow_software_seconds": elapsed,
                "report_validation_status": canonical.validation_status if canonical is not None else None,
            },
        }

    payload = {
        "schema_version": 1,
        "dataset_version": SUBSET_VERSION,
        "split": split,
        "selection_seed": SEED,
        "selected_case_ids": sorted(predictions),
        "controlled_response_policy": "fixed-general-medicine-abstention-v1",
        "controlled_response_provenance": "deterministic injected ModelResponse fixtures; not genuine model output",
        "held_out_accessed": False,
        "predictions": predictions,
    }
    encoded = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False).encode("utf-8") + b"\n"
    descriptor = os.open(prediction_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "wb") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    return {"prediction_path": str(prediction_path), "predictions_sha256": hashlib.sha256(encoded).hexdigest(),
            "split": split, "case_count": len(predictions), "controlled_mock_invocations": sum(
                item["execution"]["controlled_mock_invocations"] for item in predictions.values()),
            "genuine_model_invocations": 0, "provider_requests": 0,
            "subset_manifest_sha256": DDXPLUS_SUBSET_MANIFEST_SHA256,
            "subset_split": selected["selected"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=sorted(COUNTS))
    parser.add_argument("--subset-directory", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    args = parser.parse_args(argv)
    print(json.dumps(execute_controlled_split(args.subset_directory, args.split, args.predictions), indent=2))


if __name__ == "__main__":
    main()
