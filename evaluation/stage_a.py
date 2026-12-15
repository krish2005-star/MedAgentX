"""Offline preparation and sanitized local preflight for the one-case B1 pilot."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import sqlite3
import sys

from app.config import ConfigurationError, load_settings
from app.gemini import GEMINI_API_ORIGIN
from app.main import load_sample_cases
from evaluation.phase9 import digest, run_matrix

from evaluation.pilot_quota import MAX_RPD, MAX_RPM, PILOT_DIRECTORY, PILOT_MODEL, quota_snapshot

MODEL = PILOT_MODEL
CASE_ID = "case_001"


def prepare(directory, project_requests_used):
    quota = quota_snapshot(project_requests_used, required_requests=3)
    manifest = run_matrix(directory, dry_run=True, arms=("B1",))["manifest"]
    row = next(row for row in load_sample_cases() if row["id"] == CASE_ID)
    payload = (json.dumps({"id": CASE_ID, "family_id": "bundled-development-001",
                           "patient_case": row["patient_case"]}, ensure_ascii=False) + "\n").encode()
    approval = {
        "stage": "A", "purpose": "approved_synthetic_development_pilot",
        "data_permission": "synthetic_external_processing_approved",
        "project_preflight_confirmed": True, "model": MODEL,
        "dataset_version": "bundled-development-stage-a", "dataset_sha256": sha256(payload).hexdigest(),
        "protocol_sha256": manifest["protocol_sha256"], "source_sha256": digest(manifest["source_sha256"]),
        "assets": manifest["inputs_sha256"], "arms": ["B1"], "cases": 1, "max_requests": 3,
        "rpm": MAX_RPM, "quota": quota, "seed": 321118, "timeout_seconds": 60, "run_budget_seconds": 180,
    }
    directory.mkdir(parents=True, exist_ok=True, mode=0o700)
    new_files = {"case.jsonl": payload, "approval.json": (json.dumps(approval, indent=2)+"\n").encode()}
    for name, data in new_files.items():
        path = directory / name
        if path.exists() and path.read_bytes() != data:
            raise ValueError("Existing Stage A manifest differs. Review it before any continuation.")
    if (directory / "ledger.sqlite").exists():
        raise ValueError("A Stage A ledger already exists. Inspect it before proceeding.")
    for name, data in new_files.items():
        path = directory / name
        if not path.exists():
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "wb") as output:
                output.write(data)
    return {"stage": "A", "case_id": CASE_ID, "dataset_sha256": approval["dataset_sha256"],
            "approval_sha256": digest(approval), "model": MODEL, "maximum_requests": 3,
            "rpm": MAX_RPM, "quota": quota}


def inspect(directory):
    configured = None
    try:
        configured = load_settings()
    except ConfigurationError:
        pass
    ledger = directory / "ledger.sqlite"
    if ledger.exists():
        with sqlite3.connect(ledger.resolve().as_uri() + "?mode=ro", uri=True) as db:
            count = db.execute("SELECT count(*) FROM requests").fetchone()[0]
            jobs = db.execute("SELECT status,count(*) FROM jobs GROUP BY status").fetchall()
    else:
        count, jobs = 0, []
    return {"python": sys.version.split()[0], "google_genai": version("google-genai"),
            "langchain_google_genai": version("langchain-google-genai"), "endpoint": GEMINI_API_ORIGIN,
            "credential_configured": bool(configured and configured.api_key),
            "model_matches": bool(configured and configured.planner_model == MODEL
                                  and configured.model_for("GeneralMedicine") == MODEL),
            "expected_model": MODEL, "rpm": MAX_RPM, "rpd": MAX_RPD,
            "structured_output": "JSON Schema", "reserved_requests": count, "checkpoint_states": dict(jobs),
            "project_access_and_quota": "requires project operator confirmation"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=PILOT_DIRECTORY / "stage-a")
    parser.add_argument("--prepare-after-project-confirmation", action="store_true")
    parser.add_argument("--project-requests-used-today", type=int,
                        help="Confirmed total project usage for this model during the current Pacific quota day.")
    args = parser.parse_args()
    if args.prepare_after_project_confirmation != (args.project_requests_used_today is not None):
        parser.error("Preparation requires both the confirmation flag and today's project usage.")
    receipt = inspect(args.directory)
    if args.prepare_after_project_confirmation:
        if not receipt["credential_configured"] or not receipt["model_matches"]:
            parser.exit(1, "Configure the approved model and a local Gemini credential first.\n")
        try:
            receipt["prepared"] = prepare(args.directory, args.project_requests_used_today)
        except (ValueError, OSError) as error:
            parser.exit(1, f"{error}\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
