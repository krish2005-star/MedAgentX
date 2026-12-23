"""Emit an explicitly non-executable Phase 13A approval proposal."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from app.api import patient_live
from app.live_evidence import asset_hashes
from app.report.patient import PatientIntake


def proposal(stage, evidence):
    intake = PatientIntake.model_validate_json((patient_live.PILOT_CASES / f"{stage}.json").read_text())
    case = intake.case_text()
    case_hash = sha256(case.encode()).hexdigest()
    return {
        "status": "proposal_only_no_live_authorization",
        "intake": intake.model_dump(exclude_none=True),
        "case_text": case,
        "proposed_approval": {
            "kind": "patient-demo-v2", "pilot_stage": stage,
            "pilot_purpose": "private-supervised-synthetic-research-only",
            "origin": patient_live.GEMINI_API_ORIGIN, "model": patient_live.PILOT_MODEL,
            "sdk_versions": patient_live.sdk_versions(), "source_sha256": patient_live.source_fingerprint(),
            "protocol_sha256": patient_live.digest(patient_live.PROFILES["advanced-research"].model_dump(mode="json")),
            "assets": asset_hashes(evidence), "dataset_sha256": case_hash, "case_hashes": {stage: case_hash},
            "schedule": [[patient_live.ARM, stage]], "prompt_bindings": patient_live.prompt_bindings(),
            "approved_revisions": [], "verified_at_epoch": None, "rpm": 10, "quota": None,
            "other_traffic_paused": False, "rights_review": None, "pricing_review": None,
            "provider_bounds_review": None, "evidence_permission_attestation": False,
            "provider_scope_attestation": False, "prior_stage_review_sha256": None,
            "limits": {"request_input": 40_000, "request_output": 2048, "workflow_input": 180_000,
                       "workflow_output": 26_624, "experiment_tokens": 206_624, "input_tpm": 250_000,
                       "input_rate_nanos": 300, "output_rate_nanos": 2500, "spending_nanos": 130_000_000,
                       "currency": "USD", "tokens_per_wire_byte_upper": None, "hidden_input_tokens_upper": None},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("stage-1", "stage-2", "stage-3"))
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    print(json.dumps(proposal(args.stage, args.evidence), indent=2, sort_keys=True))
