"""Offline software checks for a report and optional independent annotations."""

import argparse
import json
from pathlib import Path

from pydantic import ValidationError

from app.report.schemas import ClinicalReport

EXPECTED_FIELDS = {
    "original_claims", "supported_claim_inventory", "high_risk_concerns", "minority_item_ids",
    "missing_item_ids", "unresolved_issue_ids", "semantic_statuses", "refinement_dispositions", "withdrawn_claim_ids",
}


def score_report(payload, expected=None):
    try:
        report = ClinicalReport.model_validate(payload)
    except ValidationError:
        return {"schema_valid": False, "serialization_valid": False, "checks": {}, "latency_seconds": None}
    serializable = ClinicalReport.model_validate_json(report.model_dump_json()) == report
    checks = {
        "required_sections": True,
        "specialist_attribution_valid": True,
        "evidence_identifiers_valid": True,
        "claim_evidence_trace_valid": True,
        "clinical_review_required": report.clinical_review_required,
        "assembly_validation_passed": report.validation_status == "passed",
    }
    annotations = expected if expected is not None else {}
    if not isinstance(annotations, dict) or annotations.keys() - EXPECTED_FIELDS:
        raise ValueError("Expected a report annotation object using documented fields.")
    originals = {key: entry.original.text for key, entry in report.claims.items()}
    checks["original_claim_preservation"] = (
        all(originals.get(key) == value for key, value in annotations["original_claims"].items())
        if "original_claims" in annotations else None
    )
    checks["no_unsupported_claims"] = (
        all(annotations["supported_claim_inventory"].get(key) == value for key, value in originals.items())
        if "supported_claim_inventory" in annotations else None
    )
    missing = [key for key, item in report.items.items() if item.kind == "missing"]
    for field, actual in (
        ("minority_item_ids", report.safety.minority_item_ids),
        ("missing_item_ids", missing),
        ("unresolved_issue_ids", report.safety.unresolved_issue_ids),
        ("withdrawn_claim_ids", [key for key, entry in report.claims.items() if not entry.active]),
    ):
        checks[field] = sorted(annotations[field]) == sorted(actual) if field in annotations else None
    semantic = {key: entry.finding.verdict if entry.finding else "unchecked" for key, entry in report.claims.items()}
    dispositions = {key: {"action": entry.edit.operation.action, "reverification": entry.edit.reverification}
                    for key, entry in report.claims.items() if entry.edit}
    for field, actual in (
        ("high_risk_concerns", report.safety.high_risk_concerns),
        ("semantic_statuses", semantic),
        ("refinement_dispositions", dispositions),
    ):
        checks[field] = annotations[field] == actual if field in annotations else None
    return {
        "schema_valid": True,
        "serialization_valid": serializable,
        "checks": checks,
        "latency_seconds": report.reproducibility.report_latency_seconds,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--expected", type=Path)
    args = parser.parse_args()
    try:
        payload = json.loads(args.report.read_text(encoding="utf-8"))
        expected = json.loads(args.expected.read_text(encoding="utf-8")) if args.expected else None
        result = score_report(payload, expected)
    except (OSError, TypeError, ValueError, AttributeError):
        parser.error("Could not read the report or its expected annotations.")
    print(json.dumps(result, indent=2))
    return int(not result["schema_valid"] or not result["serialization_valid"]
               or any(value is False for value in result["checks"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
