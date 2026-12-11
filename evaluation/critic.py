"""Score Critic artifacts against explicit independent labels or software fixtures."""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from typing import get_args

from app.critic.schemas import Action, CriticOutput, Verdict
from app.rag.corpus import read_json


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def classification(expected, predicted, positive):
    tp = sum(expected[key] in positive and predicted.get(key) in positive for key in expected)
    fp = sum(expected[key] not in positive and predicted.get(key) in positive for key in expected)
    fn = sum(expected[key] in positive and predicted.get(key) not in positive for key in expected)
    return {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "f1": ratio(2 * tp, 2 * tp + fp + fn), "tp": tp, "fp": fp, "fn": fn}


def evaluate(output, labels, metadata=None):
    if not isinstance(labels.get("label"), str) or not labels["label"].strip():
        raise ValueError("Supply a label identifying the annotation set.")
    expected = labels.get("verdicts", {})
    expected_edits = labels.get("edits", {})
    if not isinstance(expected, dict) or any(value not in get_args(Verdict) for value in expected.values()):
        raise ValueError("Invalid verdict annotations.")
    if not isinstance(expected_edits, dict) or any(value not in get_args(Action) for value in expected_edits.values()):
        raise ValueError("Invalid edit annotations.")
    claim_ids = {claim.id for claim in output.claims}
    expected_claims = labels.get("claim_ids")
    if expected_claims is not None and (not isinstance(expected_claims, list)
                                        or any(not isinstance(value, str) for value in expected_claims)):
        raise ValueError("Claim annotations must be an array of IDs.")
    found = {item.claim_id: item.verdict for item in output.findings}
    edits = {edit.operation.claim_id: edit for edit in output.reviewed_consensus.edits} if output.reviewed_consensus else {}
    checks = {question.claim_id: set(question.evidence_ids) for question in output.questions}
    evidence_pairs = [(item.claim_id, identifier) for item in output.findings for identifier in
                      item.supporting_evidence_ids + item.contradictory_evidence_ids]
    confusion = {}
    for key, verdict in expected.items():
        confusion.setdefault(verdict, Counter())[found.get(key, "unchecked")] += 1
    safety_preserved = None
    missing_preserved = None
    if output.reviewed_consensus:
        revised = output.reviewed_consensus.preservation
        safety_preserved = ratio(len(set(output.preservation.high_risk_concerns.items())
                                     & set(revised.high_risk_concerns.items())),
                                 len(output.preservation.high_risk_concerns))
        missing_preserved = ratio(len(set(output.preservation.missing_item_ids) & set(revised.missing_item_ids)),
                                  len(output.preservation.missing_item_ids))
    telemetry = (metadata or {}).get("critic", {})
    return {
        "judgment_label": labels["label"],
        "claim_extraction_coverage": ratio(len(set(expected_claims) & claim_ids), len(set(expected_claims)))
        if expected_claims is not None else None,
        "annotated_verification_coverage": ratio(len(found.keys() & expected.keys()), len(expected)),
        "semantic_confusion": {key: dict(counts) for key, counts in confusion.items()},
        "insufficient_or_unverifiable_detection": classification(expected, found, {"insufficient", "unverifiable"}),
        "contradiction_detection": classification(expected, found, {"contradicted"}),
        "semantic_evidence_id_validity": ratio(
            sum(identifier in checks.get(claim_id, ()) for claim_id, identifier in evidence_pairs), len(evidence_pairs),
        ),
        "specialist_attribution_issue_count": sum(item.code in ("invalid_specialist", "cross_context_evidence",
                                                               "safety_attribution_mismatch")
                                                 for item in output.structural_findings),
        "unsupported_item_introduction_count": (sum(item.code == "unsupported_patient_finding"
                                                    for item in output.structural_findings)
                                                 + sum(identifier not in claim_ids for identifier in edits)),
        "supported_claim_preservation": ratio(
            sum(key in claim_ids and (key not in edits or edits[key].operation.action != "withdraw")
                for key, verdict in expected.items() if verdict == "supported"),
            sum(verdict == "supported" for verdict in expected.values()),
        ),
        "correct_qualification_count": sum(value == "qualify" and key in edits and edits[key].operation.action == value
                                           for key, value in expected_edits.items()),
        "correct_withdrawal_count": sum(value == "withdraw" and key in edits and edits[key].operation.action == value
                                        for key, value in expected_edits.items()),
        "incorrect_labeled_edit_count": sum(key in expected_edits and edit.operation.action != expected_edits[key]
                                            for key, edit in edits.items()),
        "high_risk_concern_preservation": safety_preserved,
        "missing_information_preservation": missing_preserved,
        "refinement_validation": output.refinement_validation,
        "not_reverified_edit_count": sum(edit.reverification == "not_reverified" for edit in edits.values()),
        **{key: telemetry.get(key) for key in ("verification_latency_seconds", "refinement_latency_seconds",
                                              "provider_attempts", "retry_attempts", "usage")},
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--metadata", type=Path)
    arguments = parser.parse_args()
    try:
        output = CriticOutput.model_validate(read_json(arguments.output, 2_000_000))
        labels = read_json(arguments.labels, 2_000_000)
        metadata = read_json(arguments.metadata, 2_000_000) if arguments.metadata else None
        print(json.dumps(evaluate(output, labels, metadata), indent=2))
    except (ValueError, OSError, TypeError, AttributeError):
        parser.error("Invalid review artifact, labels or metadata.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
