"""Separate the observed workflow stages from evidence review and report assembly."""
from .schemas import ClinicalReport


def assessment_progress(report: ClinicalReport) -> dict:
    selected = [role for role in report.specialists if role.selected]
    statuses = {value for role in selected for value in role.evidence_status.values()}
    # A role records available only when a scoped context contains returned records.
    returned = "available" in statuses or bool(report.evidence)
    retrieval_succeeded = returned or "insufficient" in statuses
    retrieval_attempted = retrieval_succeeded or "unavailable" in statuses
    coverage = report.critic.coverage
    tested_claims = [view.finding for view in report.claims.values() if view.active and view.finding]
    supported = any(finding.verdict in ("supported", "partially_supported") and finding.supporting_evidence_ids
                    for finding in tested_claims)
    relevance_assessed = any(finding.supporting_evidence_ids or finding.contradictory_evidence_ids
                             for finding in tested_claims)
    stages = report.reproducibility.model_settings.get("local_stages")
    if isinstance(stages, dict):
        generation_attempted = any(
            attempt.get("dispatched") is True
            for role in selected for attempt in stages.get(role.specialist, {}).get("attempts", [])
        )
    else:
        generation_attempted = any(role.status == "success" or
                                   (role.status == "failed" and role.reason in ("validation", "provider_error"))
                                   for role in selected)
    return {
        "retrieval_attempted": retrieval_attempted,
        "retrieval_succeeded": retrieval_succeeded,
        "evidence_returned": returned,
        "evidence_relevance_assessed": relevance_assessed,
        "specialist_generation_attempted": generation_attempted,
        "specialist_outputs_validated": sum(role.original_assessment is not None for role in selected),
        "specialists_selected": len(selected),
        "consensus_completed": report.execution.consensus_status == "complete",
        "semantic_verification_completed": (
            report.critic.semantic_performed and report.critic.verification_termination == "verification_completed"
            and coverage.selected > 0 and coverage.checked == coverage.selected
        ),
        "semantic_claims_checked": coverage.checked,
        "claims_unchecked": coverage.unchecked,
        "evidence_support_established_by_model": supported,
        "report_assembled": report.validation_status == "passed",
    }


def retrieval_message(progress: dict) -> str:
    if progress["evidence_returned"]:
        if not progress["specialist_outputs_validated"]:
            return ("Medical reference information was retrieved. The AI assessment could not be completed and "
                    "validated, so this report cannot establish whether those references support an explanation.")
        return ("Medical reference information was retrieved. Retrieved material can provide background "
                "and does not confirm a diagnosis.")
    if progress["retrieval_succeeded"]:
        return "The search ran and returned no medical references for this assessment."
    if progress["retrieval_attempted"]:
        return "The search for medical references could not be completed."
    return "The workflow did not search for medical references for this assessment."
