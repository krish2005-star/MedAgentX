"""One-cycle, Critic-triggered specialist reassessment for new D-CUSTOM proposals."""

from langgraph.runtime import Runtime

from .registry import SPECIALIST_REGISTRY
from .refinement_policy import (D_CUSTOM_REASSESSMENT_PROFILE, MAX_REASSESSMENT_CYCLES,
                                REASSESSMENT_PROMPT_VERSION, TARGETED_REASSESSMENT_PROMPT)
from .state import RunContext
from .specialists.cardiology import cardiology_agent
from .specialists.gastroenterology import gastroenterology_agent
from .specialists.general_medicine import general_medicine_agent
from .specialists.neurology import neurology_agent
from .specialists.pulmonology import pulmonology_agent

_AGENTS = {
    "Cardiology": cardiology_agent,
    "Gastroenterology": gastroenterology_agent,
    "GeneralMedicine": general_medicine_agent,
    "Neurology": neurology_agent,
    "Pulmonology": pulmonology_agent,
}

def reassessment_targets(critic_output, selected):
    """Return one request per selected specialist for material unresolved findings."""
    if critic_output is None or critic_output.status not in ("complete", "partial"):
        return {}
    claims = {claim.id: claim for claim in critic_output.claims}
    requests = {}
    for finding in critic_output.findings:
        claim = claims.get(finding.claim_id)
        if claim is None or claim.kind not in (
            "hypothesis", "specialist_finding", "medical_interpretation", "risk", "safety_concern"
        ):
            continue
        if finding.verdict not in ("contradicted", "insufficient", "unverifiable", "partially_supported"):
            continue
        if finding.action not in ("request_information", "clinical_review"):
            continue
        for role in claim.specialists:
            if role in selected and role in SPECIALIST_REGISTRY:
                requests.setdefault(role, []).append({
                    "claim_id": claim.id,
                    "claim": claim.text,
                    "critic_verdict": finding.verdict,
                    "critic_action": finding.action,
                    "critic_rationale": finding.rationale,
                    "supporting_evidence_ids": finding.supporting_evidence_ids,
                    "contradictory_evidence_ids": finding.contradictory_evidence_ids,
                    "case_statement_ids": finding.case_statement_ids,
                })
    return {role: rows for role, rows in requests.items() if rows}


def _remaining_calls(run):
    used = sum(stage.get("attempt_count", 0) for stage in run.stages.values())
    return (run.max_model_invocations - used) if run.max_model_invocations is not None else 0


def specialist_reassessment_agent(state, runtime: Runtime[RunContext]):
    run = runtime.context
    if run is None or run.refinement_profile != D_CUSTOM_REASSESSMENT_PROFILE:
        return {}
    plan = state.get("planner_output")
    successful = set(state.get("specialist_outputs", {}))
    targets = reassessment_targets(
        state.get("critic_output"),
        successful.intersection(plan.selected_specialists) if plan else set(),
    )
    if not targets:
        outcome = {"status": "not_required", "cycle": 0, "target_specialists": [],
                   "successful_specialists": [], "failed_specialists": [], "trigger_claim_ids": []}
        return {"refinement_outcome": outcome, "reassessment_outputs": {}}

    # Reserve one revised synthesis and both Critic calls before dispatching any
    # reassessment. This prevents partial use of the cycle from consuming its verifier.
    needed = len(targets) + 3
    if _remaining_calls(run) < needed:
        for role in targets:
            run.record(f"reassessment_1_{role}", "skipped", "call_budget_exhausted")
        outcome = {"status": "budget_exhausted", "cycle": 1, "target_specialists": list(targets),
                   "successful_specialists": [], "failed_specialists": list(targets),
                   "trigger_claim_ids": sorted({row["claim_id"] for rows in targets.values() for row in rows})}
        return {"refinement_outcome": outcome, "reassessment_outputs": {}}

    revised = {}
    failed = []
    for role, requests in targets.items():
        agent = _AGENTS[role]
        update = agent(
            state,
            runtime,
            reassessment_request=requests,
            stage_name=f"reassessment_1_{role}",
            output_destination="reassessment_outputs",
        )
        candidate = update.get("reassessment_outputs", {}).get(role)
        if candidate is None:
            failed.append(role)
        else:
            revised[role] = candidate

    outcome = {
        "status": "complete" if not failed else "partial" if revised else "failed",
        "cycle": MAX_REASSESSMENT_CYCLES,
        "target_specialists": list(targets),
        "successful_specialists": list(revised),
        "failed_specialists": failed,
        "trigger_claim_ids": sorted({row["claim_id"] for rows in targets.values() for row in rows}),
    }
    return {"refinement_outcome": outcome, "reassessment_outputs": revised}


def consensus_reassessment_agent(state, runtime: Runtime[RunContext]):
    run = runtime.context
    outcome = state.get("refinement_outcome") or {}
    if run is None or run.refinement_profile != D_CUSTOM_REASSESSMENT_PROFILE:
        return {}
    if not state.get("reassessment_outputs"):
        run.record("consensus_reassessment_1", "skipped", outcome.get("status", "no_revised_specialists"))
        return {}
    from .consensus.workflow import _execute_consensus

    result, metadata = _execute_consensus(state, run, stage_name="consensus_reassessment_1",
                                          downstream_reserve=2)
    run.consensus_metadata_history.append(metadata)
    outcome = {**outcome, "consensus_status": result.status, "consensus_reason": result.reason}
    return {"consensus_output": result, "revised_consensus_output": result,
            "refinement_outcome": outcome}


def critic_reverification_agent(state, runtime: Runtime[RunContext]):
    run = runtime.context
    outcome = state.get("refinement_outcome") or {}
    if run is None or run.refinement_profile != D_CUSTOM_REASSESSMENT_PROFILE:
        return {}
    if not state.get("reassessment_outputs"):
        run.record("critic_reverification_answer", "skipped", outcome.get("status", "no_revised_specialists"))
        run.record("critic_reverification_compare", "skipped", outcome.get("status", "no_revised_specialists"))
        return {}
    from .critic.workflow import run_critic

    result = run_critic(state, runtime, stage_prefix="critic_reverification_")
    outcome = {**outcome, "critic_reverification_status": result["critic_output"].status,
               "critic_reverification_termination": result["critic_output"].termination}
    return {**result, "reverification_critic_output": result["critic_output"],
            "refinement_outcome": outcome}
