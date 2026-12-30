"""Deterministic report assembly and validation against workflow sources."""

from collections import Counter
from copy import deepcopy
import json

from langchain_core.exceptions import OutputParserException
from pydantic import ValidationError

from app.consensus.aggregate import aggregate, stable_id
from app.consensus.workflow import input_from_run
from app.critic.claims import case_claims, extract_claims, structural_review
from app.critic.schemas import SEMANTIC_KINDS, AnswerBatch, Comparison, CriticInput
from app.critic.verification import scope_finding, validate_answers, validate_findings
from app.critic.workflow import allowed_edits
from app.registry import SPECIALIST_REGISTRY
from app.schemas import DEFAULT_SPECIALIST_RESPONSE_CONTRACT, EvidenceSpecialistOutput

from .schemas import (CaseOverview, ClaimView, ClinicalReport, ConsensusView, Coverage, CriticView,
                      EvidenceOrigin, EvidenceView, Execution, Participation, Reproducibility, Safety)


class ReportIntegrityError(ValueError):
    """Internal report invariant failure with a safe public error code."""


def _require(condition, code):
    if not condition:
        raise ReportIntegrityError(code)


def _registry(values, key, code):
    registry = {key(item): item for item in values}
    _require(len(registry) == len(values), code)
    return registry


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _original_claims(case):
    return case_claims(case.strip()) if isinstance(case, str) and case.strip() else []


def _reproducibility(run, latency, state=None):
    settings = run.settings.model_dump() if run.settings else {}
    if run.local_provider and hasattr(run.invoker, "provenance"):
        settings["local_runtime"] = run.invoker.provenance()
    if run.specialist_response_contract != DEFAULT_SPECIALIST_RESPONSE_CONTRACT:
        settings["specialist_response_contract"] = run.specialist_response_contract
        settings["specialist_differential_statuses"] = {
            role: stage["differential_status"] for role, stage in run.stages.items()
            if role != "planner" and "differential_status" in stage
        }
    if run.consensus_profile != "deterministic-v1":
        from app.consensus.aggregate import HYPOTHESIS_EQUIVALENCE_POLICY, HYPOTHESIS_EQUIVALENCE_SHA256

        settings["consensus_profile"] = run.consensus_profile
        settings["hypothesis_equivalence_policy"] = HYPOTHESIS_EQUIVALENCE_POLICY
        settings["hypothesis_equivalence_sha256"] = HYPOTHESIS_EQUIVALENCE_SHA256
        settings["model_invocation_ceiling"] = run.max_model_invocations
        settings["model_invocations_used"] = sum(stage.get("attempt_count", 0) for stage in run.stages.values())
        settings["consensus_status"] = run.consensus_metadata.get("status") if run.consensus_metadata else None
        settings["consensus_reason"] = run.consensus_metadata.get("reason") if run.consensus_metadata else None
    if run.critic_profile != "default-v1":
        settings["critic_profile"] = run.critic_profile
        settings["critic_invocations_reserved"] = run.reserved_model_invocations
    if run.refinement_profile != "disabled":
        settings["refinement_profile"] = run.refinement_profile
        settings["refinement_budget"] = {
            "max_cycles": 1, "model_invocation_ceiling": run.max_model_invocations,
            "reserved_downstream_invocations": run.reserved_model_invocations,
        }
        if state and state.get("refinement_outcome") is not None:
            settings["refinement"] = {
                "outcome": state["refinement_outcome"],
                "initial_consensus": state.get("initial_consensus_output").model_dump(mode="json")
                if state.get("initial_consensus_output") is not None else None,
                "initial_critic": state.get("initial_critic_output").model_dump(mode="json")
                if state.get("initial_critic_output") is not None else None,
                "reassessed_specialists": {
                    role: output.model_dump(mode="json")
                    for role, output in state.get("reassessment_outputs", {}).items()
                },
                "revised_consensus": state.get("revised_consensus_output").model_dump(mode="json")
                if state.get("revised_consensus_output") is not None else None,
                "reverification_critic": state.get("reverification_critic_output").model_dump(mode="json")
                if state.get("reverification_critic_output") is not None else None,
            }
    if run.optimize_local:
        from app.local_policy import QUALIFICATION_VERSION, VERSION

        if run.compact_local:
            from app.local_wire import VERSION as WIRE_VERSION

            settings["local_wire"] = WIRE_VERSION
        if run.local_constraints:
            from app.local_constraints import VERSION as CONSTRAINT_VERSION

            settings["reference_constraints"] = CONSTRAINT_VERSION
        settings["local_policy"] = QUALIFICATION_VERSION if run.local_qualification else VERSION
        settings["local_stages"] = {name: {
            "status": stage["status"], "reason": stage["reason"],
            "differential_status": stage.get("differential_status"),
            "attempts": [{k: attempt.get(k) for k in ("dispatched", "response_returned", "output_validated")}
                         for attempt in stage["attempts"]],
        } for name, stage in run.stages.items()}
    artifacts = {}
    if run.retrieval is not None:
        metadata = run.retrieval.metadata()
        artifacts["text"] = {key: value for key, value in metadata.items() if key != "specialists"}
        if run.retrieval.config.dense is not None:
            artifacts["text"]["rankings"] = {
                role: {**stage["ranking"], **{key: stage[key] for key in
                       ("latency_seconds", "context_bytes", "retrieved_evidence_ids", "citation_status")}}
                for role, stage in metadata["specialists"].items() if "ranking" in stage
            }
    if run.knowledge_graph is not None:
        artifacts["graph"] = {key: value for key, value in run.knowledge_graph.metadata().items()
                              if key != "specialists"}
    fingerprints = {
        name: {
            **{key: stage[key] for key in ("model_id", "generation", "prompt_sha256", "schema_sha256") if key in stage},
            "observed_model_revisions": list(dict.fromkeys(attempt["model_revision"] for attempt in stage["attempts"]
                                                          if attempt.get("model_revision"))),
        }
        for name, stage in run.stages.items() if "prompt_sha256" in stage
    }
    return Reproducibility(
        upstream_run_id=str(run.run_id), upstream_mode=run.execution_mode,
        model_settings=settings, enabled_modalities=list(artifacts), artifacts=json.loads(json.dumps(artifacts)),
        fingerprints=fingerprints, report_latency_seconds=latency,
    )


def _execution(state, run, status):
    planner = run.stages.get("planner", {})
    synthesis = state.get("consensus_output")
    review = state.get("critic_output")
    codes = list(dict.fromkeys(stage["reason"] for stage in run.stages.values()
                               if stage["status"] in ("failed", "skipped") and stage.get("reason")
                               and stage["reason"] not in ("not_selected", "planner_failed", "not_required",
                                                           "no_revised_specialists")))
    return Execution(
        workflow_status=status, planner_status=planner.get("status", "not_run"),
        planner_reason=planner.get("reason"), consensus_mode=run.consensus_config.mode,
        consensus_status=synthesis.status if synthesis else "disabled" if run.consensus_config.mode == "disabled" else "unavailable",
        critic_mode=run.critic_config.mode, critic_status=review.status if review else
        "disabled" if run.critic_config.mode == "disabled" else "unavailable", failure_codes=codes,
    )


def _participants(state, run, *, include_assessments=True):
    plan = state.get("planner_output")
    selected = set(plan.selected_specialists) if plan else set()
    if include_assessments:
        _require(set(state["specialist_outputs"]) <= selected, "invalid_specialist_attribution")
    participants = []
    for role in SPECIALIST_REGISTRY:
        stage = run.stages.get(role, {})
        statuses = {
            modality: source.stages.get(role, {}).get("status", "not_run") if source is not None else "disabled"
            for modality, source in (("text", run.retrieval), ("graph", run.knowledge_graph))
        }
        assessment = state["specialist_outputs"].get(role) if include_assessments else None
        if assessment is not None:
            _require(assessment.specialist == role and stage.get("status") == "success", "invalid_specialist_attribution")
        participants.append(Participation(
            specialist=role, status=stage.get("status", "not_run"), reason=stage.get("reason"),
            selected=role in selected, assigned_tasks=plan.tasks_for(role) if role in selected else [],
            evidence_status=statuses,
            original_assessment=EvidenceSpecialistOutput.model_validate(assessment.model_dump(exclude={"differential_status"}))
            if assessment is not None else None,
        ))
    return participants


def _base(state, run, status, started, *, safe_only=False):
    plan = state.get("planner_output")
    case = state.get("patient_case")
    raw = case if isinstance(case, str) and case.strip() else None
    excerpts = _original_claims(raw)
    return {
        "schema_version": "1.0", "report_id": stable_id("report", str(run.run_id), "1.0"),
        "validation_status": "passed", "validation_errors": [], "content_sha256": None,
        "case": CaseOverview(case_id=run.case_id, original_text=raw, planner_summary=plan.case_summary if plan else None,
                             source_statement_ids=[claim.id for claim in excerpts]),
        "execution": _execution(state, run, status), "planner": plan,
        "specialists": _participants(state, run, include_assessments=not safe_only),
        "consensus": None, "items": {}, "claims": {item.id: ClaimView(original=item) for item in excerpts},
        "hypothesis_ids": [], "hypothesis_order": "deterministic", "issues": {}, "safety": Safety(),
        "critic": CriticView(termination=None, verification_termination=None, structural_status="not_run",
                             structural_findings=[], semantic_performed=False, partial=False,
                             refinement_validation="not_run", refinement_iterations=0, original_consensus_ref=None),
        "evidence": {}, "limitations": [
            "Specialist hypotheses and reported risk signals require qualified clinical review.",
            "Source attribution and model verification do not establish clinical correctness.",
        ],
        "reproducibility": _reproducibility(run, run.clock() - started, state),
    }


def _clinical_source(state, run):
    upstream = input_from_run(state, run)
    for entry in upstream.assessments:
        if isinstance(entry.assessment, EvidenceSpecialistOutput):
            _require(entry.assessment.cited_evidence_ids() <= set(entry.evidence_ids), "invalid_specialist_citation")
    original = state.get("consensus_output")
    if original is None or original.status == "skipped":
        clinical = aggregate(upstream, "deterministic")
        return clinical, None, CriticInput(upstream=upstream, consensus=clinical)
    data = CriticInput(upstream=upstream, consensus=original)
    structural, _ = structural_review(data)
    _require(not any(issue.level == "invalid" for issue in structural), "invalid_consensus_provenance")
    return original, original, data


def _evidence(data, review, questions):
    sources = {}
    cited_by = {}
    for reference in data.upstream.evidence:
        for assessment in data.upstream.assessments:
            output = assessment.assessment
            if isinstance(output, EvidenceSpecialistOutput) and any(
                reference.evidence_id in claim.evidence_ids
                for claim in output.evidence_supported_conditions + output.evidence_supported_findings
            ):
                cited_by.setdefault(reference.evidence_id, set()).add(assessment.specialist)
        sources[reference.evidence_id] = EvidenceView(
            evidence_id=reference.evidence_id, modality=reference.modality, source=reference.source,
            excerpt=reference.excerpt,
            origins=[EvidenceOrigin(stage="retrieval", specialist=role) for role in reference.specialists],
        )
        sources[reference.evidence_id].origins.extend(
            EvidenceOrigin(stage="specialist", specialist=role)
            for role in sorted(cited_by.get(reference.evidence_id, set()))
        )
    extra = _registry(review.verification_evidence if review else [], lambda item: item.evidence_id,
                      "duplicate_verification_evidence")
    claims = {item.id: item for item in review.claims} if review else {}
    for identifier, ref in extra.items():
        previous = sources.get(identifier)
        if previous:
            _require(previous.modality == ref.modality and previous.excerpt == ref.excerpt
                     and previous.source == {key: value for key, value in ref.source.items() if key != "dataset"},
                     "conflicting_evidence_provenance")
        else:
            sources[identifier] = EvidenceView(evidence_id=identifier, modality=ref.modality, source=ref.source,
                                               excerpt=ref.excerpt, origins=[])
        _require(all(key in questions and identifier in questions[key].evidence_ids for key in ref.question_ids),
                 "invalid_verification_evidence_scope")
    for question in questions.values():
        claim = claims.get(question.claim_id)
        _require(claim is not None, "invalid_verification_claim_reference")
        for identifier in question.evidence_ids:
            source = sources.get(identifier)
            _require(source is not None, "invalid_report_evidence_reference")
            new = identifier in extra and question.id in extra[identifier].question_ids
            allowed_roles = set(claim.specialists) | {question.specialist} if identifier in claim.evidence_ids else {question.specialist}
            _require(new or any(origin.stage in ("retrieval", "specialist") and origin.specialist in allowed_roles
                                for origin in source.origins), "invalid_report_evidence_scope")
            source.origins.append(EvidenceOrigin(stage="verification", specialist=question.specialist,
                                                 question_id=question.id, retrieved_for_verification=new))
    return dict(sorted(sources.items()))


def _reviews(review, claims, evidence, questions, case_ids, original):
    if review is None or review.status == "skipped":
        return {}, {}, Coverage()
    _require(review.original_consensus_ref == stable_id("consensus", original.model_dump_json())
             and review.case_id == original.case_id, "invalid_critic_consensus_reference")
    _require(_registry(review.claims, lambda item: item.id, "duplicate_claim") == claims, "invalid_critic_claim_inventory")
    selected = set(review.selected_claim_ids)
    by_claim = _registry(questions.values(), lambda item: item.claim_id, "duplicate_question_claim")
    _require(selected == by_claim.keys() and len(selected) == len(review.selected_claim_ids)
             and all(key in claims and claims[key].kind in SEMANTIC_KINDS for key in selected),
             "invalid_selected_claims")
    findings = _registry(review.findings, lambda item: item.claim_id, "duplicate_semantic_verdict")
    answered = {answer.question_id for answer in review.answers}
    _require(findings.keys() <= selected and all(by_claim[key].id in answered for key in findings)
             and set(review.unchecked_claim_ids) == claims.keys() - findings.keys(), "invalid_semantic_coverage")
    if review.answers:
        validate_answers(AnswerBatch(answers=review.answers), questions, case_ids)
    if findings:
        verdicts = Comparison.model_validate({"findings": [
            item.model_dump(exclude={"evidence_scope"}) for item in findings.values()
        ]})
        validate_findings(verdicts, by_claim, claims, case_ids, evidence)
        _require(all(scope_finding(item, evidence) == findings[item.claim_id] for item in verdicts.findings),
                 "invalid_semantic_scope")
    edits = {}
    overlay = review.reviewed_consensus
    if overlay is not None:
        _require(review.refinement_validation == "accepted"
                 and overlay.original_consensus_ref == review.original_consensus_ref
                 and overlay.preservation == review.preservation, "invalid_refinement_provenance")
        edits = _registry(overlay.edits, lambda item: item.operation.claim_id, "duplicate_refinement")
        _require(edits.keys() <= findings.keys() and all(
            edit.operation.action in allowed_edits(claims[key], findings[key]) for key, edit in edits.items()
        ), "invalid_refinement_disposition")
    else:
        _require(review.refinement_validation != "accepted", "missing_refinement_overlay")
    eligible = sum(item.kind in SEMANTIC_KINDS for item in claims.values())
    reverified = sum(edit.reverification == "reverified" for edit in edits.values())
    coverage = Coverage(
        total=len(claims), eligible=eligible, selected=len(selected), checked=len(findings),
        unchecked=len(claims) - len(findings), selection_fraction_of_eligible=_fraction(len(selected), eligible),
        checked_fraction_of_eligible=_fraction(len(findings), eligible),
        checked_fraction_of_selected=_fraction(len(findings), len(selected)),
        verdict_counts=dict(sorted(Counter(item.verdict for item in findings.values()).items())),
        dispositions=len(edits), reverified=reverified, not_reverified=len(edits) - reverified,
    )
    return findings, edits, coverage


def assemble_report(state, run, workflow_status):
    started = run.clock()
    try:
        base = _base(state, run, workflow_status, started)
        refinement = state.get("refinement_outcome")
        if refinement and refinement.get("status") in ("partial", "failed", "budget_exhausted"):
            base["limitations"].append(
                "Critic-triggered specialist reassessment did not complete for every targeted specialist. "
                "The prior findings and unresolved concerns remain visible and require qualified review."
            )
        if workflow_status == "failed":
            reason = "planner_failed" if state["planner_output"] is None else "no_successful_specialists"
            skipped = state.get("critic_output")
            if skipped is not None and skipped.status == "skipped":
                base["critic"].termination = skipped.termination
                base["critic"].partial = skipped.partial
            base["limitations"].append("There are no successful specialist assessments to present.")
            # Preserve retrieved sources as background context, without treating
            # retrieval alone as a specialist citation or a reviewed conclusion.
            if state.get("planner_output") is not None:
                upstream = input_from_run(state, run)
                base["evidence"] = {
                    reference.evidence_id: EvidenceView(
                        evidence_id=reference.evidence_id,
                        modality=reference.modality,
                        source=reference.source,
                        excerpt=reference.excerpt,
                        origins=[EvidenceOrigin(stage="retrieval", specialist=role)
                                 for role in reference.specialists],
                    )
                    for reference in upstream.evidence
                }
            return _finish(base, run, started, "failed_upstream", "execution_only", reason)
        clinical, original, data = _clinical_source(state, run)
        review = state.get("critic_output")
        _require(review == run.report_review, "invalid_critic_handoff")
        if review and review.status != "skipped":
            _require(original is not None, "missing_critic_consensus")
        claims = _registry(extract_claims(data), lambda item: item.id, "duplicate_claim")
        questions = _registry(review.questions if review else [], lambda item: item.id, "duplicate_question")
        evidence = _evidence(data, review, questions)
        case_ids = {item.id for item in claims.values() if item.kind in ("case_report", "case_observation")}
        findings, edits, coverage = _reviews(review, claims, evidence, questions, case_ids, original)
        if review:
            _require(run.critic_metadata is not None, "missing_critic_execution_metadata")
            base["critic"] = CriticView(
                termination=review.termination, verification_termination=review.verification_termination,
                structural_status=run.critic_metadata["structural_validation"], structural_findings=review.structural_findings,
                semantic_performed=bool(findings), partial=review.partial,
                refinement_validation=review.refinement_validation, refinement_iterations=review.iterations,
                original_consensus_ref=review.original_consensus_ref, questions=list(questions.values()),
                selected_claim_ids=review.selected_claim_ids, unchecked_claim_ids=review.unchecked_claim_ids,
                coverage=coverage,
            )
        contexts = {item.hypothesis_id: item for item in clinical.hypothesis_context}
        items = {item.id: item for item in clinical.items}
        excerpts = {claim.text.casefold().rstrip(".!?"): claim.id for claim in claims.values() if claim.id in case_ids}
        views = {
            key: ClaimView(original=claim,
                           supporting_finding_ids=contexts[claim.item_id].finding_ids if claim.item_id in contexts else [],
                           case_statement_ids=list(dict.fromkeys(
                               excerpts[text] for item_id in contexts[claim.item_id].finding_ids
                               if (text := items[item_id].text.casefold().rstrip(".!?")) in excerpts
                           )) if claim.item_id in contexts else [],
                           semantic_status="provisional" if key in findings else "unchecked",
                           finding=findings.get(key), edit=edits.get(key),
                           active=key not in edits or edits[key].operation.action != "withdraw")
            for key, claim in claims.items()
        }
        for key, view in views.items():
            for identifier in view.original.evidence_ids:
                _require(identifier in evidence, "invalid_report_evidence_reference")
                evidence[identifier].specialist_claim_ids.append(key)
            if view.finding:
                for identifier in view.finding.supporting_evidence_ids:
                    evidence[identifier].supporting_claim_ids.append(key)
                for identifier in view.finding.contradictory_evidence_ids:
                    evidence[identifier].opposing_claim_ids.append(key)
        base["items"] = items
        base["claims"] = views
        ordered = [key for key, view in views.items() if view.original.kind == "hypothesis" and view.active]
        if original and original.synthesis and original.synthesis.hypotheses:
            priorities = {choice.hypothesis_id: i for i, choice in enumerate(original.synthesis.hypotheses)}
            ordered.sort(key=lambda key: priorities.get(views[key].original.item_id, len(priorities)))
            base["hypothesis_order"] = "upstream_priority"
        base["hypothesis_ids"] = ordered
        base["issues"] = {issue.id: issue for issue in clinical.issues}
        base["safety"] = Safety(
            reported_risks=clinical.reported_risks, highest_reported_concern=clinical.highest_reported_risk,
            high_risk_concerns=clinical.safety_concerns, minority_item_ids=clinical.complementary_ids,
            unresolved_issue_ids=clinical.unresolved_issue_ids,
        )
        base["evidence"] = evidence
        base["limitations"].extend(clinical.limitations)
        if review:
            base["limitations"].extend(review.limitations)
        base["limitations"] = list(dict.fromkeys(base["limitations"]))
        if original:
            base["consensus"] = ConsensusView(
                mode=original.mode, status=original.status, method=original.method, reason=original.reason,
                specialists=original.successful_specialists, agreement_ids=original.agreement_ids,
                complementary_ids=original.complementary_ids, debate_status=original.debate_status,
                debate_reason=original.debate_reason, debate_issue_id=original.debate_issue_id,
                debate_rounds=max((turn.round for turn in original.debate), default=0), debate=original.debate,
                synthesis=original.synthesis,
            )
        if len(clinical.successful_specialists) == 1:
            source, reason = "single_specialist", "one_successful_specialist"
        elif edits:
            source, reason = "reviewed_consensus", "validated_critic_dispositions"
        elif original:
            source, reason = "consensus", "original_consensus_preserved"
        else:
            source, reason = "specialists", "consensus_unavailable"
        degraded = (
            (original is not None and (original.status == "fallback" or original.debate_status == "partial"))
            or (original is None and run.consensus_config.mode != "disabled")
            or (review is not None and (review.status != "complete" or review.refinement_validation == "rejected"))
            or (state.get("refinement_outcome") is not None
                and state["refinement_outcome"].get("status") in ("partial", "failed", "budget_exhausted"))
            or any(status in ("insufficient", "unavailable") for participant in base["specialists"]
                   if participant.original_assessment is not None for status in participant.evidence_status.values())
        )
        status = "partial" if workflow_status == "partial" else "degraded" if degraded else "complete"
        return _finish(base, run, started, status, source, reason)
    except (ReportIntegrityError, ValidationError, OutputParserException) as error:
        base = _base(state, run, workflow_status, started, safe_only=True)
        base["execution"].critic_status = "invalid"
        base["validation_status"] = "failed"
        base["validation_errors"] = [str(error) if isinstance(error, ReportIntegrityError) else "report_contract_violation"]
        base["limitations"].append("The clinical presentation was withheld because report validation failed.")
        return _finish(base, run, started, "validation_failed", "execution_only", "report_validation_failed")


def _finish(base, run, started, status, source, reason):
    # Detach all nested source payloads from mutable workflow state.
    report = ClinicalReport.model_validate(deepcopy({**base, "status": status, "source": source, "source_reason": reason}))
    if run.local_provider:
        from .progress import assessment_progress

        report.reproducibility.model_settings["assessment_progress"] = assessment_progress(report)
        report.content_sha256 = None
        report = ClinicalReport.model_validate(report)
    report.reproducibility.report_latency_seconds = max(0, run.clock() - started)
    return report
