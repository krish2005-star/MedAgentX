"""Render the same validated report as Markdown for local review."""

import html
import re

from .schemas import ClinicalReport

MARKDOWN = re.compile(r"([\\`*_{}\[\]()#+.!|>~-])")


def _text(value):
    return MARKDOWN.sub(r"\\\1", html.escape(" ".join(str(value).split()), quote=False))


def _code(value):
    return "`" + html.escape(" ".join(str(value).split()), quote=False).replace("`", "&#96;") + "`"


def _ids(values):
    return ", ".join(map(_code, values)) or "None recorded"


def _label(value):
    return _text(value.replace("_", " ")) if value else "None recorded"


def _fraction(value):
    return "Unavailable (zero denominator)" if value is None else f"{value:.1%}"


def render_markdown(report: ClinicalReport) -> str:
    case, execution = report.case, report.execution
    lines = [
        "# MedAgentX clinical decision support report",
        "",
        f"**{report.clinical_review_notice}**",
        "",
        f"- Case ID: {_text(case.case_id or 'Unspecified')}",
        f"- Report ID: {_code(report.report_id)}",
        f"- Schema: {_code(report.schema_version)}",
        f"- Content SHA-256: {_code(report.content_sha256)}",
        f"- Execution mode: {_label(report.reproducibility.upstream_mode)}",
        f"- Upstream workflow: {_label(execution.workflow_status)}",
        f"- Report: {_label(report.status)} · source {_label(report.source)} · {_label(report.source_reason)}",
        f"- Report validation: {_label(report.validation_status)}",
        f"- Planner: {_label(execution.planner_status)} · {_label(execution.planner_reason)}",
        f"- Failure codes: {_ids(execution.failure_codes + report.validation_errors)}",
        "",
        "## Case and routing",
        "",
        f"- Original case: {_text(case.original_text or 'Unavailable')}",
        f"- Planner summary: {_text(case.planner_summary or 'Unavailable')}",
    ]
    if report.reproducibility.upstream_mode == "local":
        from .progress import assessment_progress

        progress = assessment_progress(report)
        lines += ["", "## Assessment progress", ""]
        lines.extend(f"- {_label(key)}: {str(value).lower()}" for key, value in progress.items())
        lines += ["", "## Routing details", ""]
    local_stages = report.reproducibility.model_settings.get("local_stages", {})
    if local_stages:
        lines += ["", "## Local stage outcomes", ""]
        for stage, record in local_stages.items():
            attempts = record["attempts"]
            dispatches = ("unavailable" if any(attempt["dispatched"] is None for attempt in attempts)
                          else str(sum(attempt["dispatched"] for attempt in attempts)))
            returned = sum(attempt["response_returned"] is True for attempt in attempts)
            validated = sum(attempt["output_validated"] is True for attempt in attempts)
            lines.append(f"- {_text(stage)} · {_label(record['status'])} · {_label(record['reason'])} · "
                         f"{dispatches} dispatched, {returned} returned, {validated} validated")
    if report.planner:
        lines += [
            f"- Complexity: {_text(report.planner.complexity)}",
            f"- Selected: {_ids(report.planner.selected_specialists)}",
            f"- Routing rationale: {_text(report.planner.routing_rationale)}",
        ]
    excerpts = [report.claims[key].original for key in case.source_statement_ids]
    lines += [f"- Case excerpt ({_label(item.kind)}), {_code(item.id)}: {_text(item.text)}" for item in excerpts]

    lines += ["", "## Specialist participation", ""]
    for participant in report.specialists:
        description = _label(participant.status)
        if participant.reason:
            description += f" · {_label(participant.reason)}"
        evidence = ", ".join(f"{name} {_label(status)}" for name, status in sorted(participant.evidence_status.items()))
        lines.append(f"- **{participant.specialist}** · {description} · {evidence}")
        lines.extend(f"  - Assigned task: {_text(task)}" for task in participant.assigned_tasks)
        if participant.original_assessment:
            entry = participant.original_assessment
            lines.extend([f"  - Original assessment excerpt: {_text(entry.assessment)}",
                          f"  - Original rationale: {_text(entry.rationale)}"])

    if report.source != "execution_only":
        lines += ["", "## Reported risk and safety", "",
                  f"- Highest reported specialist concern: {_text(report.safety.highest_reported_concern or 'Unavailable')}",
                  "- Reported risk classifications require clinical review."]
        for role, risk in sorted(report.safety.reported_risks.items()):
            lines.append(f"- {role}: {_text(risk)}")
        for role, concern in sorted(report.safety.high_risk_concerns.items()):
            lines.append(f"- {role} high-risk concern: {_text(concern)}")
        lines.append(f"- Preserved minority findings and hypotheses: {_ids(report.safety.minority_item_ids)}")
        lines += ["", "## Active hypotheses", ""]
        if report.hypothesis_ids:
            lines.append("Order follows upstream prioritization." if report.hypothesis_order == "upstream_priority"
                         else "Entries follow deterministic source order.")
            lines.append("")
        else:
            lines.append("No active hypotheses are available.")
        for identifier in report.hypothesis_ids:
            entry = report.claims[identifier]
            claim = entry.original
            lines.extend([
                _claim_line(entry),
                f"  - Specialist statements: {_ids(entry.supporting_finding_ids)}",
                f"  - Matching original case excerpts: {_ids(entry.case_statement_ids)}",
                f"  - Specialist evidence: {_ids(claim.evidence_ids)}",
                f"  - Contradictory items: {_ids(claim.contradictory_ids)}",
                f"  - Missing-information items: {_ids(claim.missing_ids)}",
            ])
        sections = (
            ("Specialist findings and interpretations", {"specialist_finding", "medical_interpretation"}),
            ("Missing information and suggested further assessment", {"missing_information", "further_assessment"}),
            ("Withdrawn claims — audit history", set()),
        )
        for heading, kinds in sections:
            lines += ["", f"## {heading}", ""]
            entries = [entry for _, entry in sorted(report.claims.items())
                       if (entry.active and entry.original.kind in kinds) or (not kinds and not entry.active)]
            lines.extend([_claim_line(entry) for entry in entries] or ["None recorded."])

    lines += ["", "## Consensus and unresolved issues", "",
              f"- Consensus: {_label(execution.consensus_mode)} · {_label(execution.consensus_status)}"]
    consensus = report.consensus
    if consensus:
        lines += [f"- Method: {_label(consensus.method)} · {_label(consensus.reason)}",
                  f"- Participants: {_ids(consensus.specialists)}",
                  f"- Agreement items: {_ids(consensus.agreement_ids)}",
                  f"- Debate: {_label(consensus.debate_status)} · {_label(consensus.debate_reason)} · "
                  f"{consensus.debate_rounds} rounds · issue {_ids([consensus.debate_issue_id] if consensus.debate_issue_id else [])}"]
        if consensus.agreement_ids:
            lines.extend(f"  - {_code(key)} · {_text(report.items[key].text)}" for key in consensus.agreement_ids)
        if consensus.synthesis and consensus.synthesis.priority_missing_ids:
            lines.append(f"- Upstream priorities for missing information: {_ids(consensus.synthesis.priority_missing_ids)}")
        for turn in consensus.debate:
            position = f" · {_label(turn.revision.position)}" if turn.revision else ""
            lines.append(f"  - Round {turn.round}, {turn.specialist}: {_label(turn.status)}{position}")
    for _, issue in sorted(report.issues.items()):
        issue_status = "unresolved" if issue.id in report.safety.unresolved_issue_ids else "recorded"
        lines.append(f"- {_label(issue.kind)} · {issue_status} · {_code(issue.id)} · specialists {_ids(issue.specialists)} "
                     f"· items {_ids(issue.item_ids)}")

    lines += ["", "## Critic and verification coverage", "",
              f"- Mode and status: {_label(execution.critic_mode)} · {_label(execution.critic_status)}",
              f"- Structural review: {_label(report.critic.structural_status)}",
              f"- Partial Critic execution: {'Yes' if report.critic.partial else 'No'}",
              f"- Semantic comparison performed: {'Yes' if report.critic.semantic_performed else 'No'}",
              f"- Verification termination: {_label(report.critic.verification_termination)}",
              f"- Critic termination: {_label(report.critic.termination)}",
              f"- Refinement: {_label(report.critic.refinement_validation)} · {report.critic.refinement_iterations} iterations"]
    for item in report.critic.structural_findings:
        lines.append(f"- Structural {_label(item.level)}: {_label(item.code)} · {_ids([item.reference_id] if item.reference_id else [])}")
    coverage = report.critic.coverage
    if report.critic.original_consensus_ref:
        lines.extend([
            f"- Inventory: {coverage.total} total, {coverage.eligible} eligible, {coverage.selected} selected, "
            f"{coverage.checked} checked, {coverage.unchecked} unchecked.",
            f"- Selected / eligible: {_fraction(coverage.selection_fraction_of_eligible)}",
            f"- Checked / eligible: {_fraction(coverage.checked_fraction_of_eligible)}",
            f"- Checked / selected: {_fraction(coverage.checked_fraction_of_selected)}",
            f"- Dispositions: {coverage.dispositions} total, {coverage.reverified} reverified, "
            f"{coverage.not_reverified} not reverified.",
            "- Verdict counts: " + (", ".join(f"{_label(key)} {value}" for key, value in sorted(coverage.verdict_counts.items()))
                                     or "None recorded"),
        ])
    else:
        lines.append("- Critic coverage unavailable.")
    lines.append("- Coverage measures model comparison of recorded claims. Clinical accuracy requires separate evaluation.")
    for _, entry in sorted(report.claims.items()):
        if not entry.finding:
            continue
        finding = entry.finding
        lines += [
            f"- {_code(entry.original.id)} · provisional {_label(finding.verdict)} · {_label(finding.evidence_scope)}",
            f"  - Rationale: {_text(finding.rationale)}",
            f"  - Supporting evidence: {_ids(finding.supporting_evidence_ids)}",
            f"  - Opposing evidence: {_ids(finding.contradictory_evidence_ids)}",
            f"  - Case excerpts: {_ids(finding.case_statement_ids)}",
        ]
        lines.extend(f"  - Limitation: {_text(note)}" for note in finding.limitations)
        if entry.edit:
            lines.append(f"  - Disposition: {_label(entry.edit.operation.action)} · {_label(entry.edit.reverification)}")

    lines += ["", "## Evidence sources", ""]
    for modality, heading in (("text", "Text evidence"), ("graph", "Graph associations")):
        lines.extend([f"### {heading}", ""])
        references = [item for _, item in sorted(report.evidence.items()) if item.modality == modality]
        if not references:
            lines.append("No references available.")
        for item in references:
            source = item.source
            if modality == "text":
                name = _text(source.get("title", source.get("document_id", "Source")))
                detail = _text(source.get("url", "URL unavailable"))
            else:
                name = " → ".join(_text(source.get(key, {}).get("name", "Unknown"))
                                  for key in ("source_node", "target_node"))
                detail = _text(source.get("relation", "Relationship unavailable"))
            lines.append(f"- {_code(item.evidence_id)} · {name} · {detail}")
            for origin in item.origins:
                label = "critic retrieval" if origin.retrieved_for_verification else origin.stage
                question = f" · {_code(origin.question_id)}" if origin.question_id else ""
                lines.append(f"  - {_label(label)} · {origin.specialist}{question}")
            lines.append(f"  - Specialist citations: {_ids(item.specialist_claim_ids)}"
                         f" · provisional support: {_ids(item.supporting_claim_ids)}"
                         f" · provisional opposition: {_ids(item.opposing_claim_ids)}")
        lines.append("")
    lines.extend(["## Limitations", ""])
    lines.extend(f"- {_text(item)}" for item in report.limitations)
    return "\n".join(lines) + "\n"


def _claim_line(entry):
    claim = entry.original
    status = "unchecked" if entry.finding is None else f"provisional {_label(entry.finding.verdict)}"
    if entry.edit:
        status += f" · {_label(entry.edit.operation.action)} · {_label(entry.edit.reverification)}"
    if claim.protected:
        status += " · protected"
    return f"- {_code(claim.id)} · {_text(claim.text)} · {_ids(claim.specialists)} · {status}"
