"""Source-based claim extraction and structural checks, without model calls."""

import re

from langchain_core.exceptions import OutputParserException

from app.consensus.aggregate import aggregate, stable_id
from app.consensus.workflow import check_synthesis, recorded_resolution

from .schemas import Claim, Preservation, StructuralFinding

SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n+")
GRAPH_OVERCLAIM = re.compile(
    r"\b(?:causes?|caused|cures?|proves?|confirms? (?:the |a )?diagnos\w*|definitive diagnosis)\b", re.I,
)
COMMON_ITEMS = {"hypothesis": "hypothesis", "finding": "specialist_finding",
                "evidence_interpretation": "medical_interpretation",
                "missing": "missing_information", "limitation": "uncertainty"}
SEMANTIC_KINDS = {"hypothesis", "specialist_finding", "medical_interpretation",
                  "graph_relationship", "risk", "safety_concern"}


def case_claims(case):
    statements = []
    for index, source in enumerate(SENTENCE_BOUNDARY.split(case)):
        text = source.strip()
        if not text:
            continue
        kind = "case_report"
        if re.match(r"^(?:exam(?:ination)?|on exam|measured|recorded|vital signs|laboratory)\b", text, re.I):
            kind = "case_observation"
        statements.append(Claim(id=stable_id("claim", kind, str(index), text), text=text,
                                kind=kind, protected=True))
    return statements


def extract_claims(data):
    consensus = data.consensus
    claims = case_claims(data.upstream.patient_case)
    high = set(consensus.high_risk_specialists)
    complementary = set(consensus.complementary_ids)
    issue_memberships = {}
    related_conflicts = {}
    for issue in consensus.issues:
        for item_id in issue.item_ids:
            issue_memberships.setdefault(item_id, []).append(issue.id)
            if issue.kind == "explicit_contradiction":
                related_conflicts.setdefault(item_id, []).extend(other for other in issue.item_ids if other != item_id)
    contexts = {context.hypothesis_id: context for context in consensus.hypothesis_context}
    for item in consensus.items:
        context = contexts.get(item.id)
        roles = [part.specialist for part in item.contributions]
        kind = COMMON_ITEMS[item.kind]
        if kind == "missing_information" and re.match(r"^(?:assess|check|clarify|review|obtain)\b", item.text, re.I):
            kind = "further_assessment"
        cites = sorted({ref.evidence_id for part in item.contributions for ref in part.evidence})
        claims.append(Claim(
            id=stable_id("claim", item.id), kind=kind, text=item.text, item_id=item.id, specialists=roles,
            evidence_ids=cites, issue_ids=issue_memberships.get(item.id, []),
            contradictory_ids=context.contradictory_ids if context else related_conflicts.get(item.id, []),
            missing_ids=context.missing_ids if context else [],
            protected=bool(high.intersection(roles) or item.id in complementary
                           or kind in ("missing_information", "further_assessment", "uncertainty")),
        ))
    for role, risk in consensus.reported_risks.items():
        claims.append(Claim(id=stable_id("claim", "risk", role), kind="risk",
                            text=f"{role} reported {risk} risk.", specialists=[role], protected=True))
    for role, concern in consensus.safety_concerns.items():
        claims.append(Claim(id=stable_id("claim", "safety", role), kind="safety_concern", text=concern,
                            specialists=[role], protected=True))
    used = {identifier for claim in claims for identifier in claim.evidence_ids}
    for reference in consensus.evidence:
        if reference.modality != "graph" or reference.evidence_id not in used:
            continue
        edge = reference.source
        if not all(isinstance(edge.get(key), dict) and edge[key].get("name")
                   for key in ("source_node", "target_node")) or not edge.get("relation"):
            continue
        claims.append(Claim(
            id=stable_id("claim", "graph", reference.evidence_id), kind="graph_relationship",
            text=f"{edge['source_node']['name']} → {edge['target_node']['name']} ({edge['relation']})",
            specialists=reference.specialists, evidence_ids=[reference.evidence_id], atomicity="source_statement",
        ))
    for issue in consensus.issues:
        if issue.id in consensus.unresolved_issue_ids:
            claims.append(Claim(id=stable_id("claim", issue.id), kind="uncertainty",
                                text=issue.kind.replace("_", " "), specialists=issue.specialists,
                                issue_ids=[issue.id], contradictory_ids=issue.item_ids, protected=True))
    return claims


def _preserve(original, baseline):
    unresolved = list(baseline.unresolved_issue_ids)
    focus = next((issue for issue in baseline.issues if issue.id == original.debate_issue_id), None)
    if original.debate and focus and original.debate_reason == "resolved_by_withdrawal":
        last_round = max(turn.round for turn in original.debate)
        revisions = {turn.specialist: turn.revision for turn in original.debate
                     if turn.round == last_round and turn.status == "success" and turn.revision is not None}
        items = {item.id: item for item in baseline.items}
        if all(revision.specialist == role and revision.issue_id == focus.id
               and set(revision.withdraw_ids).issubset({
                   item_id for item_id in focus.item_ids
                   if any(part.specialist == role for part in items[item_id].contributions)
               }) and (bool(revision.withdraw_ids) == (revision.position == "withdraw"))
               for role, revision in revisions.items()) and recorded_resolution(focus, items, revisions):
            unresolved.remove(focus.id)
    return Preservation(
        high_risk_concerns=baseline.safety_concerns, minority_item_ids=baseline.complementary_ids,
        minority_hypotheses={item.id: item.text for item in baseline.items if item.id in baseline.complementary_ids},
        missing_item_ids=[item.id for item in baseline.items if item.kind == "missing"],
        missing_information={item.id: item.text for item in baseline.items if item.kind == "missing"},
        unresolved_issue_ids=unresolved, unavailable_specialists=baseline.unavailable_specialists,
        open_issues=[issue for issue in baseline.issues if issue.id in unresolved],
        evidence_status=baseline.evidence_status,
    )


def structural_review(data):
    """Check integrity against the independent, deterministic upstream projection."""
    original = data.consensus
    baseline = aggregate(data.upstream, original.mode)
    preservation = _preserve(original, baseline)
    issues = []

    def record(code, ref=None, level="invalid"):
        issues.append(StructuralFinding(code=code, reference_id=ref, level=level))

    upstream_refs = {entry.evidence_id: entry for entry in baseline.evidence}
    actual_refs = {}
    for entry in original.evidence:
        identifier = entry.evidence_id
        if identifier in actual_refs or len(set(entry.specialists)) != len(entry.specialists):
            record("duplicate_evidence", identifier)
        actual_refs[identifier] = entry
        expected = upstream_refs.get(identifier)
        if not expected:
            record("unknown_evidence", identifier)
        elif entry != expected:
            if entry.modality == "graph" and any(entry.source.get(key) != expected.source.get(key)
                                                 for key in ("source_node", "target_node", "relation")):
                record("graph_relationship_mismatch", identifier)
            else:
                record("evidence_provenance_mismatch", identifier)
    for identifier in upstream_refs.keys() - actual_refs.keys():
        record("missing_evidence_provenance", identifier)

    baseline_items = {entry.id: entry for entry in baseline.items}
    existing = set()
    for item in original.items:
        expected = baseline_items.get(item.id)
        if not expected or item.id in existing:
            record("invalid_item_reference", item.id)
        if item.kind == "finding" and (not expected or expected.text != item.text):
            record("unsupported_patient_finding", item.id)
        if expected and item != expected:
            record("item_provenance_mismatch", item.id)
        existing.add(item.id)
        for owner in item.contributions:
            if owner.specialist not in baseline.successful_specialists:
                record("invalid_specialist", item.id)
            for ref in owner.evidence:
                source = upstream_refs.get(ref.evidence_id)
                if ref.evidence_id not in actual_refs or not source:
                    record("unknown_evidence", item.id)
                elif ref.specialist != owner.specialist or owner.specialist not in source.specialists:
                    record("cross_context_evidence", item.id)
            refs = {ref.evidence_id for ref in owner.evidence}
            if refs and all(ref in upstream_refs and upstream_refs[ref].modality == "graph" for ref in refs):
                if GRAPH_OVERCLAIM.search(owner.original):
                    record("graph_association_overclaim", item.id, "conflict")

    for identifier in baseline_items.keys() - existing:
        record("missing_information" if identifier in preservation.missing_item_ids else "omitted_item", identifier)
    for role, concern in preservation.high_risk_concerns.items():
        if original.safety_concerns.get(role) != concern or role not in original.high_risk_specialists:
            record("missing_high_risk_concern", role)
    if (original.safety_concerns != baseline.safety_concerns
            or original.high_risk_specialists != baseline.high_risk_specialists):
        record("safety_attribution_mismatch")
    for identifier in set(preservation.unresolved_issue_ids) - set(original.unresolved_issue_ids):
        record("omitted_unresolved_issue", identifier)
    for identifier in set(original.unresolved_issue_ids) - {issue.id for issue in baseline.issues}:
        record("invalid_issue_reference", identifier)
    if original.evidence_status != baseline.evidence_status:
        record("evidence_availability_mismatch")
    if (original.hypothesis_context != baseline.hypothesis_context or original.issues != baseline.issues
            or original.agreement_ids != baseline.agreement_ids
            or original.complementary_ids != baseline.complementary_ids):
        record("consensus_context_mismatch")
    refinable_status = baseline.status == "complete" and original.mode in ("single", "adaptive")
    status = "fallback" if original.status == "fallback" and refinable_status else baseline.status
    methods = {baseline.method}
    if refinable_status and original.status == "complete":
        methods.add("llm")
    if (original.status != status or original.partial != baseline.partial or original.case_id != baseline.case_id
            or original.method not in methods
            or original.successful_specialists != baseline.successful_specialists
            or original.unavailable_specialists != baseline.unavailable_specialists
            or original.reported_risks != baseline.reported_risks
            or original.highest_reported_risk != baseline.highest_reported_risk
            or (original.method == "llm") != (original.synthesis is not None)):
        record("execution_status_mismatch")
    if original.synthesis:
        try:
            check_synthesis(baseline, original.synthesis)
        except OutputParserException:
            record("invalid_synthesis_reference")
    for issue in baseline.issues:
        if issue.id in preservation.unresolved_issue_ids:
            if issue.kind == "explicit_contradiction":
                record("literal_contradiction", issue.id, "conflict")
            elif issue.kind in ("missing_evidence", "missing_information", "missing_assessment"):
                record(issue.kind, issue.id, "gap")
    unique = {(item.code, item.reference_id, item.level): item for item in issues}
    return sorted(unique.values(), key=lambda item: (item.level, item.code, item.reference_id or "")), preservation
