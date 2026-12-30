"""Build an auditable synthesis from specialist-owned statements and evidence."""

import re
import unicodedata
from collections import defaultdict
from hashlib import sha256
import json

from app.schemas import EvidenceSpecialistOutput, LocalEvidenceSpecialistOutput

from .schemas import (AssessmentInput, ConsensusInput, ConsensusOutput, Contribution, EvidenceReference,
                      EvidenceUse, HypothesisContext, Issue, Item)

HYPOTHESIS_EQUIVALENCE_POLICY = "explicit-medical-synonyms-v1"
HYPOTHESIS_EQUIVALENCE_GROUPS = {
    "myocardial infarction": ("heart attack", "myocardial infarction", "acute myocardial infarction"),
    "hypertension": ("high blood pressure", "hypertension"),
    "chronic obstructive pulmonary disease": ("copd", "chronic obstructive pulmonary disease"),
    "gastroesophageal reflux disease": ("gerd", "gastroesophageal reflux disease"),
    "cerebrovascular accident": ("stroke", "cerebrovascular accident"),
}
_HYPOTHESIS_ALIAS_TO_KEY = {
    normalized: canonical
    for canonical, aliases in HYPOTHESIS_EQUIVALENCE_GROUPS.items()
    for normalized in aliases
}
HYPOTHESIS_EQUIVALENCE_SHA256 = sha256(json.dumps(
    {key: list(value) for key, value in HYPOTHESIS_EQUIVALENCE_GROUPS.items()},
    sort_keys=True, separators=(",", ":"), ensure_ascii=False,
).encode()).hexdigest()


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def hypothesis_key(text: str) -> str:
    """Merge only explicitly reviewed synonyms; unknown phrases remain distinct."""
    key = normalized(text).strip(" .,:;()[]")
    return _HYPOTHESIS_ALIAS_TO_KEY.get(key, key)


def stable_id(prefix: str, *parts: str) -> str:
    return prefix + "-" + sha256("\0".join(parts).encode()).hexdigest()[:16]


def prepare_input(patient_case, plan, outputs, stages, retrieval_stages, graph_stages, *, case_id=None,
                  text_excerpts=None):
    assessments = []
    registry = {}
    for role in plan.selected_specialists:
        assessment = outputs.get(role)
        if isinstance(assessment, LocalEvidenceSpecialistOutput):
            assessment = EvidenceSpecialistOutput.model_validate(assessment.model_dump(exclude={"differential_status"}))
        model_stage = stages.get(role, {})
        evidence_status = {}
        identifiers = []
        for modality, records in (("text", retrieval_stages), ("graph", graph_stages)):
            if records is None:
                evidence_status[modality] = "disabled"
                continue
            stage = records.get(role, {})
            evidence_status[modality] = stage.get("status", "unavailable")
            supplied = set(stage.get("retrieved_evidence_ids", []))
            for source in stage.get("sources", []):
                identifier = source["evidence_id"]
                prefix = "ev-" if modality == "text" else "kg-"
                if identifier not in supplied or not identifier.startswith(prefix):
                    continue
                reference = registry.setdefault(identifier, EvidenceReference(
                    evidence_id=identifier, modality=modality, specialists=[role],
                    source={key: value for key, value in source.items() if key != "hop"},
                    excerpt=(text_excerpts or {}).get(identifier) if modality == "text" else None,
                ))
                if role not in reference.specialists:
                    reference.specialists.append(role)
                identifiers.append(identifier)
        assessments.append(AssessmentInput(
            specialist=role, tasks=plan.tasks_for(role), assessment=assessment,
            status=model_stage.get("status", "success" if assessment else "unavailable"),
            reason=model_stage.get("reason"), evidence_status=evidence_status,
            evidence_ids=list(dict.fromkeys(identifiers)), attempt_count=model_stage.get("attempt_count", 0),
        ))
    return ConsensusInput(case_id=case_id, patient_case=patient_case, planner=plan, assessments=assessments,
                          evidence=list(registry.values()))


def _collect_items(data):
    items = {}
    for entry in data.assessments:
        report = entry.assessment
        if report is None:
            continue
        fields = (
            ("hypothesis", report.possible_conditions), ("finding", report.supporting_findings),
            ("missing", report.missing_information), ("limitation", report.limitations),
        )
        conditions = defaultdict(set)
        interpretations = {}
        labels = {hypothesis_key(label) for label in report.possible_conditions}
        if isinstance(report, EvidenceSpecialistOutput):
            for claim in report.evidence_supported_conditions:
                key = hypothesis_key(claim.statement)
                if key in labels:
                    conditions[key].update(claim.evidence_ids)
                else:
                    interpretations.setdefault(key, (claim.statement, set()))[1].update(claim.evidence_ids)
            for claim in report.evidence_supported_findings:
                key = normalized(claim.statement)
                interpretations.setdefault(key, (claim.statement, set()))[1].update(claim.evidence_ids)
        allowed = set(entry.evidence_ids)
        for kind, phrases in (*fields, ("evidence_interpretation", [text for text, _ in interpretations.values()])):
            for text in phrases:
                key = hypothesis_key(text) if kind == "hypothesis" else normalized(text)
                identifier = stable_id("item", kind, key)
                cites = conditions[key] if kind == "hypothesis" else set()
                if kind == "evidence_interpretation":
                    cites = interpretations[key][1]
                contribution = Contribution(specialist=entry.specialist, original=text, evidence=[
                    EvidenceUse(evidence_id=citation, specialist=entry.specialist) for citation in sorted(cites & allowed)
                ])
                if identifier not in items:
                    items[identifier] = Item(id=identifier, kind=kind, text=text, contributions=[contribution])
                elif all(owner.specialist != entry.specialist for owner in items[identifier].contributions):
                    items[identifier].contributions.append(contribution)
    return list(items.values())


def owners(item):
    return {entry.specialist for entry in item.contributions}


def polarity(text):
    value = normalized(text).rstrip(".")
    # A narrow grammar for exact literal opposites. Compound statements need review.
    if re.search(r"\b(?:and|or|but|possible|if|history|family|prior|without|evidence|not)\b|[,;]", value):
        return "", False
    match = re.fullmatch(r"(?:no |denies )(.+)", value)
    if match:
        return match[1], False
    match = re.fullmatch(r"(.+?)(?: is| are)? (present|absent)", value)
    if match:
        return match[1], match[2] == "present"
    return value, True


def _issues(data, items, risks):
    issues = []

    def add(kind, roles, identifiers=(), material=False):
        roles, identifiers = sorted(set(roles)), sorted(set(identifiers))
        issues.append(Issue(id=stable_id("issue", kind, *roles, *identifiers), kind=kind, specialists=roles,
                            item_ids=identifiers, material=material))

    if len(set(risks.values())) > 1:
        add("risk_difference", risks, material="HIGH" in risks.values() and
            any(value in {"LOW", "MODERATE"} for value in risks.values()))

    positions = defaultdict(lambda: defaultdict(list))
    interpretations = defaultdict(set)
    by_id = {item.id: item for item in items}
    for item in items:
        if item.kind == "finding":
            phrase, present = polarity(item.text)
            if phrase:
                positions[phrase][present].append(item)
        if item.kind in ("hypothesis", "evidence_interpretation"):
            for contributor in item.contributions:
                for evidence in contributor.evidence:
                    interpretations[evidence.evidence_id].add(item.id)
    for sides in positions.values():
        if len(sides) == 2:
            competing = sides[True] + sides[False]
            roles = set().union(*(owners(item) for item in competing))
            if len(roles) > 1:
                add("explicit_contradiction", roles, [item.id for item in competing], material=True)
    for identifiers in interpretations.values():
        roles = set().union(*(owners(by_id[item_id]) for item_id in identifiers))
        if len(identifiers) > 1 and len(roles) > 1:
            add("potential_disagreement", roles, identifiers)

    missing_roles = [entry.specialist for entry in data.assessments if entry.assessment is None]
    if missing_roles:
        add("missing_assessment", missing_roles)
    missing_evidence = [entry.specialist for entry in data.assessments if entry.assessment is not None
                        and any(value not in ("available", "disabled") for value in entry.evidence_status.values())]
    if missing_evidence:
        add("missing_evidence", missing_evidence)
    missing = [item for item in items if item.kind == "missing"]
    if missing:
        add("missing_information", set().union(*(owners(item) for item in missing)), [item.id for item in missing])
    uncertain = [role for role, risk in risks.items() if risk == "UNCERTAIN"]
    if uncertain:
        uncertain_missing = [item.id for item in missing if owners(item).intersection(uncertain)]
        add("uncertain_risk", uncertain, uncertain_missing,
            material=len(uncertain) >= 2 and data.planner.complexity == "HIGH" and bool(uncertain_missing))
    return list({issue.id: issue for issue in issues}.values())


def aggregate(data: ConsensusInput, mode: str) -> ConsensusOutput:
    assessments = {entry.specialist: entry for entry in data.assessments if entry.assessment is not None}
    if not assessments:
        return ConsensusOutput(case_id=data.case_id, mode=mode, status="skipped", method="none",
                               reason="no_successful_specialists", partial=True, unavailable_specialists={
                                   entry.specialist: entry.reason or entry.status for entry in data.assessments
                               })
    risks = {role: entry.assessment.risk_level for role, entry in assessments.items()}
    items = _collect_items(data)
    issues = _issues(data, items, risks)
    findings = [item for item in items if item.kind == "finding"]
    missing = [item for item in items if item.kind == "missing"]
    contradictions = [set(issue.item_ids) for issue in issues if issue.kind == "explicit_contradiction"]
    contexts = []
    for item in items:
        if item.kind != "hypothesis":
            continue
        roles = owners(item)
        relevant = [atom.id for atom in findings if roles.intersection(owners(atom))]
        related_conflicts = {identifier for conflict in contradictions if conflict.intersection(relevant)
                             for identifier in conflict}
        contexts.append(HypothesisContext(
            hypothesis_id=item.id, finding_ids=relevant,
            missing_ids=[atom.id for atom in missing if roles.intersection(owners(atom))],
            contradictory_ids=[atom.id for atom in findings if atom.id in related_conflicts],
            evidence=[reference for contributor in item.contributions for reference in contributor.evidence],
            evidence_status={role: entry.evidence_status for role, entry in assessments.items() if role in roles},
        ))
    remaining = {entry.specialist: entry.reason or entry.status for entry in data.assessments
                 if entry.assessment is None}
    highest = next(risk for risk in ("HIGH", "MODERATE", "LOW", "UNCERTAIN") if risk in risks.values())
    single = len(assessments) == 1
    return ConsensusOutput(
        case_id=data.case_id, mode=mode, status="passthrough" if single else "complete",
        method="single_specialist" if single else "deterministic", partial=bool(remaining),
        reason="single_successful_specialist" if single else "deterministic_aggregation",
        case_summary=data.planner.case_summary, successful_specialists=list(assessments),
        unavailable_specialists=remaining, evidence_status={entry.specialist: entry.evidence_status
                                                            for entry in data.assessments},
        reported_risks=risks, highest_reported_risk=highest,
        high_risk_specialists=[role for role, risk in risks.items() if risk == "HIGH"],
        safety_concerns={role: entry.assessment.assessment for role, entry in assessments.items()
                         if risks[role] == "HIGH"},
        items=items, hypothesis_context=contexts,
        agreement_ids=[item.id for item in items if len(owners(item)) > 1],
        complementary_ids=[item.id for item in items if not single and item.kind == "hypothesis"
                           and len(owners(item)) == 1],
        issues=issues, unresolved_issue_ids=[issue.id for issue in issues],
        evidence=[reference for reference in data.evidence
                  if set(reference.specialists).intersection(assessments)],
        limitations=["Synthesis preserves specialist-reported observations and uncertainty. Clinical review is required."],
    )
