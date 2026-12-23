"""Structured intake and a patient-facing projection of the canonical report."""

from datetime import datetime
import re
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import Field, StringConstraints, field_validator, model_validator

from app.schemas import AgentOutput

from .progress import assessment_progress, retrieval_message
from .schemas import ClinicalReport

INTAKE_LABELS = {
    "age": "Age", "gender": "Gender", "chief_complaint": "Chief complaints",
    "symptoms": "Symptoms", "duration": "Duration", "severity": "Severity",
    "progression": "Progression", "conditions": "Medical conditions", "medications": "Medications",
    "allergies": "Allergies", "vitals": "Vital signs", "investigations": "Investigation results",
    "additional": "Additional clinical information",
}
Detail = Annotated[str, StringConstraints(strip_whitespace=True, max_length=1024)]
EMERGENCY = "If these symptoms are happening now, seek emergency medical help. Do not wait for this assessment."
WARNING_SOURCE = "https://www.heart.org/en/health-topics/heart-attack/warning-signs-of-a-heart-attack"


class PatientIntake(AgentOutput):
    age: Annotated[int, Field(strict=True, ge=0, le=125)] | None = None
    gender: Detail | None = None
    chief_complaint: Detail | None = None
    symptoms: Detail | None = None
    duration: Detail | None = None
    severity: Detail | None = None
    progression: Detail | None = None
    conditions: Detail | None = None
    medications: Detail | None = None
    allergies: Detail | None = None
    vitals: Detail | None = None
    investigations: Detail | None = None
    additional: Detail | None = None
    warning_signs: bool | None = Field(default=None, strict=True)
    synthetic: Annotated[bool, Field(strict=True)]

    @field_validator(*[key for key in INTAKE_LABELS if key != "age"])
    @classmethod
    def normalize(cls, value):
        if value and any(ord(char) < 32 and char not in "\n\r\t" or 0xD800 <= ord(char) <= 0xDFFF for char in value):
            raise ValueError("Unsupported characters.")
        return value or None

    @model_validator(mode="after")
    def check_complaint(self):
        if not self.synthetic or not (self.chief_complaint or self.symptoms):
            raise ValueError("Confirm a synthetic case and provide a complaint or symptom.")
        return self

    def case_text(self):
        return "\n".join(f"{label}: {getattr(self, key)}" for key, label in INTAKE_LABELS.items()
                         if getattr(self, key) is not None)


class PatientReport(AgentOutput):
    assessed_at: datetime
    notice: str | None = None
    facts: dict[str, str]
    urgent_warning: str | None
    assessment_status: str
    sections: dict[str, list[str]]
    references: dict[str, str]


def chest_and_breathing(text: str) -> bool:
    chest = re.search(r"\bchest\s+(?:pain|discomfort|pressure|tightness)\b", text, re.I)
    breathing = re.search(r"\b(?:shortness of breath|difficulty breathing|breathlessness)\b", text, re.I)
    return bool(chest and breathing)


def safety_warning(text: str, warning_signs: bool | None = None) -> str | None:
    return EMERGENCY if warning_signs or chest_and_breathing(text) else None


def graph_reference_description(source):
    first, second = (source.get(side, {}).get("name") for side in ("source_node", "target_node"))
    if not first or not second:
        return None
    label = {"indication": "indication", "contraindication": "contraindication",
             "off-label use": "off-label relationship"}.get(source.get("relation"))
    if label:
        return f"PrimeKG {label}: {first} and {second}. This graph record requires professional review."
    return f"PrimeKG association: {first} and {second}. This does not indicate a diagnosis."


def patient_text_reference(source):
    title, url = source.get("title"), source.get("url")
    if not isinstance(title, str) or not title or not isinstance(url, str):
        return None
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname:
        return None
    if parsed.hostname == "medlineplus.gov":
        title = f"{title} — MedlinePlus, National Library of Medicine"
    return title, url


def consolidated_findings(report: ClinicalReport, references: dict[str, str]) -> list[str]:
    """Project canonical, active claims; agreement does not establish clinical truth."""
    summary = report.consensus
    if report.validation_status != "passed" or summary is None or summary.status not in (
            "complete", "fallback", "passthrough"):
        return []
    roles = list(dict.fromkeys(summary.specialists))
    method = {"deterministic": "Deterministic aggregation", "single_specialist": "Single-specialist assessment",
              "llm": "Model-assisted synthesis"}.get(summary.method, "Recorded consensus")
    lines = [f"{method} ({summary.status}): {', '.join(roles)}."]
    shared = set(summary.agreement_ids)
    clinical_shared = False
    clinical_lines, shared_nonclinical = [], []
    clinical_kinds = {"hypothesis", "specialist_finding", "medical_interpretation"}
    for view in report.claims.values():
        claim = view.original
        item = report.items.get(claim.item_id)
        if not view.active or item is None:
            continue
        owners = list(dict.fromkeys(part.specialist for part in item.contributions))
        agreement = item.id in shared and len(owners) > 1
        if claim.kind not in clinical_kinds:
            if agreement and item.kind in ("limitation", "missing"):
                label = "Shared limitation" if item.kind == "limitation" else "Shared information gap"
                shared_nonclinical.append(f"{label} ({', '.join(owners)}): {claim.text}")
            continue
        clinical_shared |= agreement
        label = "Shared structured specialist claim" if agreement else "Specialist-reported claim"
        review = (f"Provisional automated evidence verdict: {view.finding.verdict.replace('_', ' ')}."
                  if view.finding else "Not semantically checked.")
        if view.edit:
            review += f" Review disposition: {view.edit.operation.action.replace('_', ' ')}."
            review += f" Reverification: {view.edit.reverification.replace('_', ' ')}."
        titles = []
        for identifier in claim.evidence_ids:
            evidence = report.evidence.get(identifier)
            if evidence and evidence.modality == "text":
                if reference := patient_text_reference(evidence.source):
                    title, url = reference
                    references[title] = url
                    titles.append(title)
        cited = (" Specialist-cited references: " + "; ".join(dict.fromkeys(titles)) + "."
                 if titles else "")
        graph_count = sum(report.evidence[identifier].modality == "graph"
                          for identifier in set(claim.evidence_ids) if identifier in report.evidence)
        if graph_count:
            cited += f" Specialist-cited graph associations: {graph_count}; associations are not diagnoses."
        clinical_lines.append(f"{label} ({', '.join(owners)}): {claim.text} {review}{cited}")
    if len(roles) > 1 and not clinical_shared:
        lines.append("No exact shared structured clinical claim was recorded.")
    lines.extend(clinical_lines)
    lines.extend(shared_nonclinical)
    if report.safety.reported_risks:
        risk = "; ".join(f"{role}: {level}" for role, level in report.safety.reported_risks.items())
        lines.append(f"Specialist-reported risk (not clinically verified): {risk}.")
    open_groups = {}
    for identifier in report.safety.unresolved_issue_ids:
        issue = report.issues.get(identifier)
        if issue is None:
            continue
        key = (issue.kind, tuple(sorted(set(issue.specialists))))
        open_groups[key] = open_groups.get(key, 0) + 1
    for (kind, owners), count in open_groups.items():
        caution = (" These flags do not establish a clinical contradiction."
                   if kind == "potential_disagreement" else " These require review.")
        lines.append(f"Unresolved review flags: {count} {kind.replace('_', ' ')} flag(s)"
                     f" ({', '.join(owners)})." + caution)
    return lines


def patient_report(report: ClinicalReport, intake: PatientIntake, assessed_at: datetime, *,
                   notice=None, local_context=None) -> PatientReport:
    optimized = "local_policy" in report.reproducibility.model_settings
    case_text = intake.case_text()
    warning = safety_warning(case_text, intake.warning_signs)
    if report.safety.highest_reported_concern == "HIGH":
        warning = warning or "A specialist flagged a serious concern. Seek urgent assessment by a qualified clinician."
    references = {"American Heart Association · Warning signs of a heart attack": WARNING_SOURCE} if chest_and_breathing(case_text) else {}
    differential = []
    for key in report.hypothesis_ids:
        view = report.claims[key]
        if not view.active:
            continue
        parts = [view.original.text]
        if view.original.item_id in report.items:
            for contribution in report.items[view.original.item_id].contributions:
                specialist = next((item.original_assessment for item in report.specialists
                                   if item.specialist == contribution.specialist), None)
                if specialist and specialist.rationale not in parts:
                    parts.append(specialist.rationale)
        for label, ids in (("Supporting observations", view.supporting_finding_ids),
                           ("Contradictory observations", view.original.contradictory_ids)):
            observations = [report.items[item].text for item in ids if item in report.items]
            if observations:
                parts.append(f"{label}: {'; '.join(observations)}")
            elif label == "Contradictory observations" and notice:
                parts.append("No contradictory observation was documented for this hypothesis.")
        finding = view.finding
        cited = list(dict.fromkeys((finding.supporting_evidence_ids if finding else []) + view.original.evidence_ids))
        titles = []
        for identifier in cited:
            evidence = report.evidence.get(identifier)
            if evidence and evidence.modality == "text":
                if reference := patient_text_reference(evidence.source):
                    title, url = reference
                    references[title] = url
                    titles.append(title)
        if titles:
            parts.append("Related references for review: " + "; ".join(dict.fromkeys(titles)))
        parts.append(finding.rationale if finding else "This possibility remains unverified.")
        if view.edit:
            action = {
                "qualify": "The conclusion needs qualification.",
                "flag": "The conclusion was flagged as uncertain.",
                "request_information": "More information is needed before relying on this conclusion.",
                "clinical_review": "This possibility needs specific clinical review.",
            }.get(view.edit.operation.action)
            if action:
                parts.append(action)
        differential.append(" ".join(part if part.endswith((".", "?", "!")) else part + "." for part in parts))
    active_claims = [view.original for view in report.claims.values() if view.active]
    assessments = [f"{entry.specialist}: {entry.original_assessment.assessment}"
                   for entry in report.specialists if entry.original_assessment]
    missing = list(dict.fromkeys(claim.text for claim in active_claims if claim.kind == "missing_information"))
    missing.extend(f"{label} was not provided." for key, label in INTAKE_LABELS.items()
                   if key in {"age", "duration", "severity", "medications", "allergies", "vitals", "investigations"}
                   and getattr(intake, key) is None)
    incomplete = report.status != "complete" or report.validation_status != "passed"
    missing_cardiology = chest_and_breathing(case_text) and not any(
        entry.specialist == "Cardiology" and entry.original_assessment for entry in report.specialists)
    incomplete = incomplete or missing_cardiology
    status = ("This assessment is incomplete. Some required analysis was unavailable."
              if incomplete else "Assessment available for qualified clinical review.")
    context_lines = []
    if local_context is not None:
        context_lines, local_refs = local_context
        references.update(local_refs)
        status = "Full specialist assessment is unavailable for this intake."
    else:
        seen_sources = set()
        for evidence in report.evidence.values():
            source = evidence.source
            if evidence.modality == "text" and evidence.excerpt:
                if reference := patient_text_reference(source):
                    title, url = reference
                    if title not in seen_sources:
                        seen_sources.add(title)
                        references[title] = url
                        context_lines.append(f"{title}: {evidence.excerpt}")
            if (evidence.modality == "graph" and (not optimized or evidence.specialist_claim_ids
                    or evidence.supporting_claim_ids or evidence.opposing_claim_ids)
                    and (description := graph_reference_description(source))):
                context_lines.append(description)
        if notice and report.reproducibility.upstream_mode != "local":
            status = "Prepared or replayed assessment available for educational review." if not incomplete else status
    summaries = [report.case.planner_summary] if report.case.planner_summary else []
    if local_context is not None:
        summaries = [value for value in (intake.chief_complaint, intake.symptoms, intake.duration) if value]
    progress = assessment_progress(report)
    support = report.critic.coverage.verdict_counts
    evidence_review = []
    if support.get("insufficient", 0):
        evidence_review.append(
            "The review found insufficient evidence for one or more assessed claims. "
            "A finished review does not confirm those claims."
        )
    if optimized and report.critic.coverage.checked == 0 and report.execution.critic_mode != "disabled":
        evidence_review.append("The assessment did not complete its clinical evidence review.")
    if support.get("contradicted", 0):
        evidence_review.append("The automated review found evidence that contradicted one or more checked claims.")
    if not progress["evidence_support_established_by_model"] and (optimized or progress["retrieval_attempted"]):
        evidence_review.append("Evidence support has not been established for this assessment.")
    if report.critic.coverage.unchecked:
        evidence_review.append("Some claims were not checked. Unchecked claims remain uncertain.")
    if report.safety.unresolved_issue_ids:
        evidence_review.append("Clinical questions remain unresolved.")
    if not context_lines or (progress["evidence_returned"] and not progress["specialist_outputs_validated"]):
        evidence_intro = retrieval_message(progress)
    else:
        evidence_intro = "These sources provide background context. Retrieval does not confirm a diagnosis."
    consolidated = [status]
    consolidated.extend(consolidated_findings(report, references))
    consolidated.append("The possible conditions above are provisional and require clinical review."
                        if differential else "No validated differential assessment is available.")
    consolidated.extend(evidence_review)
    sections = {
        "Clinical summary": summaries,
        "History of present illness": [f"{INTAKE_LABELS[key]}: {getattr(intake,key)}"
                                       for key in ("duration", "severity", "progression") if getattr(intake,key)],
        "Relevant medical history": [f"{INTAKE_LABELS[key]}: {getattr(intake,key)}"
                                     for key in ("conditions", "medications", "allergies", "investigations") if getattr(intake,key)],
        "Possible conditions": differential,
        "Specialist assessments": assessments,
        "Relevant retrieved medical information": [evidence_intro, *context_lines],
        "Missing information": missing,
        "Investigations to discuss": [claim.text for claim in active_claims if claim.kind == "further_assessment"],
        "Recommended next steps": (["Cardiology assessment was unavailable despite reported chest and breathing symptoms."]
                                   if missing_cardiology else [])
                                  + ["Discuss the symptoms, findings and remaining uncertainties with a qualified clinician."],
        "Consolidated assessment": consolidated,
        "Limitations": ["This research assessment cannot confirm or rule out a diagnosis.",
                        "The development evidence collection covers a limited range of conditions. Knowledge graph relationships show associations."],
    }
    if notice:
        sections["Limitations"].append("The demonstration provides no independent clinical verification.")
    return PatientReport(assessed_at=assessed_at, notice=notice,
                         facts={label: str(getattr(intake, key)) for key, label in INTAKE_LABELS.items()
                                if getattr(intake, key) is not None},
                         urgent_warning=warning, assessment_status=status, sections=sections, references=references)
