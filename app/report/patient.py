"""Structured intake and a patient-facing projection of the canonical report."""

from datetime import datetime
import re
from typing import Annotated
from urllib.parse import urlsplit

from pydantic import Field, StringConstraints, field_validator, model_validator

from app.schemas import AgentOutput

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


def patient_report(report: ClinicalReport, intake: PatientIntake, assessed_at: datetime, *,
                   notice=None, local_context=None) -> PatientReport:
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
                title, url = evidence.source.get("title"), evidence.source.get("url")
                if isinstance(title, str) and isinstance(url, str) and urlsplit(url).scheme == "https" and urlsplit(url).hostname:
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
                title, url = source.get("title"), source.get("url")
                if title and url and urlsplit(url).scheme == "https" and title not in seen_sources:
                    seen_sources.add(title)
                    references[title] = url
                    context_lines.append(f"{title}: {evidence.excerpt}")
            if evidence.modality == "graph":
                first, second = (source.get(side, {}).get("name") for side in ("source_node", "target_node"))
                if first and second:
                    context_lines.append(f"PrimeKG association: {first} and {second}. This does not indicate a diagnosis.")
        if notice:
            status = "Prepared or replayed assessment available for educational review." if not incomplete else status
    summaries = [report.case.planner_summary] if report.case.planner_summary else []
    if local_context is not None:
        summaries = [value for value in (intake.chief_complaint, intake.symptoms, intake.duration) if value]
    sections = {
        "Clinical summary": summaries,
        "History of present illness": [f"{INTAKE_LABELS[key]}: {getattr(intake,key)}"
                                       for key in ("duration", "severity", "progression") if getattr(intake,key)],
        "Relevant medical history": [f"{INTAKE_LABELS[key]}: {getattr(intake,key)}"
                                     for key in ("conditions", "medications", "allergies", "investigations") if getattr(intake,key)],
        "Possible conditions": differential,
        "Specialist assessments": assessments,
        "Relevant retrieved medical information": (
            ["These sources provide background context. Retrieval does not confirm a diagnosis."] + context_lines
            if context_lines else ["No relevant local evidence was available."]),
        "Missing information": missing,
        "Investigations to discuss": [claim.text for claim in active_claims if claim.kind == "further_assessment"],
        "Recommended next steps": (["Cardiology assessment was unavailable despite reported chest and breathing symptoms."]
                                   if missing_cardiology else [])
                                  + ["Discuss the symptoms, findings and remaining uncertainties with a qualified clinician."],
        "Consolidated assessment": [status, "The possible conditions above are provisional and require clinical review."],
        "Limitations": ["This research assessment cannot confirm or rule out a diagnosis.",
                        "The development evidence collection covers a limited range of conditions. Knowledge graph relationships show associations."],
    }
    if notice:
        sections["Limitations"].append("The demonstration provides no independent clinical verification.")
    return PatientReport(assessed_at=assessed_at, notice=notice,
                         facts={label: str(getattr(intake, key)) for key, label in INTAKE_LABELS.items()
                                if getattr(intake, key) is not None},
                         urgent_warning=warning, assessment_status=status, sections=sections, references=references)
