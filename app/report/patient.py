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
    "age": "Age", "gender": "Gender", "chief_complaint": "Chief complaint",
    "symptoms": "Symptoms", "duration": "Duration", "severity": "Severity",
    "progression": "Progression", "conditions": "Medical conditions", "medications": "Medications",
    "allergies": "Allergies", "vitals": "Vital signs", "investigations": "Investigation results",
    "additional": "Additional clinical information",
}
_SPECIALTY_DISPLAY_NAMES = {
    "Cardiology": "Cardiology",
    "Neurology": "Neurology",
    "Pulmonology": "Pulmonology",
    "Gastroenterology": "Gastroenterology",
    "GeneralMedicine": "General Medicine",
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
    report_id: str | None = None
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


def evidence_reference(evidence, references: dict[str, str]) -> str:
    if evidence.modality == "graph":
        return graph_reference_description(evidence.source) or "Knowledge graph relationship (general association)"
    if reference := patient_text_reference(evidence.source):
        title, url = reference
        references[title] = url
        return title
    return "Text evidence source (link unavailable)"


def patient_limitations(report: ClinicalReport, notice) -> list[str]:
    lines = [
        "This automated report cannot confirm or rule out a medical condition.",
        "A qualified clinician should review the report before care decisions are made.",
    ]
    mappings = (
        ("Specialist hypotheses", "Possible conditions and reported risk levels are provisional, not diagnoses.",
         bool(report.hypothesis_ids)),
        ("Source attribution", "A source citation or automated check does not prove a conclusion is medically correct.",
         bool(report.evidence)),
        ("Synthesis preserves", "The combined assessment retains reported observations and uncertainty.",
         report.consensus is not None),
        ("Compound statements", "Some supplied statements contain multiple details and remain in their original wording.", True),
        ("Case excerpts", "Some supplied statements contain multiple details and remain in their original wording.", True),
        ("Structural and model checks", "Automated checks can miss errors and do not measure medical accuracy.", True),
        ("D-CUSTOM semantic review", "Automated evidence review may be incomplete; unchecked claims remain uncertain.",
         report.reproducibility.model_settings.get("critic_profile") == "d-custom-semantic-critic-v1"),
    )
    for source in report.limitations:
        mapped = next(((text, applicable) for prefix, text, applicable in mappings
                       if source.startswith(prefix)), None)
        if mapped is not None:
            text, applicable = mapped
            if applicable and text not in lines:
                lines.append(text)
        else:
            lines.append("An additional limitation applies; review the report with a qualified clinician.")
    if report.status != "complete" or report.validation_status != "passed":
        lines.append("Some parts of the assessment did not finish. Only validated available information is shown.")
    if notice:
        lines.append("This educational example has not been independently clinically verified.")
    return list(dict.fromkeys(lines))


def patient_risk_text(level: str) -> str:
    return {
        "HIGH": "a high level of concern",
        "MODERATE": "a moderate level of concern",
        "LOW": "a low level of concern",
        "UNCERTAIN": "no clear urgency level",
    }.get(level.upper(), "an unconfirmed urgency level")


def _patient_facing_agent_text(text: str) -> str:
    """Replace canonical internal role tokens in projected report prose."""
    for identifier, display_name in _SPECIALTY_DISPLAY_NAMES.items():
        text = text.replace(identifier, display_name)
    return text


def consolidated_findings(report: ClinicalReport, references: dict[str, str]) -> list[str]:
    """Project reviewed claims without exposing separate agent narratives."""
    summary = report.consensus
    if report.validation_status != "passed" or summary is None or summary.status not in (
            "complete", "fallback", "passthrough"):
        return ["A validated integrated clinical summary is not available from this assessment."]
    if summary.status == "fallback":
        lines = ["Some combined findings were unavailable. This summary shows only information that passed report checks."]
    elif summary.method == "single_specialist" or summary.status == "passthrough":
        lines = ["The summary reflects one completed assessment."]
    elif summary.method == "llm":
        lines = ["The available findings were combined with model assistance."]
    else:
        lines = ["The available findings were combined into this assessment."]
    shared = set(summary.agreement_ids)
    clinical_lines, shared_nonclinical = [], []
    clinical_kinds = {"hypothesis", "specialist_finding", "medical_interpretation"}
    for view in report.claims.values():
        claim = view.original
        item = report.items.get(claim.item_id)
        if not view.active or item is None:
            continue
        agreement = item.id in shared and len(item.contributions) > 1
        if claim.kind not in clinical_kinds:
            if agreement and item.kind in ("limitation", "missing"):
                label = "A shared limitation" if item.kind == "limitation" else "A shared information gap"
                shared_nonclinical.append(f"{label}: {claim.text}")
            continue
        if claim.kind == "specialist_finding":
            verdict = view.finding.verdict if view.finding else None
            if verdict in ("supported", "partially_supported"):
                label = "The automated review provisionally supported this assessment finding"
            elif verdict == "contradicted":
                label = "The automated review found evidence against this assessment finding"
            elif verdict in ("insufficient", "unverifiable"):
                label = "The assessment finding remains uncertain"
            else:
                label = "The assessment proposed this unverified finding for review"
            clinical_lines.append(
                f"{label} (not confirmed as information you provided): {claim.text}"
            )
        else:
            label = "A conclusion recorded by the combined assessment" if agreement else "A possible interpretation"
            clinical_lines.append(f"{label}: {claim.text}")
    lines.extend(clinical_lines)
    lines.extend(shared_nonclinical)
    open_groups = {}
    for identifier in report.safety.unresolved_issue_ids:
        issue = report.issues.get(identifier)
        if issue is None:
            continue
        key = issue.kind
        open_groups[key] = open_groups.get(key, 0) + 1
    for kind, count in open_groups.items():
        readable_kind = {
            "potential_disagreement": "possible disagreement",
            "missing_information": "information gap",
            "unsupported_claim": "unsupported statement",
        }.get(kind, "review concern")
        caution = (" These flags do not by themselves prove that the findings conflict."
                   if kind == "potential_disagreement" else " These need qualified review.")
        lines.append(f"Unresolved concerns: {count} {readable_kind} item(s)." + caution)
    return lines


def patient_report(report: ClinicalReport, intake: PatientIntake, assessed_at: datetime, *,
                   notice=None, local_context=None) -> PatientReport:
    optimized = "local_policy" in report.reproducibility.model_settings
    case_text = intake.case_text()
    warning = safety_warning(case_text, intake.warning_signs)
    if report.safety.highest_reported_concern == "HIGH":
        warning = warning or "The assessment flagged a serious concern. Seek urgent assessment by a qualified clinician."
    refinement = report.reproducibility.model_settings.get("refinement", {})
    initial_consensus = refinement.get("initial_consensus") if isinstance(refinement, dict) else None
    prior_safety = []
    if isinstance(initial_consensus, dict):
        initial_concerns = initial_consensus.get("safety_concerns", {})
        current_concerns = set(report.safety.high_risk_concerns.values())
        for role in initial_consensus.get("high_risk_specialists", []):
            specialty = _SPECIALTY_DISPLAY_NAMES.get(role, "a medical specialist")
            concern = initial_concerns.get(role) or f"A prior assessment pass reported a {specialty} risk concern."
            if concern not in current_concerns:
                prior_safety.append(
                    "A prior assessment pass raised this safety concern, which remains in the workflow record: "
                    f"{_patient_facing_agent_text(concern)} Qualified clinical review is required."
                )
    references = {"American Heart Association · Warning signs of a heart attack": WARNING_SOURCE} if chest_and_breathing(case_text) else {}
    differential = []
    for key in report.hypothesis_ids:
        view = report.claims[key]
        if not view.active:
            continue
        parts = [f"Possible condition or explanation: {view.original.text}"]
        for label, ids in (("Supporting observations noted by the assessment (not independently confirmed)",
                            view.supporting_finding_ids),
                           ("Opposing findings noted by the assessment (not independently confirmed)",
                            view.original.contradictory_ids)):
            observations = list(dict.fromkeys(report.items[item].text for item in ids if item in report.items))
            if observations:
                parts.append(f"{label}: {'; '.join(observations)}")
        finding = view.finding
        if finding:
            observations = [report.claims[item].original.text for item in finding.case_statement_ids
                            if item in report.claims]
            if observations:
                parts.append("Related information you provided: " + "; ".join(dict.fromkeys(observations)))
            opposed = [evidence_reference(report.evidence[item], references)
                       for item in finding.contradictory_evidence_ids if item in report.evidence]
            if opposed:
                parts.append("Evidence cited as opposing this possibility: " + "; ".join(dict.fromkeys(opposed)))
        support_ids = list(dict.fromkeys((finding.supporting_evidence_ids if finding else [])
                                         + view.original.evidence_ids))
        cited_items = [evidence_reference(report.evidence[item], references)
                       for item in support_ids if item in report.evidence]
        cited_items = list(dict.fromkeys(cited_items))
        if cited_items:
            parts.append("Related evidence references: " + "; ".join(cited_items))
        if finding is None:
            parts.append("This possibility has not been checked by the automated evidence review and is not established.")
        elif finding.verdict == "contradicted":
            parts.append("The automated evidence review found opposing evidence; this possibility is not established.")
            parts.append(finding.rationale)
        elif finding.verdict in ("insufficient", "unverifiable"):
            parts.append("Available information was insufficient to establish this possibility; it remains uncertain.")
            parts.append(finding.rationale)
        else:
            parts.append("The automated evidence review provisionally found support. This does not confirm a condition or diagnosis.")
            parts.append(finding.rationale)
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
    missing = list(dict.fromkeys(claim.text for claim in active_claims if claim.kind == "missing_information"))
    missing.extend(f"Not provided by the patient: {label}." for key, label in INTAKE_LABELS.items()
                   if getattr(intake, key) is None)
    if intake.warning_signs is None:
        missing.append("Warning-sign screening was not answered.")
    incomplete = report.status != "complete" or report.validation_status != "passed"
    semantic_incomplete = report.critic.semantic_performed and (
        report.critic.partial or report.critic.coverage.unchecked > 0
    )
    missing_cardiology = chest_and_breathing(case_text) and not any(
        entry.specialist == "Cardiology" and entry.original_assessment for entry in report.specialists)
    incomplete = incomplete or missing_cardiology
    if incomplete:
        status = "This assessment is incomplete because some required analysis was unavailable."
    elif semantic_incomplete:
        status = "This assessment is incomplete because some claims did not receive a completed automated evidence review."
    elif not report.critic.semantic_performed:
        status = "An assessment was generated, but automated medical-claim review was not performed. A qualified clinician should review it."
    else:
        status = "An assessment was generated. Automated evidence review is provisional; qualified clinical review is required."
    context_lines = []
    if local_context is not None:
        context_lines, local_refs = local_context
        references.update(local_refs)
        status = "A complete assessment is not available for the information provided."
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
    summaries = []
    if report.validation_status != "passed" or report.consensus is None:
        summaries.append("A validated integrated clinical summary is not available.")
    else:
        summaries.extend(consolidated_findings(report, references))
    prior_unresolved = (initial_consensus.get("unresolved_issue_ids", [])
                        if isinstance(initial_consensus, dict) else [])
    if prior_unresolved:
        summaries.append(
            "An earlier workflow pass recorded a disagreement that was reconsidered. Automated reassessment "
            "does not establish that it is clinically resolved; qualified review is required."
        )
    if report.status != "complete":
        summaries.append("Some assessment stages did not complete. The findings below are limited to validated available information.")
    if local_context is not None:
        summaries = ["A complete assessment is not available for the information provided."]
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
        evidence_intro = "Retrieved sources provide background information. They do not confirm a condition or diagnosis."
    integrated = summaries
    if report.reproducibility.model_settings.get("critic_profile") == "d-custom-semantic-critic-v1":
        verdicts = report.critic.coverage.verdict_counts
        unverified = max(0, report.critic.coverage.eligible - report.critic.coverage.checked) + verdicts.get("unverifiable", 0)
        if report.critic.coverage.eligible:
            integrated.append(
                f"Automated evidence review checked {report.critic.coverage.checked} of "
                f"{report.critic.coverage.eligible} reviewable assessment statements; "
                f"{unverified} remain unchecked or unverified. This is not clinical validation."
            )
        else:
            integrated.append("No assessment statements were eligible for automated evidence review. This is not clinical validation.")
    integrated.append("The possible conditions above are provisional and require clinical review."
                      if differential else "No validated differential assessment is available.")
    integrated.extend(evidence_review)
    investigation_results = (["Investigation results you provided are listed above."]
                             if intake.investigations else ["No investigation results were provided."])
    follow_up = [f"Further review suggested: {claim.text}" for claim in active_claims if claim.kind == "further_assessment"]
    follow_up.extend(missing)
    if not follow_up:
        follow_up.append("The available information did not establish a specific additional investigation or question.")
    unresolved = []
    for identifier in report.safety.unresolved_issue_ids:
        issue = report.issues.get(identifier)
        if issue:
            item_text = [report.items[item].text for item in issue.item_ids if item in report.items]
            label = {
                "potential_disagreement": "Possible disagreement",
                "explicit_contradiction": "Conflicting assessment findings",
                "missing_information": "Information still needed",
                "risk_difference": "Different urgency concerns",
                "uncertain_risk": "Urgency remains uncertain",
            }.get(issue.kind, "Unresolved concern")
            unresolved.append(f"{label}: " + ("; ".join(item_text) if item_text else "needs clinician review."))
    if report.critic.coverage.unchecked:
        unresolved.append(
            f"{report.critic.coverage.unchecked} assessment statement(s) were not checked by automated evidence review."
        )
    limitations = patient_limitations(report, notice)
    if differential:
        limitations.extend([
            "Possible conditions are explanations to discuss, not diagnoses.",
            "A supporting observation may fit an explanation but does not prove it.",
            "An opposing finding conflicts with or does not support an explanation; it does not by itself rule it out.",
            "Insufficient means the available information was not enough. Unverified means a valid review result was not available.",
        ])
    if any(evidence.modality == "graph" for evidence in report.evidence.values()):
        limitations.append("Knowledge graph relationships are general associations, not proof about this patient.")
    sections = {
        "Urgency and important safety concerns": ([warning] if warning else []) + prior_safety + [
            f"The assessment recorded {patient_risk_text(risk)}; this is not a confirmed clinical assessment."
            for risk in dict.fromkeys(report.safety.reported_risks.values())]
            or ["No specific urgency warning was generated from the submitted information. This does not rule out an urgent condition."],
        "Overall integrated clinical assessment": integrated,
        "Possible medical conditions": differential or ["No validated possible-condition assessment is available."],
        "Suggested medical specialty for clinician discussion": _specialty_suggestions(report),
        "Further investigations and missing information": [*follow_up, *investigation_results],
        "Recommended next steps": (["Assessment of the reported chest and breathing symptoms was incomplete; seek qualified medical assessment."]
                                   if missing_cardiology else [])
                                  + ["Discuss the reported symptoms, findings, and remaining uncertainties with a qualified clinician."],
    }
    drug_section = _drug_label_section(report, references)
    if drug_section is not None:
        sections["Medication label information"] = drug_section
    sections["Medical references and limitations"] = list(dict.fromkeys([
        evidence_intro, *context_lines, *limitations, *unresolved,
    ]))
    sections = {title: [_patient_facing_agent_text(line) for line in lines]
                for title, lines in sections.items()}
    return PatientReport(report_id=report.report_id, assessed_at=assessed_at, notice=notice,
                         facts={
                             "Synthetic case confirmed": "Yes" if intake.synthetic else "No",
                             "Warning signs reported": ("Yes" if intake.warning_signs else "No")
                             if intake.warning_signs is not None else "Not answered",
                             **{label: str(getattr(intake, key)) for key, label in INTAKE_LABELS.items()
                                if getattr(intake, key) is not None},
                         },
                         urgent_warning=warning, assessment_status=status, sections=sections, references=references)


def _specialty_suggestions(report: ClinicalReport) -> list[str]:
    """Explain actual Planner routing without presenting it as a referral."""
    plan = report.planner
    if plan is None or not plan.selected_specialists:
        return ["No specialty suggestion was available from this assessment."]
    output = []
    for specialist in plan.selected_specialists:
        specialty = _SPECIALTY_DISPLAY_NAMES.get(specialist, "a medical specialist")
        tasks = plan.tasks_for(specialist)
        if tasks:
            output.append(
                f"The automated Planner suggested {specialty} to review: {'; '.join(tasks)}. "
                "This is an automated task assignment, not a referral or a confirmed need for specialty care."
            )
        else:
            output.append(
                f"The automated Planner suggested {specialty} for review. "
                "A specific routing rationale was not retained; this is not a referral."
            )
    return output


def _drug_label_section(report: ClinicalReport, references: dict[str, str]) -> list[str] | None:
    text_artifacts = report.reproducibility.artifacts.get("text", {})
    drug = text_artifacts.get("drug_labels") if isinstance(text_artifacts, dict) else None
    if not isinstance(drug, dict):
        return None
    stages = drug.get("specialists", {})
    if not isinstance(stages, dict):
        stages = {}
    medication_rows = []
    for stage in stages.values():
        if isinstance(stage, dict) and isinstance(stage.get("medications"), list):
            medication_rows = stage["medications"]
            break
    lines = [
        "This section summarizes general product-label text retrieved from the local snapshot. It is not a personal medication-safety check or treatment recommendation.",
        "Do not start, stop, or change a medicine based on this automated report. Missing or unavailable label information does not mean a medicine is safe.",
    ]
    if not medication_rows:
        status = "unavailable" if any(isinstance(row, dict) and row.get("status") == "unavailable"
                                       for row in stages.values()) else "not reported"
        lines.append(f"Medication label lookup status: {status}. No patient-specific medication safety conclusion was made.")
        return lines
    evidence_by_id = report.evidence
    for row in medication_rows:
        if not isinstance(row, dict):
            continue
        name = str(row.get("reported_name", "Medication"))
        status = row.get("status")
        if status == "matched":
            label = f"Local label information was found for the reported medicine {name}"
            ingredient = row.get("active_ingredient")
            if isinstance(ingredient, str) and ingredient:
                label += f" (label ingredient: {ingredient})"
            label_ids = set()
            for stage in stages.values():
                if isinstance(stage, dict):
                    label_ids.update(item for item in stage.get("context_evidence_ids", []) if isinstance(item, str))
            refs = []
            retrieved_sections = []
            for identifier in sorted(label_ids):
                evidence = evidence_by_id.get(identifier)
                if evidence is not None and evidence.source.get("document_id") in row.get("label_document_ids", []):
                    reference = evidence_reference(evidence, references)
                    if reference not in refs:
                        refs.append(reference)
                    section_name = evidence.source.get("section")
                    if isinstance(section_name, str) and section_name not in retrieved_sections:
                        retrieved_sections.append(section_name)
            if refs:
                label += "; label sections supplied to the assessment: " + ", ".join(retrieved_sections)
                label += "; references: " + ", ".join(refs)
            else:
                label = f"A matching local label was found for {name}, but its text did not fit the bounded model context."
            lines.append(label + ".")
        elif status == "ambiguous":
            lines.append(f"The reported medicine name {name} matched more than one active ingredient; no label was selected.")
        elif status == "unknown":
            lines.append(f"No matching local label was found for the reported medicine {name}.")
        elif status == "matched_without_supported_sections":
            lines.append(f"A label matched {name}, but none of the requested label sections were available in this snapshot.")
    if drug.get("status") == "unavailable":
        lines.append("The local label snapshot was unavailable during retrieval; no medication-specific label evidence was supplied.")
    return lines
