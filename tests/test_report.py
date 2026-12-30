import json
from datetime import datetime, timezone
import shutil
import subprocess

import pytest
from pydantic import ValidationError

from app.report.demo import run_demo
from app.report.render import render_markdown
from app.report.patient import PatientIntake, patient_report
from app.report.pdf import render_patient_pdf
from app.report.schemas import ClinicalReport
from evaluation.report import score_report


@pytest.fixture(scope="module")
def complete():
    return run_demo("full")["report"]


def test_round_trip_and_deterministic_rendering(complete):
    replay = ClinicalReport.model_validate_json(complete.model_dump_json())
    assert replay == complete
    assert render_markdown(replay) == render_markdown(complete)
    assert replay.schema_version == "1.0"
    assert replay.clinical_review_required
    assert "Qualified clinical review is required" in render_markdown(replay)
    assert len(complete.content_sha256) == 64
    assert '"report_id"' in json.dumps(ClinicalReport.model_json_schema())


def test_hash_excludes_run_identity_and_report_latency(complete):
    replay = run_demo("full")["report"]
    assert replay.report_id != complete.report_id
    assert replay.reproducibility.upstream_run_id != complete.reproducibility.upstream_run_id
    assert replay.content_sha256 == complete.content_sha256
    assert replay.hypothesis_ids == complete.hypothesis_ids
    assert replay.evidence.keys() == complete.evidence.keys()


@pytest.mark.parametrize("field,value", [
    ("schema_version", "2.0"), ("clinical_review_required", False),
    ("report_id", ""), ("unknown_field", True), ("content_sha256", "0" * 64),
])
def test_schema_rejects_incompatible_json(complete, field, value):
    payload = complete.model_dump(mode="json")
    payload[field] = value
    with pytest.raises(ValidationError):
        ClinicalReport.model_validate(payload)


@pytest.mark.parametrize("section", ["execution", "case", "claims", "evidence", "critic", "sources"])
def test_required_sections(complete, section):
    payload = complete.model_dump(mode="json")
    if section == "sources":
        payload["sources"] = []
    else:
        del payload[section]
    with pytest.raises(ValidationError):
        ClinicalReport.model_validate(payload)


@pytest.mark.parametrize("mutation", ["risk", "unchecked", "coverage", "claim", "evidence", "owner", "fact", "disposition"])
def test_structural_report_integrity_independent_of_hash(complete, mutation):
    payload = complete.model_dump(mode="json")
    payload["content_sha256"] = None
    entry = next(iter(payload["claims"].values()))
    reference = next(iter(payload["evidence"].values()))
    if mutation == "risk":
        payload["safety"]["high_risk_concerns"].clear()
    elif mutation == "unchecked":
        entry["semantic_status"] = "provisional"
    elif mutation == "coverage":
        payload["critic"]["coverage"]["checked_fraction_of_eligible"] = 1
    elif mutation == "claim":
        payload["hypothesis_ids"].append("claim-forged")
    elif mutation == "evidence":
        entry["original"]["evidence_ids"] = ["ev-forged"]
    elif mutation == "owner":
        reference["origins"][0]["specialist"] = "Unknown role"
    elif mutation == "fact":
        entry["original"]["text"] = "Fabricated case finding"
    else:
        next(item for item in payload["claims"].values() if item["edit"])["edit"]["operation"]["claim_id"] = "claim-forged"
    with pytest.raises(ValidationError):
        ClinicalReport.model_validate(payload)


def test_markdown_escapes_untrusted_text_and_links(complete):
    payload = complete.model_dump(mode="json")
    payload["content_sha256"] = None
    payload["limitations"].append("<img src=x> [unexpected](javascript:alert(1))")
    rendered = render_markdown(ClinicalReport.model_validate(payload))
    assert "&lt;img src=x&gt;" in rendered
    assert "<img" not in rendered and "[unexpected](" not in rendered


def test_scorer_distinguishes_structural_and_expected_claim_checks(complete):
    payload = complete.model_dump(mode="json")
    originals = {key: entry.original.text for key, entry in complete.claims.items()}
    structural = score_report(payload)
    assert structural["schema_valid"] and structural["serialization_valid"]
    assert structural["checks"]["original_claim_preservation"] is None
    assert structural["latency_seconds"] >= 0
    expected = {"original_claims": originals, "supported_claim_inventory": originals,
                "high_risk_concerns": complete.safety.high_risk_concerns, "withdrawn_claim_ids": []}
    positive = score_report(payload, expected)
    assert positive["checks"]["original_claim_preservation"] is True
    assert positive["checks"]["no_unsupported_claims"] is True
    expected["supported_claim_inventory"] = {}
    expected["high_risk_concerns"] = {}
    assert score_report(payload, expected)["checks"]["no_unsupported_claims"] is False
    assert score_report(payload, expected)["checks"]["high_risk_concerns"] is False
    del payload["critic"]
    assert score_report(payload)["schema_valid"] is False


def test_scorer_rejects_unknown_annotation_keys(complete):
    with pytest.raises(ValueError, match="annotation"):
        score_report(complete.model_dump(), {"clinical_accuracy": 0.98})


def test_patient_projection_includes_routing_rationale_without_probability_claims(complete):
    intake = PatientIntake(synthetic=True, age=51, chief_complaint="Synthetic concern",
                           symptoms="A fictional symptom", duration="Two days", severity="Mild",
                           progression="Stable", conditions="None reported", medications="None reported",
                           allergies="None reported", vitals="Not available", investigations="None reported",
                           additional="No additional details", warning_signs=False)
    projection = patient_report(complete, intake, datetime(2026, 12, 30, tzinfo=timezone.utc))
    assert projection.facts["Age"] == "51"
    assert projection.facts["Duration"] == "Two days"
    assert projection.facts["Investigation results"] == "None reported"
    suggestions = projection.sections["Suggested medical specialty for clinician discussion"]
    assert suggestions
    assert all("GeneralMedicine" not in item for item in suggestions)
    expected = {"GeneralMedicine": "General Medicine"}
    assert all(expected.get(specialist, specialist) in " ".join(suggestions)
               for specialist in complete.planner.selected_specialists)
    assert "not a referral" in " ".join(suggestions)
    assert not any("%" in value for section in projection.sections.values() for value in section)
    pdf = render_patient_pdf(projection)
    assert pdf.startswith(b"%PDF")
    if shutil.which("pdftotext"):
        extracted = subprocess.run(["pdftotext", "-", "-"], input=pdf, capture_output=True, check=True).stdout.decode()
        assert "Suggested medical specialty for clinician discussion" in extracted
        assert "This is an automated task assignment, not a referral" in extracted
        assert "GeneralMedicine" not in extracted


def test_patient_projection_humanizes_prior_specialist_safety_attribution(complete):
    report = complete.model_copy(deep=True)
    report.reproducibility.model_settings["refinement"] = {
        "initial_consensus": {
            "high_risk_specialists": ["GeneralMedicine"],
            "safety_concerns": {"GeneralMedicine": "GeneralMedicine reported a safety concern."},
        }
    }
    intake = PatientIntake(synthetic=True, chief_complaint="Synthetic concern", warning_signs=False)
    projection = patient_report(report, intake, datetime(2026, 12, 30, tzinfo=timezone.utc))
    sections = "\n".join(line for lines in projection.sections.values() for line in lines)
    assert "General Medicine reported a safety concern." in sections
    assert "GeneralMedicine" not in sections


def test_incomplete_patient_projection_keeps_abstention_and_no_specialty_suggestion():
    incomplete = run_demo("upstream-failure")["report"]
    intake = PatientIntake(synthetic=True, chief_complaint="Synthetic concern", warning_signs=None)
    projection = patient_report(incomplete, intake, datetime(2026, 12, 30, tzinfo=timezone.utc))
    assert "No validated possible-condition assessment is available." in projection.sections["Possible medical conditions"]
    assert any("No specialty suggestion" in item
               for item in projection.sections["Suggested medical specialty for clinician discussion"])
    assert any("not answered" in item.lower() for item in projection.sections["Further investigations and missing information"])



def test_disabled_critic_cannot_claim_semantic_work():
    report = run_demo("critic-disabled")["report"]
    payload = report.model_dump()
    payload["content_sha256"] = None
    payload["critic"]["semantic_performed"] = True
    with pytest.raises(ValidationError, match="Unavailable Critic has verification results"):
        ClinicalReport.model_validate(payload)
