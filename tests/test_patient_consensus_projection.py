"""Offline regression checks using the preserved genuine, synthetic D1 artifact."""

from datetime import datetime, timezone
from pathlib import Path
import shutil
from subprocess import check_output

import pytest

from app.report.patient import PatientIntake, consolidated_findings, patient_report
from app.report.schemas import ClinicalReport


@pytest.fixture
def d1():
    path = Path(".medagentx/phase-d1-result-1797953208/report.json")
    if not path.is_file():
        pytest.skip("Preserved synthetic D1 artifact is unavailable.")
    raw = path.read_bytes()
    report = ClinicalReport.model_validate_json(raw)
    yield report
    assert path.read_bytes() == raw
    assert report.content_sha256 == report.canonical_digest()


def test_d1_canonical_findings_are_projected_without_fabricating_agreement(d1):
    intake = PatientIntake(synthetic=True, age=54,
                           chief_complaint="Cough, wheezing, and shortness of breath",
                           symptoms="Reports asthma and intermittent wheezing.")
    result = patient_report(d1, intake, datetime.now(timezone.utc))
    lines = result.sections["Consolidated assessment"]
    assert len([line for line in lines if line.startswith("Specialist-reported claim")]) == 5
    assert any(line.startswith("Shared limitation") and
               "No retrieved graph references" in line for line in lines)
    assert not any(line.startswith("Shared structured specialist claim") for line in lines)
    assert "No exact shared structured clinical claim was recorded." in lines
    assert any("2 potential disagreement flag(s)" in line for line in lines)
    assert all(entry.original_assessment.assessment not in "\n".join(lines)
               for entry in d1.specialists if entry.original_assessment)
    assert "No validated differential assessment is available." in lines
    assert "Evidence support has not been established for this assessment." in lines
    assert not result.sections["Possible conditions"]

    from app.report.pdf import render_patient_pdf
    pdf = render_patient_pdf(result)
    assert pdf.startswith(b"%PDF")
    renderer = shutil.which("pdftotext")
    if renderer:
        text = check_output([renderer, "-", "-"], input=pdf).decode()
        assert "Shared limitation" in text
        assert "No validated differential assessment is available." in text


def test_projection_omits_inactive_claim(d1):
    # Deliberate helper-level guard test, not a new validated canonical report.
    # A production inactive claim is established by a validated Critic withdrawal.
    key, view = next((key, view) for key, view in d1.claims.items()
                     if view.original.kind == "medical_interpretation")
    controlled = d1.model_copy(update={"claims": {
        **d1.claims, key: view.model_copy(update={"active": False})
    }})
    lines = consolidated_findings(controlled, {})
    assert not any(view.original.text in line for line in lines)


def test_projection_does_not_invent_consensus_when_unavailable(d1):
    controlled = d1.model_copy(update={"consensus": None})
    assert consolidated_findings(controlled, {}) == []


def test_exact_shared_clinical_item_is_labelled_as_claim_not_validation(d1):
    # Controlled projection input only: exercise the exact-agreement label
    # without manufacturing a genuine clinical agreement in the archive.
    key, view = next((key, view) for key, view in d1.claims.items()
                     if view.original.kind == "medical_interpretation")
    item = d1.items[view.original.item_id]
    other = next(role for role in d1.consensus.specialists
                 if role != item.contributions[0].specialist)
    second = item.contributions[0].model_copy(update={"specialist": other, "evidence": []})
    shared_item = item.model_copy(update={"contributions": [*item.contributions, second]})
    shared_summary = d1.consensus.model_copy(update={
        "agreement_ids": [*d1.consensus.agreement_ids, item.id]
    })
    controlled = d1.model_copy(update={
        "items": {**d1.items, item.id: shared_item}, "consensus": shared_summary
    })
    lines = consolidated_findings(controlled, {})
    assert any(line.startswith("Shared structured specialist claim") and
               view.original.text in line and "Not semantically checked." in line for line in lines)
    assert "No exact shared structured clinical claim was recorded." not in lines
