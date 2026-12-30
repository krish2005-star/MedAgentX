"""Controlled workflow and report compatibility for converted DDXPlus fixtures."""

import csv
import hashlib
from datetime import datetime, timezone

from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.main import run_planner
from app.report.patient import PatientIntake, patient_report
from app.report.pdf import render_patient_pdf
from evaluation.benchmarks.datasets import load_splits
from evaluation.benchmarks.ddxplus import ddxplus_to_patient_intake


def test_converted_ddxplus_fixture_runs_controlled_workflow_and_patient_report(tmp_path):
    source = tmp_path / "synthetic-ddxplus.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(
            "AGE", "SEX", "PATHOLOGY", "EVIDENCES", "INITIAL_EVIDENCE", "DIFFERENTIAL_DIAGNOSIS"
        ))
        writer.writeheader()
        writer.writerow({
            "AGE": "45", "SEX": "F", "PATHOLOGY": "Evaluator-only condition",
            "EVIDENCES": "['E_START', 'E_NEG_@_V_NO']", "INITIAL_EVIDENCE": "E_START",
            "DIFFERENTIAL_DIAGNOSIS": "[['Evaluator-only condition', 1.0]]",
        })
    evidence_catalog = {
        "E_START": {"question_en": "Do you have a cough?", "is_antecedent": False, "data_type": "B"},
        "E_NEG": {"question_en": "Do you have pain?", "is_antecedent": False, "data_type": "C",
                  "possible-values": ["V_NO"], "value_meaning": {"V_NO": {"en": "No"}}},
    }
    condition_catalog = {"Evaluator-only condition": {"condition_name": "Evaluator-only condition"}}
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    evidence_hash = hashlib.sha256(__import__("json").dumps(
        evidence_catalog, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    condition_hash = hashlib.sha256(__import__("json").dumps(
        condition_catalog, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    dataset = load_splits(
        {"development": source}, version="synthetic-ddxplus-fixture-v1",
        expected_hashes={"development": source_hash}, kind="ddxplus",
        evidence_catalog=evidence_catalog, expected_evidence_hash=evidence_hash,
        condition_catalog=condition_catalog, expected_condition_hash=condition_hash,
    )
    row = dataset.rows[0]
    intake = ddxplus_to_patient_intake(row)
    assert isinstance(intake, PatientIntake)
    assert "Evaluator-only condition" not in intake.case_text()

    prompts = []

    def controlled(request):
        prompts.append(request.prompt)
        if request.stage == "planner":
            return ModelResponse({
                "case_summary": "Synthetic respiratory complaint.", "complexity": "LOW",
                "selected_specialists": ["GeneralMedicine"],
                "routing_rationale": "Controlled fixture routing.", "requires_multi_specialist": False,
                "specialist_tasks": [{"specialist": "GeneralMedicine", "tasks": ["Review reported symptoms."]}],
            })
        return ModelResponse({
            "specialist": request.stage, "assessment": "Controlled assessment of reported observations.",
            "rationale": "Controlled synthetic response.", "possible_conditions": [],
            "supporting_findings": ["Reported cough"], "missing_information": ["Duration was not provided."],
            "risk_level": "UNCERTAIN", "limitations": ["Controlled fixture; not clinical evaluation."],
        })

    result = run_planner(
        intake.case_text(), invoker=controlled, report=True,
        consensus=ConsensusConfig(mode="deterministic"),
        critic=CriticConfig(mode="deterministic"),
    )
    assert result["metadata"]["status"] == "complete"
    assert result["metadata"]["attempt_count"] == 2
    assert result["metadata"]["report"]["provider_attempts"] == 0
    assert prompts and all("Evaluator-only condition" not in prompt for prompt in prompts)
    canonical = result["report"]
    canonical.model_validate(canonical.model_dump())
    patient = patient_report(canonical, intake, datetime.now(timezone.utc))
    assert patient.assessment_status
    integrated = "\n".join(patient.sections["Overall integrated clinical assessment"])
    patient_content = "\n".join(
        [*patient.facts.values(), *(line for lines in patient.sections.values() for line in lines)]
    )
    assert "Reported cough" in integrated
    assert any("no clear urgency level" in item
               for item in patient.sections["Urgency and important safety concerns"])
    assert "Duration was not provided." in patient.sections["Further investigations and missing information"]
    assert "Evaluator-only condition" not in patient_content
    assert "GeneralMedicine" not in patient_content
    specialty = "\n".join(patient.sections["Suggested medical specialty for clinician discussion"])
    assert "General Medicine" in specialty
    assert "not a referral" in specialty
    assert "GeneralMedicine" not in specialty
    assert "Evaluator-only condition" not in canonical.model_dump_json()
    # Role attribution and the full assessment remain available in the internal canonical report.
    general_medicine = next(entry for entry in canonical.specialists if entry.specialist == "GeneralMedicine")
    assert general_medicine.original_assessment.assessment == "Controlled assessment of reported observations."
    pdf = render_patient_pdf(patient)
    assert pdf.startswith(b"%PDF-") and len(pdf) > 500
    if __import__("shutil").which("pdftotext"):
        import subprocess

        extracted = subprocess.run(["pdftotext", "-", "-"], input=pdf, capture_output=True, check=True).stdout.decode()
        assert "General Medicine" in extracted
        assert "not a referral" in extracted
        assert "GeneralMedicine" not in extracted
        assert "Evaluator-only condition" not in extracted
