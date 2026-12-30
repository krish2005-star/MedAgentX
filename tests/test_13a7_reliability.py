from datetime import datetime, timezone
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.local_wire import CompactSpecialistOutput
from app.report.patient import PatientIntake, patient_report
from app.report.pdf import render_patient_pdf
from app.report.progress import assessment_progress, retrieval_message
from app.report.render import render_markdown
from app.report.schemas import ClinicalReport

EV = "ev-" + "1" * 24
KG = "kg-" + "2" * 24


def test_compact_mapping_preserves_provenance_gaps_opposition_and_risk():
    raw = {"role": "Pulmonology", "summary": "Incomplete controlled assessment.", "rationale": "Sources differ.",
           "risk": "HIGH", "status": "evidence_supported",
           "possibilities": [{"text": "Provisional fixture possibility", "refs": [EV]}],
           "findings": [{"text": "The case records an opposing observation", "refs": [KG]},
                        {"text": "One recorded feature is absent", "refs": []}],
           "gaps": ["Missing timing"], "limits": ["Historical association only"]}
    wire = CompactSpecialistOutput.model_validate(raw)
    mapped = wire.canonical()
    assert CompactSpecialistOutput.model_validate_json(wire.model_dump_json()).canonical() == mapped
    assert mapped.risk_level == "HIGH"
    assert mapped.possible_conditions == ["Provisional fixture possibility"]
    assert mapped.supporting_findings == [row["text"] for row in raw["findings"]]
    assert mapped.cited_evidence_ids() == {EV, KG}
    assert mapped.evidence_supported_findings[0].statement == raw["findings"][0]["text"]
    assert mapped.missing_information == raw["gaps"] and mapped.limitations == raw["limits"]
    with pytest.raises(ValidationError):
        CompactSpecialistOutput.model_validate({**raw, "summary": "a" * 261})
    with pytest.raises(ValueError):
        CompactSpecialistOutput.model_validate({**raw, "findings": [{"text": "Duplicate ID", "refs": [EV, EV]}]}).canonical()
    with pytest.raises(ValidationError):
        CompactSpecialistOutput.model_validate({**raw, "status": "insufficient"}).canonical()
    abstaining = CompactSpecialistOutput.model_validate({**raw, "status": "insufficient", "possibilities": []})
    assert abstaining.canonical().possible_conditions == []


def row(status, validated, *, consensus="skipped", checked=0, selected=0, verdict=None, reason=None, assembled=True,
        stages=None):
    refs = [EV] if verdict in ("supported", "partially_supported") else []
    oppos = [EV] if verdict == "contradicted" else []
    finding = SimpleNamespace(verdict=verdict, supporting_evidence_ids=refs, contradictory_evidence_ids=oppos)
    return SimpleNamespace(
        specialists=[SimpleNamespace(selected=True, evidence_status={"text": status},
                                     status="success" if validated else "failed" if status == "available" else "skipped",
                                     reason=None if validated else "validation", specialist="Pulmonology",
                                     original_assessment=object() if validated else None)],
        evidence={}, claims={"x": SimpleNamespace(active=True, finding=finding)} if verdict else {},
        critic=SimpleNamespace(coverage=SimpleNamespace(checked=checked, selected=selected, unchecked=selected-checked),
                              semantic_performed=checked > 0, verification_termination=reason),
        execution=SimpleNamespace(consensus_status=consensus),
        reproducibility=SimpleNamespace(model_settings={"local_stages": stages}),
        validation_status="passed" if assembled else "failed",
    )


@pytest.mark.parametrize(
    ("case", "report", "retrieval", "attempted", "valid", "consensus", "review", "support", "relevance", "assembled"),
    [
        ("not attempted", row("not_run", False), (0,0,0), 0,0,0,0,0,0,1),
        ("failed retrieval", row("unavailable", False), (1,0,0), 0,0,0,0,0,0,1),
        ("no eligible evidence", row("insufficient", False), (1,1,0), 0,0,0,0,0,0,1),
        ("retrieved, uncertain relevance", row("available", True), (1,1,1), 1,1,0,0,0,0,1),
        ("retrieved, all specialists rejected", row("available", False), (1,1,1), 1,0,0,0,0,0,1),
        ("retrieved, generation rejected before dispatch",
         row("available", False, stages={"Pulmonology": {"attempts": [{"dispatched": False}]}}),
         (1,1,1), 0,0,0,0,0,0,1),
        ("retrieved, one validated", row("available", True), (1,1,1), 1,1,0,0,0,0,1),
        ("all valid, failed consensus", row("available", True, consensus="fallback"), (1,1,1), 1,1,0,0,0,0,1),
        ("consensus success, critic failed", row("available", True, consensus="complete"), (1,1,1), 1,1,1,0,0,0,1),
        ("structural only", row("available", True, consensus="complete", reason="deterministic_only"), (1,1,1), 1,1,1,0,0,0,1),
        ("partial semantic", row("available", True, consensus="complete", checked=1, selected=2,
                               verdict="supported", reason="partial_verification"), (1,1,1),1,1,1,0,1,1,1),
        ("insufficient", row("available", True, consensus="complete", checked=1, selected=1,
                            verdict="insufficient", reason="verification_completed"), (1,1,1),1,1,1,1,0,0,1),
        ("contradicted", row("available", True, consensus="complete", checked=1, selected=1,
                            verdict="contradicted", reason="verification_completed"), (1,1,1),1,1,1,1,0,1,1),
        ("assembled, unresolved", row("available", True, consensus="complete", selected=2), (1,1,1),1,1,1,0,0,0,1),
        ("failed assembly", row("available", False, assembled=False), (1,1,1), 1,0,0,0,0,0,0),
    ],
)
def test_report_progress_truth_table(case, report, retrieval, attempted, valid, consensus, review, support, relevance, assembled):
    if case in ("retrieved, one validated", "all valid, failed consensus"):
        other = row("available", case == "all valid, failed consensus")
        report.specialists += other.specialists
        if case == "all valid, failed consensus":
            valid = 2
    result = assessment_progress(report)
    assert tuple(result[k] for k in ("retrieval_attempted", "retrieval_succeeded", "evidence_returned")) == retrieval
    assert result["specialist_generation_attempted"] == attempted
    assert result["specialist_outputs_validated"] == valid
    assert result["consensus_completed"] == consensus
    assert result["semantic_verification_completed"] == review
    assert result["evidence_support_established_by_model"] == support
    assert result["evidence_relevance_assessed"] == relevance
    assert result["report_assembled"] == assembled
    if case == "retrieved, all specialists rejected":
        assert "was retrieved" in retrieval_message(result) and "could not be completed" in retrieval_message(result)


def test_archived_l1_r_projection_derives_correct_retrieval_state():
    path = Path(".medagentx/phase13a-6-L1-R")
    if not (path / "report.json").is_file():
        pytest.skip("Private L1-R checkpoint unavailable.")
    raw = (path / "report.json").read_bytes()
    report = ClinicalReport.model_validate_json(raw)
    intake = PatientIntake.model_validate_json((path / "intake.json").read_bytes())
    patient = patient_report(report, intake, datetime.now(timezone.utc))
    assert patient.facts["Age"] == "54"
    assert "was retrieved" in patient.sections["Medical references and limitations"][0]
    assert patient.sections["Possible medical conditions"] == ["No validated possible-condition assessment is available."]
    assert "Evidence support has not been established for this assessment." in patient.sections["Overall integrated clinical assessment"]
    assert patient.urgent_warning is None
    assert "evidence returned: true" in render_markdown(report).lower()
    assert render_patient_pdf(patient).startswith(b"%PDF")
    assert (path / "report.json").read_bytes() == raw
    assert json.loads(report.model_dump_json())["status"] == "failed_upstream"
