import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone

import pytest
from langchain_core.exceptions import OutputParserException

from app.rag.context import RetrievalConfig, RetrievalSession
from app.rag.corpus import RetrievalError, digest
from app.rag.drugs import DrugLabelIndex, normalize_medication, reported_medications
from app.rag.index import IndexConfig
from app.report.demo import run_demo
from app.report.patient import PatientIntake, patient_report
from app.report.pdf import render_patient_pdf
from app.report.schemas import EvidenceOrigin, EvidenceView
from app.schemas import EvidenceClaim, EvidenceSpecialistOutput
from app.specialists._shared import validate_assessment


def _write_corpus(path, documents, *, version="openfda-label-subset-v1"):
    payload = {
        "version": version,
        "rights": "Synthetic fixture",
        "accessed_on": "2026-12-30",
        "documents": documents,
    }
    encoded = (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()
    path.write_bytes(encoded)
    path.chmod(0o600)
    path.with_suffix(path.suffix + ".sha256").write_text(hashlib.sha256(encoded).hexdigest() + "\n")
    path.with_suffix(path.suffix + ".sha256").chmod(0o600)
    return path


def _doc(identifier, ingredient, aliases, sections):
    record_hash = hashlib.sha256((identifier + "-source-record").encode()).hexdigest()
    return {
        "id": identifier,
        "title": f"Synthetic label for {ingredient}",
        "publisher": "Synthetic label fixture",
        "url": f"https://example.org/labels/{identifier}",
        "rights": "Synthetic fixture",
        "specialties": ["GeneralMedicine", "Cardiology", "Pulmonology", "Neurology", "Gastroenterology"],
        "aliases": aliases,
        "active_ingredient": ingredient,
        "effective_time": "20261201",
        "openfda_record_id": f"record-{identifier}",
        "spl_set_id": f"set-{identifier}",
        "source_record_sha256": record_hash,
        "sections": sections,
    }


@pytest.fixture
def label_snapshot(tmp_path):
    path = tmp_path / "drug-labels.json"
    return _write_corpus(path, [
        _doc("label-metformin", "METFORMIN", ["metformin", "synthetic shared"], {
            "Indications and usage": "Synthetic label indication for metformin.",
            "Contraindications": "Synthetic label contraindication: avoid with fictional compound Q.",
            "Warnings and precautions": "Synthetic warning: review the full label with a clinician.",
            "Adverse reactions": "Synthetic adverse reaction: fictional example only.",
            "Drug interactions": "Synthetic label reports no interaction entry for fictional compound Q.",
        }),
        _doc("label-other", "OTHER INGREDIENT", ["synthetic shared"], {
            "Indications and usage": "A different synthetic indication.",
        }),
    ])


def test_explicit_medication_field_only_and_normalization():
    assert reported_medications("Symptoms: asks about metformin\nMedications: metformin 500 mg daily, aspirin\nAllergies: none")[0] == [
        "metformin 500 mg daily", "aspirin",
    ]
    assert reported_medications("Symptoms: takes metformin")[0] == []
    assert normalize_medication("Metformin 500 mg") == "metformin 500 mg"


def test_label_lookup_handles_known_unknown_ambiguous_and_separate_sections(label_snapshot):
    index = DrugLabelIndex(label_snapshot)
    result = index.lookup("Medications: metformin 500 mg daily; unknown medicine; synthetic shared")
    assert result.status == "available"
    assert [row["status"] for row in result.medications] == ["matched", "unknown", "ambiguous"]
    assert {hit.chunk.section for hit in result.hits} == {
        "Indications and usage", "Contraindications", "Warnings and precautions",
        "Adverse reactions", "Drug interactions",
    }
    contraindication = next(hit.chunk.text for hit in result.hits if hit.chunk.section == "Contraindications")
    interaction = next(hit.chunk.text for hit in result.hits if hit.chunk.section == "Drug interactions")
    assert "fictional compound Q" in contraindication and "fictional compound Q" in interaction
    assert "safe" not in interaction.casefold()
    assert result.hits[0].chunk.reference()["source_identifiers"]["spl_set_id"] == "set-label-metformin"
    assert result.hits[0].chunk.reference()["source_record_sha256"]


def test_missing_or_bad_seal_is_unavailable_not_silently_safe(tmp_path):
    with pytest.raises(RetrievalError, match="drug_corpus_missing"):
        DrugLabelIndex(tmp_path / "missing.json")
    path = tmp_path / "bad.json"
    _write_corpus(path, [_doc("label-a", "A", ["a"], {"Warnings and precautions": "Synthetic warning."})])
    path.with_suffix(".json.sha256").write_text("0" * 64 + "\n")
    path.with_suffix(".json.sha256").chmod(0o600)
    with pytest.raises(RetrievalError, match="drug_corpus_seal_mismatch"):
        DrugLabelIndex(path)


def test_drug_context_is_local_bounded_and_uses_existing_citation_scope(label_snapshot, tmp_path):
    general_path = _write_corpus(tmp_path / "general.json", [
        {"id": "general-fixture", "title": "Synthetic background", "publisher": "Fixture",
         "url": "https://example.org/general", "specialties": ["GeneralMedicine"],
         "sections": {"Background": "Synthetic background evidence unrelated to medication labels."}},
    ])
    session = RetrievalSession(RetrievalConfig(
        mode="text", corpus_path=general_path, drug_label_path=label_snapshot,
        context_bytes=12_000, top_k=1,
    ))
    context = session.retrieve("Medications: metformin 500 mg daily", [], "GeneralMedicine")
    stage = session.stages["GeneralMedicine"]
    drug_stage = session.drug_stages["GeneralMedicine"]
    assert context.status == "available"
    assert stage["drug_label_status"] == "available"
    assert drug_stage["context_evidence_ids"]
    assert len(context.payload.encode()) <= 12_000
    assert "Contraindications" in context.payload
    identifier = drug_stage["context_evidence_ids"][0]
    output = EvidenceSpecialistOutput(
        specialist="GeneralMedicine", assessment="A provisional assessment.",
        possible_conditions=["A possibility"], supporting_findings=[], missing_information=[],
        risk_level="UNCERTAIN", rationale="Synthetic controlled response.", limitations=[],
        evidence_supported_conditions=[EvidenceClaim(statement="A possibility", evidence_ids=[identifier])],
    )
    validate_assessment(output, "GeneralMedicine", set(stage["retrieved_evidence_ids"]), {"ev": stage})
    invalid = output.model_copy(update={"evidence_supported_conditions": [
        EvidenceClaim(statement="A possibility", evidence_ids=["ev-aaaaaaaaaaaaaaaaaaaaaaaa"]),
    ]})
    with pytest.raises(OutputParserException, match="absent from its context"):
        validate_assessment(invalid, "GeneralMedicine", set(stage["retrieved_evidence_ids"]), {"ev": stage})
    metadata = session.metadata()["drug_labels"]
    assert metadata["specialists"]["GeneralMedicine"]["file_sha256"]


def test_only_custom_proposals_bind_the_drug_snapshot(monkeypatch):
    from app import local_patient

    monkeypatch.setattr(local_patient, "source_fingerprint", lambda: "a" * 64)
    base_retrieval = RetrievalConfig(mode="text", index_config=IndexConfig())
    monkeypatch.setattr(local_patient, "evidence_config", lambda: (base_retrieval, object()))
    monkeypatch.setattr(local_patient, "evidence_fingerprints", lambda retrieval, graph: (
        {"drug_label_corpus_sha256": "b" * 64} if retrieval.drug_label_path else {}
    ))
    custom_intake = PatientIntake.model_validate({
        "synthetic": True, "chief_complaint": "Synthetic label lookup proposal test.",
        "medications": "metformin 500 mg daily",
    })
    custom = local_patient.proposal(local_patient.CUSTOM_DEMONSTRATION_STAGE, custom_intake)
    assert custom["policy"] == local_patient.CUSTOM_DEMONSTRATION_POLICY
    assert custom["evidence"]["drug_label_corpus_sha256"] == "b" * 64
    assert custom["drug_label_context_bytes"] == 6000
    assert set(custom["prompt_sha256"]) >= {"CARDIOLOGY", "planner", "consensus", "critic_compare"}
    assert custom["response_contract"] == "local-structured-differential-v2"

    fixed_intake = PatientIntake.model_validate_json(local_patient.DEMONSTRATION_CASES["D1"].read_bytes())
    fixed = local_patient.proposal("D1", fixed_intake)
    assert "drug_label_corpus_sha256" not in fixed["evidence"]


def test_patient_report_and_pdf_disclose_general_label_scope_and_unknown_status():
    report = run_demo("full")["report"].model_copy(deep=True)
    evidence_id = "ev-aaaaaaaaaaaaaaaaaaaaaaaa"
    report.reproducibility.artifacts["text"] = {"drug_labels": {
        "version": "openfda-local-label-retrieval-v1",
        "specialists": {"GeneralMedicine": {
            "status": "available", "context_evidence_ids": [evidence_id],
            "medications": [
                {"reported_name": "metformin", "status": "matched", "active_ingredient": "METFORMIN",
                 "label_document_ids": ["label-metformin"]},
                {"reported_name": "unknown medicine", "status": "unknown"},
            ],
        }},
    }}
    report.evidence[evidence_id] = EvidenceView(
        evidence_id=evidence_id, modality="text",
        source={"document_id": "label-metformin", "title": "FDA drug label: metformin",
                "publisher": "U.S. Food and Drug Administration (openFDA)",
                "url": "https://api.fda.gov/drug/label.json?search=fixture", "section": "Contraindications"},
        excerpt="Synthetic label contraindication excerpt.",
        origins=[EvidenceOrigin(stage="retrieval", specialist="GeneralMedicine")],
    )
    intake = PatientIntake.model_validate({
        "synthetic": True, "chief_complaint": "Synthetic example", "medications": "metformin; unknown medicine",
    })
    projection = patient_report(report, intake, datetime.now(timezone.utc))
    section = "\n".join(projection.sections["Medication label information"])
    assert "general product-label text" in section
    assert "not a personal medication-safety check" in section
    assert "Do not start, stop, or change" in section
    assert "does not mean a medicine is safe" in section
    assert "unknown medicine" in section and "No matching local label" in section
    assert any("FDA drug label: metformin" in title for title in projection.references)
    pdf = render_patient_pdf(projection)
    assert pdf.startswith(b"%PDF-")
    if shutil.which("pdftotext"):
        text = subprocess.run(["pdftotext", "-", "-"], input=pdf, capture_output=True, check=True).stdout.decode()
        assert "Medication label information" in text
        assert "does not mean a medicine is safe" in text
