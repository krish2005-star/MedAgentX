"""Exercise the opt-in local text and graph candidate with controlled responses."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.kg.context import GraphConfig
from app.main import run_planner
from app.rag.context import RetrievalConfig
from app.report.demo import _fixture
from app.report.patient import PatientIntake, patient_report
from app.report.pdf import render_patient_pdf
from app.report.schemas import ClinicalReport

PROBES = {
    "cardiology": (("Cardiology",), "Chest pain and palpitations", "Reports atrial fibrillation and heart failure."),
    "neurology": (("Neurology",), "Sudden weakness and difficulty speaking", "Reports ischemic stroke and dizziness."),
    "pulmonology": (("Pulmonology",), "Cough, wheezing, and shortness of breath", "Reports asthma and intermittent wheezing."),
    "gastroenterology": (("Gastroenterology",), "Abdominal pain and black stool", "Reports gastrointestinal bleeding and peptic ulcer."),
    "general": (("GeneralMedicine",), "Fatigue and dizziness", "Reports type 2 diabetes mellitus and Acarbose."),
    "cross_specialty": (("Cardiology", "Neurology"), "Chest pain and shortness of breath with dizziness",
                        "Reports atrial fibrillation and an ischemic stroke. No current arm numbness."),
    "insufficient": (("GeneralMedicine",), "Zzzkwx", "Qvzx"),
}
MARKERS = {"text": "References (JSON array): ", "graph": "Graph relationships (JSON array): "}


def run(index, graph, output, dense=None, *, clinical_ranking=False):
    results = {}
    for name, (roles, complaint, symptoms) in PROBES.items():
        intake = PatientIntake.model_validate({"synthetic": True, "age": 54, "chief_complaint": complaint,
                                               "symptoms": symptoms})
        served, stages = {}, []

        def invoke(request):
            stages.append(request.stage)
            if request.stage in roles:
                served[request.stage] = {}
                for kind, marker in MARKERS.items():
                    payload = request.prompt.partition(marker)[2].splitlines()[0] if marker in request.prompt else "[]"
                    assert len(payload.encode()) <= 1800
                    served[request.stage][kind] = {row["evidence_id"] for row in json.loads(payload)}
            return _fixture(request, "full", roles)

        budget = 2 if name == "insufficient" else 1800
        config = RetrievalConfig(mode="bge_hybrid" if dense else "text", index_path=index, context_bytes=budget,
                                 dense=dense, timeout_seconds=20 if dense else 5)
        result = run_planner(intake.case_text(), invoker=invoke, retrieval=config,
                             knowledge_graph=GraphConfig(graph, context_bytes=budget, clinical_ranking=clinical_ranking),
                             consensus=ConsensusConfig(mode="adaptive"),
                             critic=CriticConfig(mode="refine"), report=True)
        report = ClinicalReport.model_validate_json(result["report"].model_dump_json())
        assert result["metadata"]["mode"] == "mocked" and report.validation_status == "passed"
        assert stages[0] == "planner" and list(served) == list(roles)
        assert all(entry.original_assessment.cited_evidence_ids() <=
                   (served[entry.specialist]["text"] | served[entry.specialist]["graph"])
                   for entry in report.specialists if entry.original_assessment)
        assert all(ref.source.get("document_sha256") and ref.source.get("url")
                   if ref.modality == "text" else all(ref.source.get(key) for key in ("source_node", "target_node", "relation"))
                   for ref in report.evidence.values())
        assert report.reproducibility.artifacts["graph"]["provenance"]["artifact_sha256"]
        if name == "insufficient":
            assert not any(ids for role in served.values() for ids in role.values())
        else:
            assert all(parts["text"] for parts in served.values())
        patient = patient_report(report, intake, datetime(2026, 12, 15, tzinfo=timezone.utc),
                                 notice="Controlled synthetic assessment for software verification.")
        refs = {title: url for title, url in patient.references.items() if url.startswith("https://medlineplus.gov/")}
        pdf = render_patient_pdf(patient)
        assert pdf.startswith(b"%PDF-") and len(pdf) > 1000
        (output / (name + ".pdf")).write_bytes(pdf)
        (output / (name + "-patient.json")).write_text(patient.model_dump_json(indent=2))
        (output / (name + "-research.json")).write_text(report.model_dump_json(indent=2))
        results[name] = {
            "report": report.status, "mode": result["metadata"]["mode"], "stages": stages,
            "evidence": {role: {kind: len(ids) for kind, ids in ref.items()} for role, ref in served.items()},
            "medlineplus_references": refs, "pdf_bytes": len(pdf), "consensus": report.consensus.status,
            "critic_semantic_performed": report.critic.semantic_performed, "critic_verdicts": report.critic.coverage.verdict_counts,
            "refinement": report.critic.refinement_validation, "refinement_iterations": report.critic.refinement_iterations,
            "evidence_status": {entry.specialist: entry.evidence_status for entry in report.specialists},
        }
        if dense is not None:
            workflow = result["metadata"]
            assert report.reproducibility.artifacts["text"]["provenance"]["embedding"]["dimensions"] == 384
            assert any(stage["ranking"]["components"] for stage in workflow["retrieval"]["specialists"].values()
                       if stage["status"] == "available") or name == "insufficient"
            results[name].update(
                workflow_status=workflow["status"], validation_status=report.validation_status,
                critic_status=report.execution.critic_status, critic_termination=report.critic.verification_termination,
                graph_reasons={role: stage["reason"] for role, stage in
                               workflow["knowledge_graph"]["specialists"].items()},
                urgent_warning=bool(patient.urgent_warning),
            )
    assert any(x["medlineplus_references"] for x in results.values())
    assert results["cross_specialty"]["refinement_iterations"] >= 1
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("text", type=Path)
    cli.add_argument("graph", type=Path)
    cli.add_argument("destination", type=Path)
    cli.add_argument("--bge", type=Path, nargs=3, metavar=("PYTHON", "MODEL", "INDEX"))
    cli.add_argument("--filtered", action="store_true")
    args = cli.parse_args()
    dense = None
    if args.bge:
        from app.rag.bge import DenseConfig

        from app.rag.relevance import RelevancePolicy

        dense = DenseConfig(*args.bge, relevance=RelevancePolicy() if args.filtered else None)
    elif args.filtered:
        cli.error("--filtered requires --bge.")
    args.destination.mkdir(mode=0o700)
    print(json.dumps(run(args.text, args.graph, args.destination, dense, clinical_ranking=args.filtered),
                     indent=2, default=str))
