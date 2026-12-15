"""Reproduce report scenarios offline with synthetic cases and controlled responses."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from app.consensus.schemas import ConsensusConfig
from app.critic.schemas import CriticConfig
from app.gemini import ModelResponse
from app.kg.context import GraphConfig
from app.kg.store import Dataset, build_graph
from app.main import load_sample_cases, run_planner
from app.rag.context import RetrievalConfig

from .render import render_markdown

SCENARIOS = (
    "full", "single-specialist", "partial-specialist", "consensus-disabled", "critic-disabled",
    "deterministic-critic", "semantic", "unreverified", "upstream-failure",
)
GRAPH_DATA = Path(__file__).resolve().parents[2] / "data" / "graph"
SYNTHETIC_ROUTES = {
    "case_001": ("Pulmonology",),
    "case_002": ("Cardiology", "Neurology"),
    "case_003": ("Gastroenterology", "GeneralMedicine"),
}
TASKS = {
    "Cardiology": "Consider chest discomfort and shortness of breath.",
    "Neurology": "Consider dizziness and left arm numbness.",
    "Pulmonology": "Consider cough, wheezing, and shortness of breath.",
    "Gastroenterology": "Consider the reported abdominal discomfort.",
    "GeneralMedicine": "Review the reported medical history and multisystem symptoms.",
}


def demo_graph(path, data_directory=GRAPH_DATA):
    manifest = json.loads((data_directory / "primekg-development-v2.1.json").read_text(encoding="utf-8"))
    build_graph(data_directory / "primekg-development-v2.1.csv", path, Dataset(**manifest["dataset"]),
                aliases=data_directory / "primekg-development-aliases.json")
    return GraphConfig(path)


def _fixture(request, scenario, roles):
    stage = request.stage
    if stage == "planner":
        if scenario == "upstream-failure":
            return ModelResponse({})
        return ModelResponse({
            "case_summary": "Synthetic case for report assembly.",
            "complexity": "LOW" if len(roles) == 1 else "MEDIUM",
            "selected_specialists": list(roles), "requires_multi_specialist": len(roles) > 1,
            "routing_rationale": "The fixture assigns each concern to a relevant specialty.",
            "specialist_tasks": [{"specialist": role, "tasks": [TASKS[role]]} for role in roles],
        })
    if stage in roles:
        if stage == "Neurology" and scenario == "partial-specialist":
            return ModelResponse({})
        answer = {
            "specialist": stage, "assessment": f"Controlled {stage} assessment for the synthetic case.",
            "rationale": "This response exercises source attribution and uncertainty presentation.",
            "risk_level": "HIGH" if stage == "Cardiology" else "LOW",
            "possible_conditions": [f"Fixture {stage} hypothesis"],
            "supporting_findings": {
                "Cardiology": ["Left arm numbness", "Chest discomfort"],
                "Neurology": ["No left arm numbness", "Dizziness"],
                "Pulmonology": ["Persistent cough"],
                "Gastroenterology": ["Abdominal discomfort"],
                "GeneralMedicine": ["Reported hypertension and diabetes"],
            }[stage],
            "missing_information": ["Clarify symptom timing.", "Unavailable investigation results."],
            "limitations": ["Controlled software fixture."],
        }
        for label in ("References (JSON array): ", "Graph relationships (JSON array): "):
            if label in request.prompt:
                references = json.loads(request.prompt.split(label, 1)[1].splitlines()[0])
                if references:
                    answer.setdefault("evidence_supported_conditions", []).append({
                        "statement": answer["possible_conditions"][0], "evidence_ids": [references[0]["evidence_id"]],
                    })
        return ModelResponse(answer)
    if stage.startswith("debate_"):
        payload = json.loads(request.prompt.split("Consensus data (JSON): ", 1)[1])
        return ModelResponse({"issue_id": payload["issue"]["id"],
                              "specialist": payload["specialist"], "position": "uncertain"})
    if stage == "consensus":
        payload = json.loads(request.prompt.split("Consensus data (JSON): ", 1)[1])
        return ModelResponse({"hypotheses": [{"hypothesis_id": item["hypothesis_id"]}
                                             for item in payload["hypothesis_context"]]})

    payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
    if stage == "critic_answer":
        return ModelResponse({"answers": [{"question_id": item["question_id"],
                                           "summary": "The provided material is insufficient for this fixture."}
                                          for item in payload["questions"]]})
    if stage == "critic_compare":
        return ModelResponse({"findings": [{"claim_id": item["claim"]["id"], "verdict": "insufficient",
                                            "rationale": "Controlled comparison for report verification.",
                                            "action": "clinical_review"}
                                           for item in payload["comparisons"]]})
    if stage.startswith("critic_refine_"):
        return ModelResponse({"operations": [{"claim_id": item["claim"]["id"], "action": "qualify"}
                                             for item in payload["candidates"]]})
    if stage.startswith("critic_recheck_"):
        return ModelResponse({"accepted_claim_ids": [item["operation"]["claim_id"] for item in payload["edits"]]})
    raise AssertionError(f"Unexpected fixture stage {stage}")


def synthetic_invoker(case_id):
    """Return a controlled provider for a known bundled case."""
    roles = SYNTHETIC_ROUTES[case_id]
    return lambda request: _fixture(request, "full", roles)


def run_demo(scenario):
    if scenario not in SCENARIOS:
        raise ValueError("Unknown report demo scenario.")
    case_id = "case_001" if scenario == "single-specialist" else "case_002"
    case = next(row["patient_case"] for row in load_sample_cases() if row["id"] == case_id)
    roles = SYNTHETIC_ROUTES[case_id]
    consensus = {"full": "adaptive", "consensus-disabled": "disabled"}.get(scenario, "deterministic")
    critic = {"full": "refine", "unreverified": "refine", "semantic": "cove",
              "critic-disabled": "disabled"}.get(scenario, "deterministic")
    with TemporaryDirectory(prefix="medagentx-report-") as work:
        return run_planner(
            case, case_id=case_id, report=True, invoker=lambda request: _fixture(request, scenario, roles),
            retrieval=RetrievalConfig(top_k=2) if scenario == "full" else None,
            knowledge_graph=demo_graph(Path(work) / "development.sqlite") if scenario == "full" else None,
            consensus=ConsensusConfig(mode=consensus, context_bytes=32_768),
            critic=CriticConfig(mode=critic, max_claims=3, retrieve_extra=scenario == "full",
                                max_provider_attempts=3 if scenario == "unreverified" else 4),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=SCENARIOS, default="full")
    parser.add_argument("--format", choices=("json", "markdown"), default="markdown")
    options = parser.parse_args()
    report = run_demo(options.scenario)["report"]
    if options.format == "json":
        print(report.model_dump_json(indent=2))
    else:
        print(render_markdown(report), end="")
    return int(report.validation_status == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
