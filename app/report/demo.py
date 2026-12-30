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


def _fixture(request, scenario, roles, patient_case=None):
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
        case_text = (patient_case or request.prompt).casefold()
        observations = {
            "Cardiology": (("chest discomfort", "Chest discomfort"),
                           ("left arm numbness", "Left arm numbness")),
            "Neurology": (("dizziness", "Dizziness"),
                          ("no left arm numbness", "No left arm numbness")),
            "Pulmonology": (("cough", "Persistent cough"),
                            ("wheezing", "Wheezing"),
                            ("shortness of breath", "Shortness of breath")),
            "Gastroenterology": (("abdominal discomfort", "Abdominal discomfort"),
                                 ("black stool", "Black stool")),
            "GeneralMedicine": (("hypertension and diabetes", "Reported hypertension and diabetes"),),
        }
        possibilities = {
            "Cardiology": "A heart-related explanation for the reported chest or arm symptoms",
            "Neurology": "A neurological explanation for the reported dizziness or numbness",
            "Pulmonology": "An airway-related explanation for the reported cough or wheezing",
            "Gastroenterology": "A gastrointestinal explanation for the reported abdominal symptoms",
            "GeneralMedicine": "A medical contributor to the reported hypertension and diabetes",
        }
        supporting = [value for trigger, value in observations[stage] if trigger in case_text]
        possible = [possibilities[stage]] if supporting else []
        assessment = (
            "The available synthetic details include " + ", ".join(supporting) + "; the cause remains uncertain."
            if supporting else "The available synthetic details do not establish a specific medical cause."
        )
        answer = {
            "specialist": stage, "assessment": assessment,
            "rationale": "This controlled response uses only the synthetic details listed in the intake.",
            "risk_level": ("HIGH" if stage == "Cardiology" and supporting
                           else "LOW" if supporting else "UNCERTAIN"),
            "possible_conditions": possible,
            "supporting_findings": supporting,
            "missing_information": ["No physical examination findings were supplied."],
            "limitations": [],
        }
        for label in ("References (JSON array): ", "Graph relationships (JSON array): "):
            if label in request.prompt:
                references = json.loads(request.prompt.split(label, 1)[1].splitlines()[0])
                if references and possible:
                    answer.setdefault("evidence_supported_conditions", []).append({
                        "statement": answer["possible_conditions"][0], "evidence_ids": [references[0]["evidence_id"]],
                    })
        if request.schema.__name__ == "LocalEvidenceSpecialistOutput":
            answer["differential_status"] = (
                "evidence_supported" if answer.get("evidence_supported_conditions")
                else "tentative" if possible else "insufficient"
            )
        return ModelResponse(answer)
    if stage.startswith("debate_"):
        payload = json.loads(request.prompt.split("Consensus data (JSON): ", 1)[1])
        return ModelResponse({"issue_id": payload["issue"]["id"],
                              "specialist": payload["specialist"], "position": "uncertain"})
    if stage == "consensus":
        payload = json.loads(request.prompt.split("Consensus data (JSON): ", 1)[1])
        if request.schema.__name__ == "LocalSynthesis":
            contexts = payload.get("hypothesis_context", [])
            priorities = []
            for index, context in enumerate(contexts[:20]):
                priorities.append({
                    "h": index,
                    "f": list(range(min(20, len(context.get("finding_ids", []))))),
                    "c": list(range(min(20, len(context.get("contradictory_ids", []))))),
                    "m": list(range(min(20, len(context.get("missing_ids", []))))),
                    "e": list(range(min(20, len(context.get("evidence", []))))),
                })
            missing = payload.get("priority_missing", [])
            return ModelResponse({"priorities": priorities,
                                  "missing": list(range(min(20, len(missing)))),
                                  "abstain": not bool(priorities)})
        return ModelResponse({"hypotheses": [{"hypothesis_id": item["hypothesis_id"]}
                                             for item in payload["hypothesis_context"]]})

    payload = json.loads(request.prompt.split("Critic data (JSON): ", 1)[1])
    if stage == "critic_answer":
        return ModelResponse({"answers": [{"question_id": item["question_id"],
                                           "summary": "The provided material is insufficient for this fixture."}
                                          for item in payload["questions"]]})
    if stage == "critic_compare":
        if request.schema.__name__ == "DCustomComparison":
            return ModelResponse({"results": [{
                "c": index, "v": "insufficient", "why": "Controlled semantic review lacks sufficient evidence.",
                "act": "clinical_review", "s": [], "o": [], "x": [],
                "limits": ["Controlled offline response; not clinical validation."],
            } for index, _item in enumerate(payload["comparisons"])]})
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
    case = next(row["patient_case"] for row in load_sample_cases() if row["id"] == case_id)
    return lambda request: _fixture(request, "full", roles, case)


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
            case, case_id=case_id, report=True,
            invoker=lambda request: _fixture(request, scenario, roles, case),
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
