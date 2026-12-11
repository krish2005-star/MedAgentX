"""Show deterministic consensus on an existing synthetic case with a mocked provider."""

from app.gemini import ModelResponse
from app.main import load_sample_cases, run_planner

from .schemas import ConsensusConfig


def run_case_demo(**options):
    case = next(case for case in load_sample_cases() if case["id"] == "case_002")

    def fixture(request):
        if request.stage == "planner":
            return ModelResponse({
                "case_summary": "Synthetic multidisciplinary demonstration.",
                "complexity": "MEDIUM", "selected_specialists": ["Cardiology", "Neurology"],
                "specialist_tasks": [
                    {"specialist": "Cardiology", "tasks": ["Review the cardiac concern."]},
                    {"specialist": "Neurology", "tasks": ["Review the neurological concern."]},
                ],
                "routing_rationale": "The fixture assigns two independent reviews.", "requires_multi_specialist": True,
            })
        cardiac = request.stage == "Cardiology"
        return ModelResponse({
            "specialist": request.stage, "assessment": "Controlled software fixture assessment.",
            "possible_conditions": ["Fixture cardiac hypothesis" if cardiac else "Fixture neurological hypothesis"],
            "supporting_findings": ["Arm numbness" if cardiac else "No arm numbness"],
            "missing_information": ["Clarify reported symptom timing."],
            "risk_level": "HIGH" if cardiac else "LOW", "rationale": "Controlled disagreement fixture.",
        })

    return run_planner(case["patient_case"], case_id=case["id"], invoker=fixture,
                       consensus=ConsensusConfig(mode="deterministic"), **options)


def main():
    result = run_case_demo()
    if result["metadata"]["status"] != "complete":
        return 1
    print(result["consensus_output"].model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
