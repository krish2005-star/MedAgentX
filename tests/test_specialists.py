from unittest.mock import Mock, patch

import pytest

from app.gemini import ModelResponse
from app.schemas import PlannerOutput
from app.specialists.cardiology import cardiology_agent
from app.specialists.gastroenterology import gastroenterology_agent
from app.specialists.general_medicine import general_medicine_agent
from app.specialists.neurology import neurology_agent
from app.specialists.pulmonology import pulmonology_agent
from app.state import RunContext, initial_state


@pytest.mark.parametrize("agent,role,alias", [
    (pulmonology_agent, "Pulmonology", "Pulmonologist"),
    (cardiology_agent, "Cardiology", "Cardiologist"),
    (neurology_agent, "Neurology", "Neurologist"),
    (gastroenterology_agent, "Gastroenterology", "Gastroenterologist"),
    (general_medicine_agent, "GeneralMedicine", "General Medicine Specialist"),
])
def test_standalone_specialist_entry_point_preserves_canonical_state(agent, role, alias):
    plan = PlannerOutput(
        case_summary="Synthetic case", complexity="LOW", selected_specialists=[role],
        routing_rationale="Synthetic role", requires_multi_specialist=False,
        specialist_tasks=[{"specialist": role, "tasks": ["Review synthetic role task"]}],
    )
    provider = Mock(return_value=ModelResponse({
        "specialist": alias, "assessment": "Fixture assessment", "risk_level": "UNCERTAIN",
        "rationale": "Fixture rationale",
    }))
    run = RunContext(invoker=provider)
    state = {**initial_state("Synthetic case"), "planner_output": plan}

    with patch("app.specialists._shared.RunContext", return_value=run):
        result = agent(state)

    assert result["specialist_outputs"][role].specialist == role
    assert result["metadata"]["status"] == "complete"
    assert provider.call_count == 1
    assert f'Set specialist to exactly "{role}"' in provider.call_args.args[0].prompt
    assert "Review synthetic role task" in provider.call_args.args[0].prompt
