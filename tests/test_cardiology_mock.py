from unittest.mock import Mock, patch

from app.config import Settings
from app.gemini import ModelResponse
from app.schemas import PlannerOutput, SpecialistOutput
from app.specialists.cardiology import cardiology_agent
from app.state import RunContext, initial_state


def test_cardiology_runs_when_selected():
    planner = PlannerOutput(
        case_summary="Synthetic symptom summary.",
        complexity="MEDIUM",
        selected_specialists=["Cardiology"],
        reasoning_tasks=["Legacy cardiology fixture task."],
        routing_rationale="Cardiac symptoms are present.",
        requires_multi_specialist=False,
    )
    response = SpecialistOutput(
        specialist="Cardiologist",
        assessment="Mock assessment.",
        possible_conditions=["Condition A"],
        risk_level="UNCERTAIN",
        rationale="Mock rationale.",
    )
    state = {**initial_state("Synthetic cardiology case."), "planner_output": planner}
    fake = Mock(return_value=ModelResponse(response))
    run = RunContext(Settings(planner_model="gemini-fixture"), fake)

    with patch("app.specialists._shared.RunContext", return_value=run):
        result = cardiology_agent(state)

    assert result["specialist_outputs"]["Cardiology"] == response
    assert "errors" not in result
    fake.assert_called_once()
    assert "Legacy cardiology fixture task." in fake.call_args.args[0].prompt


def test_cardiology_skips_when_not_selected():
    planner = PlannerOutput(
        case_summary="Synthetic symptom summary.",
        complexity="LOW",
        selected_specialists=["Pulmonology"],
        reasoning_tasks=["Legacy pulmonology fixture task."],
        routing_rationale="A respiratory concern is present.",
        requires_multi_specialist=False,
    )
    state = {**initial_state("Synthetic pulmonology case."), "planner_output": planner}

    with patch("app.specialists._shared.RunContext") as context:
        assert cardiology_agent(state) == {}
    context.assert_not_called()
