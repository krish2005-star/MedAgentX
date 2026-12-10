import pytest

from app.main import load_sample_cases
from app.planner import planner_agent
from app.specialists.cardiology import cardiology_agent

pytestmark = pytest.mark.live


def test_gemini_cardiology():
    case = next(case for case in load_sample_cases() if case["id"] == "case_002")
    state = planner_agent({"patient_case": case["patient_case"]})
    plan = state["planner_output"]
    assert plan is not None, state["errors"]
    assert "Cardiology" in plan.selected_specialists, plan.selected_specialists
    result = cardiology_agent(state)
    assert "Cardiology" in result.get("specialist_outputs", {}), result.get("errors")
