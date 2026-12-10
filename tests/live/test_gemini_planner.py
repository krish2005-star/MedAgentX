import pytest

from app.main import load_sample_cases
from app.planner import planner_agent

pytestmark = pytest.mark.live


def test_gemini_planner_only():
    case = next(case for case in load_sample_cases() if case["id"] == "case_001")
    result = planner_agent({"patient_case": case["patient_case"]})
    assert result["planner_output"] is not None, result["errors"]
    assert result["planner_output"].specialist_tasks
