"""Opt-in provider verification using only the existing synthetic fixtures."""

import json
import re

import pytest

from app.main import load_sample_cases, run_planner
from app.registry import SPECIALIST_REGISTRY

pytestmark = pytest.mark.live


@pytest.mark.parametrize("case_id", ["case_001", "case_002", "case_003"])
def test_gemini_workflow(case_id):
    case = next(case for case in load_sample_cases() if case["id"] == case_id)
    result = run_planner(case["patient_case"])
    metadata = result["metadata"]
    print(json.dumps({"case_id": case_id, **metadata}))
    assert metadata["mode"] == "gemini"
    assert metadata["status"] == "complete", result["errors"]

    plan = result["planner_output"]
    selected = set(plan.selected_specialists)
    assert metadata["complexity"] in {"LOW", "MEDIUM", "HIGH"}
    assert metadata["selected_specialists"] == plan.selected_specialists
    assert selected <= SPECIALIST_REGISTRY.keys()
    assert set(result["specialist_outputs"]) == selected
    assignments = {assignment.specialist: assignment.tasks for assignment in plan.specialist_tasks}
    assert assignments.keys() == selected
    assert all(assignments.values())
    canonical_outputs = {name: output.specialist for name, output in result["specialist_outputs"].items()}
    assert all(name == specialist for name, specialist in canonical_outputs.items())

    checked = {"planner", *selected}
    for name, stage in metadata["stages"].items():
        if name in checked:
            assert stage["status"] == "success"
            assert stage["attempt_count"] >= 1
            for key in ("prompt_sha256", "schema_sha256"):
                assert re.fullmatch(r"[0-9a-f]{64}", stage[key])
        else:
            assert stage["reason"] == "not_selected"
            assert stage["attempt_count"] == 0
    assert metadata["attempt_count"] == sum(stage["attempt_count"] for stage in metadata["stages"].values())
    assert metadata["attempts_with_usage"] <= metadata["attempt_count"]
