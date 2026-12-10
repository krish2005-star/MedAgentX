import pytest
from pydantic import ValidationError

from app.schemas import PlannerOutput, SpecialistOutput


def route(**updates):
    return {
        "case_summary": "Synthetic summary",
        "complexity": "MEDIUM",
        "selected_specialists": ["Cardiology", "Neurology"],
        "specialist_tasks": [
            {"specialist": "Neurology", "tasks": ["Neurology fixture task"]},
            {"specialist": "Cardiologist", "tasks": ["Cardiology fixture task"]},
        ],
        "routing_rationale": "Synthetic routing rationale",
        "requires_multi_specialist": True,
        **updates,
    }


def test_role_tasks_are_isolated_and_flat_view_follows_selection():
    plan = PlannerOutput.model_validate(route())
    assert plan.reasoning_tasks == ["Cardiology fixture task", "Neurology fixture task"]
    assert plan.tasks_for("Neurology") == ["Neurology fixture task"]


def test_legacy_plan_and_high_single_specialty_are_supported():
    plan = PlannerOutput.model_validate(route(
        complexity="HIGH", selected_specialists=["  general  medicine  "],
        requires_multi_specialist=False, specialist_tasks=None, reasoning_tasks=["Legacy task"],
    ))
    assert plan.selected_specialists == ["GeneralMedicine"]
    assert plan.tasks_for("GeneralMedicine") == ["Legacy task"]


@pytest.mark.parametrize("change", [
    {"case_summary": "  "},
    {"complexity": "OTHER"},
    {"complexity": "LOW"},
    {"selected_specialists": []},
    {"selected_specialists": ["Cardiology", "Cardiologist"]},
    {"selected_specialists": ["Unregistered", "Neurology"]},
    {"requires_multi_specialist": False},
    {"requires_multi_specialist": "true"},
    {"specialist_tasks": []},
    {"specialist_tasks": [{"specialist": "Cardiology", "tasks": ["Task"]}]},
    {"specialist_tasks": [
        {"specialist": "Cardiology", "tasks": ["Task"]},
        {"specialist": "Neurology", "tasks": ["Task"]},
        {"specialist": "Neurologist", "tasks": ["Task"]},
    ]},
    {"specialist_tasks": [
        {"specialist": "Cardiology", "tasks": ["Task"]},
        {"specialist": "Pulmonology", "tasks": ["Unselected task"]},
    ]},
    {"specialist_tasks": [
        {"specialist": "Cardiology", "tasks": [" "]},
        {"specialist": "Neurology", "tasks": ["Task"]},
    ]},
    {"specialist_tasks": None},
    {"routing_rationale": ""},
])
def test_inconsistent_or_incomplete_plan_is_rejected(change):
    with pytest.raises(ValidationError):
        PlannerOutput.model_validate(route(**change))


@pytest.mark.parametrize("change", [
    {"specialist": "unregistered"},
    {"risk_level": "INVALID"},
    {"assessment": " "},
    {"possible_conditions": [""]},
    {"rationale": ""},
    {"risk_level": None},
])
def test_malformed_specialist_output_is_rejected(change):
    with pytest.raises(ValidationError):
        SpecialistOutput.model_validate({
            "specialist": "Gastroenterologist", "risk_level": "UNCERTAIN",
            "assessment": "Fixture", "rationale": "Fixture", **change,
        })


@pytest.mark.parametrize("alias,canonical", [
    ("Gastroenterologist", "Gastroenterology"),
    ("Cardiologist", "Cardiology"),
    ("Neurologist", "Neurology"),
    (" Pulmonology Specialist Agent ", "Pulmonology"),
    ("general   medicine specialist", "GeneralMedicine"),
])
def test_reviewed_specialist_aliases(alias, canonical):
    output = SpecialistOutput(specialist=alias, risk_level="UNCERTAIN", assessment="Fixture", rationale="Fixture")
    assert output.specialist == canonical
    assert output.limitations == []
