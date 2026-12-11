from copy import deepcopy

import pytest
from langchain_core.exceptions import OutputParserException

from app.consensus.aggregate import aggregate, prepare_input
from app.consensus.schemas import ConsensusConfig, Contribution, Item, SynthesisDraft
from app.consensus.workflow import check_synthesis
from app.schemas import EvidenceSpecialistOutput, PlannerOutput, SpecialistOutput
from evaluation.consensus import evaluate

TEXT = "ev-" + "1" * 24
GRAPH = "kg-" + "2" * 24
ROLES = ["Cardiology", "Neurology"]


def plan(roles=ROLES, *, complexity="MEDIUM"):
    return PlannerOutput(
        case_summary="Synthetic case fixture.", complexity=complexity, selected_specialists=roles,
        specialist_tasks=[{"specialist": role, "tasks": ["Fixture task"]} for role in roles],
        routing_rationale="Synthetic routing fixture.", requires_multi_specialist=len(roles) > 1,
    )


def assessment(role, **updates):
    return SpecialistOutput.model_validate({
        "specialist": role, "assessment": f"{role} original assessment.",
        "risk_level": "MODERATE", "rationale": "Fixture only.", **updates,
    })


def run(reports, *, planner=None, text=None, graph=None, stages=None):
    prepared = prepare_input("Synthetic case text.", planner or plan(), reports,
                             stages or {}, text, graph, case_id="fixture")
    return aggregate(prepared, "deterministic")


def test_deduplicates_exact_names_without_merging_distinct_hypotheses():
    reports = {
        "Cardiology": assessment("Cardiologist", possible_conditions=["Type A", "Type B"],
                                 supporting_findings=["Example finding"], missing_information=["Check timing"]),
        "Neurology": assessment("Neurologist", possible_conditions=["  type  a  ", "Type AB"],
                                supporting_findings=["example FINDING"], missing_information=["check timing"]),
    }
    originals = deepcopy(reports)
    result = run(reports)
    hypotheses = [item for item in result.items if item.kind == "hypothesis"]
    assert [item.text for item in hypotheses] == ["Type A", "Type B", "Type AB"]
    assert [item.specialist for item in hypotheses[0].contributions] == ROLES
    assert len(result.agreement_ids) == 3
    assert result.complementary_ids == [item.id for item in hypotheses[1:]]
    assert len([item for item in result.items if item.kind == "missing"]) == 1
    assert run(reports) == result
    assert reports == originals


def test_deduplicates_evidence_but_preserves_context_and_role_scoped_citations():
    text = {"evidence_id": TEXT, "url": "https://example.org/text"}
    graph = {"evidence_id": GRAPH, "relation": "disease_phenotype_positive", "hop": 1}
    reports = {}
    for role, identifier in zip(ROLES, (TEXT, GRAPH), strict=True):
        reports[role] = EvidenceSpecialistOutput.model_validate({
            **assessment(role, possible_conditions=["Shared hypothesis"]).model_dump(),
            "evidence_supported_conditions": [{"statement": "Shared hypothesis", "evidence_ids": [identifier]}],
            "evidence_supported_findings": [{"statement": "Independent interpretation", "evidence_ids": [identifier]}],
        })
    result = run(reports, text={role: {"status": "available", "sources": [text],
                                       "retrieved_evidence_ids": [TEXT]} for role in ROLES},
                 graph={"Neurology": {"status": "available", "sources": [graph], "retrieved_evidence_ids": [GRAPH]}})
    assert [entry.evidence_id for entry in result.evidence] == [TEXT, GRAPH]
    assert result.evidence[0].specialists == ROLES
    assert result.evidence[1].source["relation"] == "disease_phenotype_positive"
    hypothesis = result.hypothesis_context[0]
    assert [(cite.evidence_id, cite.specialist) for cite in hypothesis.evidence] == list(zip((TEXT, GRAPH), ROLES))
    assert set(hypothesis.evidence_status["Cardiology"]) == {"text", "graph"}
    assert any(issue.kind == "missing_evidence" for issue in result.issues)
    wrong_owner = SynthesisDraft.model_validate({"hypotheses": [{
        "hypothesis_id": hypothesis.hypothesis_id,
        "evidence": [{"evidence_id": GRAPH, "specialist": "Cardiology"}],
    }]})
    with pytest.raises(OutputParserException, match="out of scope"):
        check_synthesis(result, wrong_owner)


@pytest.mark.parametrize("one,two,kinds,material", [
    ("Arm numbness", "ARM NUMBNESS", [], False),
    ("Arm numbness is present", "Denies arm numbness", ["explicit_contradiction"], True),
    ("Cramping", "Cough", [], False),
    ("Possible cough", "No possible cough", [], False),
    ("Evidence of a finding", "No evidence of a finding", [], False),
])
def test_distinguishes_literal_contradictions_from_complementary_or_unspecified_items(one, two, kinds, material):
    result = run({role: assessment(role, supporting_findings=[text])
                  for role, text in zip(ROLES, (one, two), strict=True)})
    assert [issue.kind for issue in result.issues] == kinds
    assert any(issue.material for issue in result.issues) is material


def test_differing_interpretations_of_the_same_evidence_require_review():
    reports = {}
    evidence = {}
    for role, statement in zip(ROLES, ("Interpretation A", "Interpretation B"), strict=True):
        reports[role] = EvidenceSpecialistOutput.model_validate({
            **assessment(role).model_dump(),
            "evidence_supported_findings": [{"statement": statement, "evidence_ids": [TEXT]}],
        })
        evidence[role] = {"status": "available", "sources": [{"evidence_id": TEXT}], "retrieved_evidence_ids": [TEXT]}
    result = run(reports, text=evidence)
    assert [issue.kind for issue in result.issues] == ["potential_disagreement"]
    assert not result.issues[0].material
    assert result.unresolved_issue_ids == [result.issues[0].id]


def test_high_risk_minorities_and_missing_information_survive():
    result = run({
        "Cardiology": assessment("Cardiology", risk_level="HIGH", possible_conditions=["Specific concern"],
                                 missing_information=["Critical information"]),
        "Neurology": assessment("Neurology", risk_level="LOW", possible_conditions=["Other concern"]),
    })
    assert result.highest_reported_risk == "HIGH"
    assert result.reported_risks == {"Cardiology": "HIGH", "Neurology": "LOW"}
    assert result.safety_concerns == {"Cardiology": "Cardiology original assessment."}
    assert len(result.complementary_ids) == 2
    assert any(item.text == "Critical information" for item in result.items)
    assert any(issue.kind == "risk_difference" and issue.material for issue in result.issues)


def test_uncertain_risk_becomes_material_on_high_route_with_missing_information():
    reports = {role: assessment(role, risk_level="UNCERTAIN", missing_information=["Case timing"])
               for role in ROLES}
    high = run(reports, planner=plan(complexity="HIGH"))
    medium = run(reports)
    assert any(issue.kind == "uncertain_risk" and issue.material for issue in high.issues)
    assert not any(issue.material for issue in medium.issues)


@pytest.mark.parametrize("count,method,status", [(0, "none", "skipped"), (1, "single_specialist", "passthrough")])
def test_roles_without_outputs_are_not_counted_as_agreeing(count, method, status):
    result = run({role: assessment(role) for role in ROLES[:count]},
                 stages={"Neurology": {"status": "failed", "reason": "timeout"}})
    assert result.status == status and result.method == method and result.partial
    assert result.unavailable_specialists["Neurology"] == "timeout"
    assert "Neurology" not in result.successful_specialists
    assert not result.agreement_ids


def test_explicit_evaluation_checks_preservation_and_unsupported_additions():
    reference = run({
        "Cardiology": assessment("Cardiology", risk_level="HIGH", supporting_findings=["Observation"]),
        "Neurology": assessment("Neurology", risk_level="LOW", supporting_findings=["No observation"]),
    })
    candidate = reference.model_copy(deep=True)
    candidate.items.append(Item(
        id="foreign", kind="finding", text="Fabricated fixture",
        contributions=[Contribution(specialist="InventedSpecialist", original="Fabricated fixture")],
    ))
    labels = {"label": "explicit software fixture", "agreement_ids": [],
              "disagreement_ids": [issue.id for issue in reference.issues]}
    scores = evaluate(reference, candidate, labels=labels, metadata={"consensus": {"additional_requests": 0}})
    assert scores["finding_preservation"] == 1
    assert scores["high_risk_concern_preservation"] == 1
    assert scores["unsupported_finding_count"] == 1
    assert scores["specialist_attribution_validity"] == pytest.approx(2 / 3)
    assert scores["disagreement_ids"] == {"precision": 1.0, "recall": 1.0}
    assert scores["additional_requests"] == 0
    with pytest.raises(ValueError):
        evaluate(reference, candidate, labels={"disagreement_ids": []})


@pytest.mark.parametrize("options", [
    {"mode": "unsupported"}, {"max_rounds": 3}, {"max_participants": 1},
    {"max_debate_requests": 13}, {"synthesis_attempts": 7}, {"context_bytes": 0}, {"timeout_seconds": float("nan")},
])
def test_execution_limits_are_validated(options):
    with pytest.raises(ValueError):
        ConsensusConfig(**options)
