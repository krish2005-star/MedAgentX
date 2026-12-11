"""Offline integrity, source scoping and refinement tests."""

import pytest
from langchain_core.exceptions import OutputParserException

from app.consensus.aggregate import aggregate, prepare_input
from app.critic.claims import extract_claims, structural_review
from app.critic.schemas import (AnswerBatch, Claim, Comparison, CriticConfig, CriticInput, CriticOutput,
                                EditBatch, Question)
from app.critic.verification import plan_questions, validate_answers, validate_findings
from app.critic.workflow import allowed_edits, validate_edits
from app.schemas import EvidenceSpecialistOutput, PlannerOutput
from evaluation.critic import evaluate

TEXT = "ev-" + "1" * 24
GRAPH = "kg-" + "2" * 24
ROLES = ["Cardiology", "Neurology"]


@pytest.fixture
def data():
    plan = PlannerOutput(
        case_summary="Synthetic case.", complexity="MEDIUM", selected_specialists=ROLES,
        reasoning_tasks=["Synthetic task."], routing_rationale="Fixture.", requires_multi_specialist=True,
    )
    reports = {}
    for role in ROLES:
        cardiac = role == "Cardiology"
        reports[role] = EvidenceSpecialistOutput(
            specialist=role, assessment=f"{role} original concern.", risk_level="HIGH" if cardiac else "LOW",
            possible_conditions=["Condition A" if cardiac else "Condition B"],
            supporting_findings=["Arm numbness" if cardiac else "No arm numbness"],
            missing_information=["Clarify timing."], limitations=["Limited synthetic history."], rationale="Fixture.",
            evidence_supported_conditions=[{
                "statement": "Condition A" if cardiac else "Condition B",
                "evidence_ids": [TEXT] if cardiac else [GRAPH],
            }],
            evidence_supported_findings=[] if cardiac else [{
                "statement": "The relationship causes Condition B.", "evidence_ids": [GRAPH],
            }],
        )
    text_sources = {"Cardiology": {
        "status": "available", "retrieved_evidence_ids": [TEXT],
        "sources": [{"evidence_id": TEXT, "url": "https://example.org/fixture"}],
    }}
    graph_sources = {"Neurology": {
        "status": "available", "retrieved_evidence_ids": [GRAPH],
        "sources": [{"evidence_id": GRAPH, "source_node": {"name": "A"}, "target_node": {"name": "B"},
                     "relation": "disease_phenotype_positive"}],
    }}
    upstream = prepare_input(
        "Patient reports no weakness. Exam recorded full movement.", plan, reports, {}, text_sources, graph_sources,
        text_excerpts={TEXT: "Original synthetic text excerpt."},
    )
    return CriticInput(upstream=upstream, consensus=aggregate(upstream, "deterministic"))


def test_extraction_is_stable_preserves_negation_and_source_types(data):
    claims = extract_claims(data)
    assert extract_claims(data.model_copy(deep=True)) == claims
    assert len({claim.id for claim in claims}) == len(claims)
    assert (claims[0].text, claims[0].kind) == ("Patient reports no weakness.", "case_report")
    assert claims[1].kind == "case_observation"
    hypothesis = next(claim for claim in claims if claim.kind == "hypothesis")
    assert hypothesis.specialists == ["Cardiology"]
    assert hypothesis.evidence_ids == [TEXT] and hypothesis.item_id and hypothesis.contradictory_ids
    assert any(claim.kind == "further_assessment" for claim in claims)
    assert any(claim.kind == "uncertainty" and claim.protected for claim in claims)
    graph = next(claim for claim in claims if claim.kind == "graph_relationship")
    assert graph.text == "A → B (disease_phenotype_positive)" and graph.evidence_ids == [GRAPH]


def test_structural_checks_keep_contradiction_distinct_from_citation_membership(data):
    issues, preserved = structural_review(data)
    assert not any(item.level == "invalid" for item in issues)
    assert {"literal_contradiction", "graph_association_overclaim", "missing_evidence"}.issubset(
        {item.code for item in issues}
    )
    assert preserved.high_risk_concerns == data.consensus.safety_concerns
    assert preserved.missing_item_ids and preserved.unresolved_issue_ids and preserved.minority_item_ids


@pytest.mark.parametrize("defect,expected", [
    ("invented_finding", "unsupported_patient_finding"),
    ("bad_id", "invalid_item_reference"),
    ("unknown_cite", "unknown_evidence"),
    ("other_role", "cross_context_evidence"),
    ("invalid_role", "invalid_specialist"),
    ("graph_reversed", "graph_relationship_mismatch"),
    ("missing_ref", "missing_evidence_provenance"),
    ("duplicate", "duplicate_evidence"),
    ("safety", "missing_high_risk_concern"),
    ("missing", "missing_information"),
    ("issue", "omitted_unresolved_issue"),
    ("status", "execution_status_mismatch"),
    ("availability", "evidence_availability_mismatch"),
])
def test_corrupted_consensus_is_detected_against_upstream(data, defect, expected):
    result = data.consensus
    hypothesis = next(item for item in result.items if item.kind == "hypothesis")
    finding = next(item for item in result.items if item.kind == "finding")
    if defect == "invented_finding":
        finding.text = "New unsupported patient observation."
    elif defect == "bad_id":
        finding.id = "foreign-item"
    elif defect == "unknown_cite":
        hypothesis.contributions[0].evidence[0].evidence_id = "ev-unknown"
    elif defect == "other_role":
        hypothesis.contributions[0].evidence[0].evidence_id = GRAPH
    elif defect == "invalid_role":
        finding.contributions[0].specialist = "InventedRole"
    elif defect == "graph_reversed":
        ref = next(ref for ref in result.evidence if ref.modality == "graph")
        ref.source["source_node"], ref.source["target_node"] = ref.source["target_node"], ref.source["source_node"]
    elif defect == "missing_ref":
        result.evidence.pop()
    elif defect == "duplicate":
        result.evidence.append(result.evidence[0])
    elif defect == "safety":
        result.safety_concerns.clear()
    elif defect == "missing":
        result.items = [item for item in result.items if item.kind != "missing"]
    elif defect == "issue":
        result.unresolved_issue_ids = []
    elif defect == "status":
        result.successful_specialists.remove("Cardiology")
    elif defect == "availability":
        result.evidence_status["Cardiology"]["text"] = "disabled"
    issues, preserved = structural_review(data)
    assert expected in {item.code for item in issues if item.level == "invalid"}
    assert preserved.high_risk_concerns and preserved.unresolved_issue_ids and preserved.missing_item_ids


def test_question_priority_and_neutrality(data):
    claims = extract_claims(data)
    config = CriticConfig(mode="cove", max_claims=3, max_questions=2)
    first = plan_questions(claims, data, config)
    assert plan_questions(claims, data, config) == first
    assert len(first) == 2
    selected = {claim.id: claim for claim in claims}
    assert selected[first[0].claim_id].kind == "safety_concern"
    assert all(selected[question.claim_id].text not in question.question for question in first)


@pytest.mark.parametrize("bad", ["unknown_question", "foreign_source", "foreign_case", "empty", "inline_source"])
def test_unscoped_verification_answers_rejected(bad):
    question = Question(id="q", claim_id="c", question="Question?", specialist="Cardiology", evidence_ids=[TEXT])
    data = {"question_id": "q", "summary": "Fixture.", "evidence_ids": [TEXT], "case_statement_ids": ["case"]}
    if bad == "unknown_question":
        data["question_id"] = "foreign"
    if bad == "foreign_source":
        data["evidence_ids"] = [GRAPH]
    if bad == "foreign_case":
        data["case_statement_ids"] = ["invented"]
    if bad == "inline_source":
        data["summary"] = f"Fixture references [{GRAPH}]."
    batch = AnswerBatch.model_validate({"answers": [] if bad == "empty" else [data]})
    with pytest.raises(OutputParserException):
        validate_answers(batch, {"q": question}, {"case"})


@pytest.mark.parametrize("verdict,support,opposition,case_ids,valid", [
    ("supported", [TEXT], [], ["case"], True),
    ("partially_supported", [GRAPH], [], ["case"], True),
    ("contradicted", [], [TEXT], ["case"], True),
    ("insufficient", [], [], [], True),
    ("unverifiable", [], [], [], True),
    ("not_applicable", [], [], [], True),
    ("contradicted", [], [], [], False),
    ("contradicted", [], [GRAPH], ["case"], False),
    ("supported", [GRAPH], [], ["case"], False),
    ("supported", [TEXT], [], [], False),
    ("supported", ["wrong"], [], ["case"], False),
])
def test_verdict_scope_and_graph_association_limits(data, verdict, support, opposition, case_ids, valid):
    refs = {ref.evidence_id: ref for ref in data.consensus.evidence}
    claim = Claim(id="c", kind="hypothesis", text="Synthetic possibility.")
    question = Question(id="q", claim_id="c", question="Question?", specialist="Cardiology",
                        evidence_ids=[TEXT, GRAPH])
    result = Comparison.model_validate({"findings": [{
        "claim_id": "c", "verdict": verdict, "rationale": "Controlled fixture.",
        "supporting_evidence_ids": support, "contradictory_evidence_ids": opposition,
        "case_statement_ids": case_ids, "action": "clinical_review",
    }]})
    if valid:
        validate_findings(result, {"c": question}, {"c": claim}, {"case"}, refs)
    else:
        with pytest.raises(OutputParserException):
            validate_findings(result, {"c": question}, {"c": claim}, {"case"}, refs)


def test_only_unprotected_contradicted_claim_may_be_withdrawn():
    result = Comparison.model_validate({"findings": [{
        "claim_id": "id", "verdict": "contradicted", "rationale": "Fixture", "action": "withdraw",
    }]}).findings[0]
    ordinary = Claim(id="id", text="Claim", kind="specialist_finding")
    protected = ordinary.model_copy(update={"protected": True})
    assert "withdraw" in allowed_edits(ordinary, result)
    assert "withdraw" not in allowed_edits(protected, result)
    edit = EditBatch.model_validate({"operations": [{"claim_id": "id", "action": "withdraw"}]})
    with pytest.raises(OutputParserException):
        validate_edits(edit, {"id": allowed_edits(protected, result)})


@pytest.mark.parametrize("kwargs", [
    {"mode": "unsupported"}, {"max_claims": 17}, {"max_questions": 0},
    {"max_iterations": 3}, {"max_provider_attempts": 19}, {"timeout_seconds": 0},
    {"context_bytes": 0}, {"max_retrieval_operations": 25}, {"attempts_per_stage": 4},
])
def test_invalid_config_rejected(kwargs):
    with pytest.raises(ValueError):
        CriticConfig(**kwargs)


def test_scorer_reports_explicit_labels_and_unchecked_predictions():
    data = CriticOutput.model_validate({
        "mode": "cove", "status": "partial", "termination": "partial_verification",
        "claims": [{"id": "one", "text": "Fixture", "kind": "hypothesis"}],
        "findings": [{"claim_id": "one", "verdict": "insufficient", "rationale": "Fixture", "action": "flag",
                      "evidence_scope": "no_cited_basis"}],
    })
    labels = {"label": "explicit software fixture", "claim_ids": ["one", "two"],
              "verdicts": {"one": "insufficient", "two": "contradicted"}}
    scores = evaluate(data, labels)
    assert scores["claim_extraction_coverage"] == 0.5
    assert scores["semantic_confusion"] == {"insufficient": {"insufficient": 1}, "contradicted": {"unchecked": 1}}
    assert scores["contradiction_detection"]["fn"] == 1
    assert scores["insufficient_or_unverifiable_detection"]["f1"] == 1
