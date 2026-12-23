"""Controlled scope, coverage, mapping, and grammar tests for local v5."""
import json

import pytest
from pydantic import ValidationError

from app import local_constraints as c
from app.config import Settings
from app.consensus.schemas import ConsensusConfig, HypothesisContext
from app.critic.schemas import CriticConfig, Question
from app.gemini import ModelResponse
from app.local_llm import MODEL, LocalRuntime
from app.main import run_planner
from app.schemas import RoutedPlannerOutput

TEXT = "ev-" + "1" * 24
GRAPH = "kg-" + "2" * 24


def question(index, *sources):
    return Question(id=f"question-{index}", claim_id=f"claim-{index}", question="Workshop audit",
                    specialist="Inventory", evidence_ids=list(sources))


def test_specialty_const_and_distinct_text_graph_references():
    model = c.specialist_schema("Neurology", [TEXT, GRAPH])
    payload = {"role":"Neurology","summary":"Workshop review","rationale":"Fictional only","risk":"UNCERTAIN",
               "status":"insufficient","possibilities":[],"findings":[{"text":"Ledger observation","refs":[TEXT,GRAPH]}],
               "gaps":["Check date"],"limits":[]}
    accepted = model.model_validate(payload)
    assert accepted.canonical().cited_evidence_ids() == {TEXT, GRAPH}
    assert c.grammar(model) == c.grammar(c.specialist_schema("Neurology", [GRAPH, TEXT]))
    assert "Neurology" in c.grammar(model) and GRAPH in c.grammar(model)
    with pytest.raises(ValidationError):
        model.model_validate({**payload,"role":"Cardiology"})
    with pytest.raises(ValidationError):
        model.model_validate({**payload,"findings":[{"text":"Ref","refs":["ev-"+"0"*24]}]})
    with pytest.raises(ValidationError):
        c.specialist_schema("Neurology", []).model_validate(payload)
    with pytest.raises(ValueError, match="repeats"):
        model.model_validate({**payload,"findings":[{"text":"Ref","refs":[TEXT,TEXT]}]}).canonical()


def test_fixed_consensus_rows_and_row_bound_relationships():
    contexts = [HypothesisContext(hypothesis_id=f"item-{i}", finding_ids=[f"finding-{i}"] if i else [],
                                  missing_ids=[], contradictory_ids=["opposition"], evidence=[],
                                  evidence_status={}) for i in range(2)]
    model = c.synthesis_schema(contexts, ["gap"])
    packet = {"order":[1],"rows":{"h0":{"f":[],"m":[],"e":[]},"h1":{"f":[0],"m":[],"e":[]}},
              "missing":[0],"abstain":False}
    canonical = c.synthesize(model.model_validate(packet), contexts, ["gap"])
    assert canonical.hypotheses[0].finding_ids == ["finding-1"]
    assert canonical.priority_missing_ids == ["gap"] and contexts[1].contradictory_ids == ["opposition"]
    with pytest.raises(ValidationError):
        model.model_validate({**packet,"rows":{"h1":packet["rows"]["h1"]}})
    with pytest.raises(ValidationError):
        model.model_validate({**packet,"rows":{**packet["rows"],"h0":{"f":[0],"m":[],"e":[]}}})
    with pytest.raises(ValueError,match="unranked"):
        c.synthesize(model.model_validate({**packet,"order":[0]}), contexts, ["gap"])
    with pytest.raises(ValueError,match="Duplicate"):
        c.synthesize(model.model_validate({**packet,"order":[1,1]}), contexts, ["gap"])
    with pytest.raises(ValidationError):
        model.model_validate_json(json.dumps(packet).replace('"h0":','"h2":'))


def test_fixed_verification_rows_explicit_unverified_and_scoped_indices():
    qs = [question(0,TEXT), question(1,TEXT,GRAPH)]
    model = c.comparison_schema(qs, [])
    unverified = {"v":"unverified","why":"Not assessed","act":"unverified","s":[],"o":[],"x":[],"limits":[]}
    verified = {**unverified,"v":"partially_supported","act":"qualify","s":[1],"why":"General link only"}
    reply = model.model_validate({"c0":unverified,"c1":verified})
    result = c.comparisons(reply, qs, [])
    assert len(result.findings) == 1 and result.findings[0].supporting_evidence_ids == [GRAPH]
    with pytest.raises(ValidationError):
        model.model_validate({"c1":verified})
    with pytest.raises(ValidationError):
        model.model_validate({"c0":verified,"c1":unverified})
    with pytest.raises(ValueError):
        c.comparisons(model.model_validate({"c0":{**unverified,"s":[0]},"c1":verified}),qs,[])
    assert '"c0"' in c.grammar(model).replace(r'\"','"')


def test_verified_answers_edits_and_recheck_keep_missing_judgments_explicit():
    qs = [question(0,TEXT),question(1,GRAPH)]
    ans = c.answer_schema(qs, ["case-1"]).model_validate({
        "q0":{"status":"answer","note":"Ledger indicates count","e":[0],"x":[0]},
        "q1":{"status":"unverified","note":"Association only","e":[],"x":[]}})
    assert [row.question_id for row in c.answers(ans, qs, ["case-1"]).answers] == ["question-0"]
    offered = {"claim-0":{"qualify"}, "claim-1":{"flag"}}
    edit = c.refinement_schema(offered).model_validate({"r0":"qualify","r1":"no_edit"})
    assert [row.claim_id for row in c.refinements(edit, offered).operations] == ["claim-0"]
    with pytest.raises(ValidationError):
        c.refinement_schema(offered).model_validate({"r0":"flag","r1":"no_edit"})
    with pytest.raises(ValidationError):
        c.recheck_schema(offered).model_validate({"r0":"unverified"})
    assert not c.rechecks(c.recheck_schema(offered).model_validate({"r0":"unverified","r1":"unverified"}), offered).accepted_claim_ids


def test_runtime_requires_qualification_for_custom_grammar():
    with pytest.raises(ValueError):
        LocalRuntime(constrained=True)


def test_v5_normal_workflow_reports_unverified_critics_and_canonical_refinement():
    roles = ["Cardiology","Neurology"]
    stages = []
    def dispatch(req):
        stages.append(req.stage)
        name = req.schema.__name__
        if req.schema is RoutedPlannerOutput:
            return ModelResponse({"case_summary":"Workshop inventory", "complexity":"MEDIUM",
                                  "selected_specialists":roles,"requires_multi_specialist":True,
                                  "routing_rationale":"Separate fictional concerns.",
                                  "specialist_tasks":[{"specialist":r,"tasks":["Inspect workshop records"]} for r in roles]})
        if name == "ScopedSpecialist":
            return ModelResponse({"role":req.stage,"summary":"Inventory incomplete","rationale":"Records disagree",
                                  "risk":"UNCERTAIN","status":"tentative",
                                  "possibilities":[{"text":f"{req.stage} ledger could be stale","refs":[]}],
                                  "findings":[{"text":"No sign-off recorded","refs":[]}],"gaps":["Check date"],"limits":[]})
        data = json.loads(req.prompt.split("data (JSON): ",1)[1])
        if name == "ScopedSynthesis":
            return ModelResponse({"order":[0],"rows":{f"h{i}":{"f":[],"m":[],"e":[]}
                                                        for i,_ in enumerate(data["hypothesis_context"])},
                                  "missing":[0],"abstain":False})
        if name == "ScopedAnswers":
            return ModelResponse({key:{"status":"answer","note":"Date not recorded","e":[],"x":[]}
                                  for key in data["questions"]})
        if name == "ScopedComparisons":
            return ModelResponse({key:{"v":"insufficient" if i==0 else "unverified","why":"Date not recorded",
                                       "act":"qualify" if i==0 else "unverified","s":[],"o":[],"x":[],"limits":[]}
                                  for i,key in enumerate(data["comparisons"])})
        if name == "ScopedRefinement":
            return ModelResponse({key:"qualify" for key in data["candidates"]})
        if name == "ScopedRecheck":
            return ModelResponse({key:"accept" for key in data["edits"]})
        pytest.fail(req.stage)
    dispatch.qualification = dispatch.constrained = True
    result = run_planner("Fictional workshop inventory with incomplete date and an equipment dispute.",
                         settings=Settings(planner_model=MODEL,run_budget=1800,request_timeout=260),
                         invoker=dispatch,local_provider=True,optimize_local=True,compact_local=True,report=True,
                         consensus=ConsensusConfig(mode="single"),critic=CriticConfig(mode="refine"))
    report = result["report"]
    assert report.validation_status == "passed"
    assert result["metadata"]["retry_count"] == 0
    assert {"critic_refine_1","critic_recheck_1"} <= set(stages)
    assert report.critic.coverage.checked == 1 and report.critic.coverage.unchecked > 0
    assert report.critic.coverage.reverified == 1
    assert report.reproducibility.model_settings["reference_constraints"] == c.VERSION


def test_rejected_grammar_does_not_consume_native_dispatch_budget(monkeypatch):
    from contextlib import nullcontext

    worker = LocalRuntime(optimized=True, qualification=True, constrained=True)
    monkeypatch.setattr(worker, "_deadline", lambda seconds: nullcontext(seconds))
    monkeypatch.setattr(worker, "_tokens", lambda *_: ([1], "fictional"))
    model = c.required("UnsupportedUnboundedInteger", value=(int, ...))
    with pytest.raises(ValueError, match="Unsupported constrained field"):
        worker.generate("fictional", model, 32, 10)
    assert worker.dispatched == worker.input_reserved == worker.output_reserved == 0
    assert not worker.last_dispatch
