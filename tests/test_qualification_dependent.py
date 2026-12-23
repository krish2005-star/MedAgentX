from copy import deepcopy
import json

import pytest

from app.consensus.workflow import input_from_run
from app.critic.schemas import CriticInput
from app.local_constraints import grammar
from app.local_llm import LocalRuntime
from app.qualification_attempt import Stop
from app.qualification_dependent import DependentWorkflow, bind_sealed_questions, proposition_owner, sealed_dossiers


def accept(flow, spec, payload):
    built = flow.render(spec)
    name = spec["name"]
    flow.results[name] = built.map_response(built.schema.model_validate(payload))
    if name.startswith("specialist_"):
        flow.run.record(flow.roles[int(name[-1]) - 1], "success", None)
    return built


def upstream(dossier, *, missing=False, ambiguous=False, wrong_role=False):
    flow = DependentWorkflow(dossier, LocalRuntime(optimized=True, qualification=True, constrained=True))
    plan = {"case_summary": "Fictional audit", "complexity": "MEDIUM", "requires_multi_specialist": True,
            "selected_specialists": list(dossier["roles"]), "routing_rationale": "Separate the two audit tasks.",
            "specialist_tasks": [{"specialist": role, "tasks": [task]} for role, task in dossier["roles"].items()]}
    accept(flow, flow.specs[0], plan)
    for spec, role in zip(flow.specs[1:3], flow.roles, strict=True):
        audit = [row["text"] for row in dossier["claims"]
                 if (proposition_owner(dossier, row["references"]) == role) ^ wrong_role]
        ids = dossier["specialist_scopes"][role]
        findings = [{"text": "Additional validated observation", "refs": []}]
        if ambiguous and role == flow.roles[0]:
            findings.append({"text": audit[0], "refs": []})
        accept(flow, spec, {
            "role": role, "summary": "Fictional audit", "rationale": "Assess the recorded information.",
            "risk": "HIGH" if role == flow.roles[1] else "UNCERTAIN", "status": "tentative",
            "possibilities": [{"text": text, "refs": []} for text in audit[1 if missing else 0:]],
            "findings": findings + [{"text": dossier["evidence"][ids[0]], "refs": [ids[0]]}],
            "gaps": ["A signed record is missing."], "limits": ["Timing remains uncertain."],
        })
    accept(flow, flow.specs[3], {"order": [], "rows": {}, "missing": [], "abstain": True})
    return flow


def critic_input(flow):
    return CriticInput(upstream=input_from_run(flow.state, flow.run), consensus=flow.results["consensus"])


@pytest.mark.parametrize("index", [0, 1])
def test_bind_sealed_questions_retains_inventory_and_scope(index):
    dossier = sealed_dossiers()[index]
    flow = upstream(dossier)
    bound = bind_sealed_questions(dossier, critic_input(flow))
    claims = {claim.id: claim for claim in bound.claims}
    assert len(bound.questions) == 6 < len(claims)
    assert set(bound.sources) == dossier["evidence"].keys()
    assert {key: source.excerpt for key, source in bound.sources.items()} == dossier["evidence"]
    for row, question in zip(dossier["claims"], bound.questions, strict=True):
        claim = claims[question.claim_id]
        assert claim.text == row["text"] and claim.specialists == [question.specialist]
        assert not claim.evidence_ids
        assert question.evidence_ids == row["references"]
        assert bound.case_scopes[claim.id]
    assert any(claim.kind == "uncertainty" for claim in claims.values())
    assert bound.preservation.high_risk_concerns


@pytest.mark.parametrize(("mutation", "error"), [
    ("missing", "sealed_claim_missing:item-1"), ("ambiguous", "sealed_claim_ambiguous:item-1"),
    ("wrong_role", "sealed_claim_provenance:item-1"), ("consensus", "sealed_structural_validation"),
    ("upstream_and_consensus", "sealed_evidence_provenance"),
])
def test_bind_rejects_missing_ambiguous_or_misattributed_claims(mutation, error):
    dossier = sealed_dossiers()[0]
    flags = {mutation: True} if mutation in ("missing", "ambiguous", "wrong_role") else {}
    flow = upstream(dossier, **flags)
    data = critic_input(flow)
    if mutation in ("consensus", "upstream_and_consensus"):
        data.consensus.evidence[0].source["document_id"] = "other dossier"
        if mutation == "upstream_and_consensus":
            data.upstream.evidence[0].source["document_id"] = "other dossier"
    with pytest.raises(Stop, match=error):
        bind_sealed_questions(dossier, data)


@pytest.mark.parametrize("dossier", sealed_dossiers(), ids=lambda item: item["scenario"])
def test_dynamic_critic_rendering_and_case_statement_scope(dossier):
    flow = upstream(dossier)
    with pytest.raises(Stop, match="sealed_dependency"):
        flow.render(flow.specs[5])

    reply = {f"q{i}": {"status": "answer", "note": "Scoped audit note.", "e": [0], "x": []}
             for i in range(6)}
    request = flow.render(flow.specs[4])
    assert request.row["grammar"] == grammar(request.schema)
    prompt = json.loads(request.row["prompt"].splitlines()[-1])
    assert len(prompt["questions"]) == 6
    assert {key: record["excerpt"] for key, record in prompt["source_registry"].items()} == dossier["evidence"]
    assert [row["sources"] for row in prompt["questions"].values()] == [c["references"] for c in dossier["claims"]]
    bad = deepcopy(reply)
    bad["q0"]["x"] = prompt["questions"]["q5"]["case_indices"][:1]
    with pytest.raises(ValueError, match="outside the supplied context"):
        request.map_response(request.schema.model_validate(bad))

    accept(flow, flow.specs[4], reply)
    comparison = flow.render(flow.specs[5])
    assert comparison.row["grammar"] == grammar(comparison.schema)
    compare_payload = json.loads(comparison.row["prompt"].splitlines()[-1])
    assert compare_payload["comparisons"]["c0"]["answer"]["summary"] == "Scoped audit note."
    output = {f"c{i}": {"v": "unverified", "why": "Unresolved.", "act": "unverified",
                        "s": [], "o": [], "x": [], "limits": []} for i in range(6)}
    accept(flow, flow.specs[5], output)
    assert flow.review.partial and flow.review.unchecked_claim_ids == list(flow.claims)
    assert flow.render(flow.specs[6]) is None


def test_specialist_packet_uses_only_its_role_evidence():
    dossier = sealed_dossiers()[0]
    flow = upstream(dossier)
    flow.results = {"planner": flow.results["planner"]}
    request = flow.render(flow.specs[1])
    payload = json.loads(request.row["prompt"].splitlines()[-1])
    assert set(payload["records"]) == set(dossier["specialist_scopes"]["Pulmonology"])
    assert dossier["claims"][3]["text"] not in request.row["prompt"]
    assert "claims_in_order" not in request.row["prompt"]


def test_candidate_transition_rejects_skips_startup_dispatch_and_window_reuse(tmp_path):
    from time import monotonic
    from types import SimpleNamespace

    from app.candidate_runtime import CandidateRuntime
    from app.gemini import LocalModelError
    from app.qualification_attempt import Attempt

    attempt = Attempt(tmp_path / "transitions.jsonl")
    runtime = CandidateRuntime(stage="startup", authorization=SimpleNamespace(attempt_deadline=attempt.end))
    runtime.bind_attempt(attempt)
    attempt._candidate = runtime
    try:
        attempt.advance("startup")
        with pytest.raises(LocalModelError, match="local_integrity"):
            runtime.generate("startup", None, 1, 1)
        runtime.started = monotonic()
        runtime.startup_done = True
        runtime.service = object()
        runtime.process = SimpleNamespace(poll=lambda: None)
        runtime.watchdog = SimpleNamespace(check=lambda: None)
        with pytest.raises(LocalModelError, match="local_qualification_transition"):
            runtime.advance_attempt(attempt, "smoke")
        attempt._passed.add(("startup", None))
        attempt.advance("smoke")
        runtime.dispatched, runtime.input_reserved, runtime.output_reserved = 2, 80, 512
        attempt._passed.add(("smoke", None))
        attempt.advance("standalone")
        assert runtime._budget_usage() == (0, 0, 0)
        runtime.dispatched, runtime.input_reserved, runtime.output_reserved = 14, 3200, 8256
        attempt._passed.add(("standalone", None))
        attempt.advance("rehearsal")
        end = attempt.deadline
        with pytest.raises(Stop, match="illegal_rehearsal_window"):
            attempt._enter_rehearsal(1, end)
        attempt._enter_rehearsal(0, end)
        with pytest.raises(Stop, match="illegal_rehearsal_window"):
            attempt._enter_rehearsal(0, end)
        with pytest.raises(Stop, match="illegal_rehearsal_window"):
            attempt._enter_rehearsal(1, end)
        runtime.dispatched, runtime.input_reserved, runtime.output_reserved = 22, 4000, 12608
        attempt._passed.add(("rehearsal", 0))
        attempt._enter_rehearsal(1, end)
        assert runtime._budget_usage() == (0, 0, 0)
        assert runtime.dispatched == 22 and runtime.output_reserved == 12608
        assert runtime.limits.calls == 8 and runtime.limits.workflow_output == 4352
        with pytest.raises(LocalModelError, match="local_qualification_transition"):
            runtime.advance_attempt(attempt, "rehearsal", 1)
    finally:
        attempt.log.close()
