"""Run the guarded paired workflow with synthetic responses and temporary ledgers."""

from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import socket
import sqlite3
from tempfile import TemporaryDirectory
from time import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx

from app import prompts
from app.consensus.workflow import DEBATE_PROMPT, SYNTHESIS_PROMPT, Reconsideration, SynthesisDraft
from app.critic.workflow import ANSWER_PROMPT, COMPARE_PROMPT, REFINE_PROMPT, RECHECK_PROMPT
from app.critic.schemas import AnswerBatch, Comparison, EditBatch, Recheck
from app.gemini import GEMINI_API_ORIGIN, sdk_versions
from app.report.demo import SYNTHETIC_ROUTES, _fixture
from app.schemas import EvidenceSpecialistOutput, RoutedPlannerOutput
from evaluation.live_pilot import run_paired
from evaluation.phase9 import digest, run_matrix
from evaluation.pilot_quota import PILOT_MODEL, quota_snapshot
from evaluation.stage_b_policy import bundled_payload, file_digest, schedule_for, validate_approval

ROLE_TEMPLATES = {
    "Pulmonology": prompts.PULMONOLOGY_PROMPT, "Cardiology": prompts.CARDIOLOGY_PROMPT,
    "Neurology": prompts.NEUROLOGY_PROMPT, "Gastroenterology": prompts.GASTROENTEROLOGY_PROMPT,
    "GeneralMedicine": prompts.GENERAL_MEDICINE_PROMPT,
}


def mock_approval():
    rows, payload = bundled_payload()
    plan = run_matrix(Path("."), dry_run=True)
    manifest = plan["manifest"]
    stages = [
        ("B1", "GeneralMedicine", prompts.GENERAL_MEDICINE_PROMPT + prompts.RAG_EVIDENCE_PROMPT,
         EvidenceSpecialistOutput),
        ("B8", "planner", prompts.PLANNER_PROMPT, RoutedPlannerOutput),
        ("B8", "consensus", SYNTHESIS_PROMPT, SynthesisDraft),
        ("B8", "critic_answer", ANSWER_PROMPT, AnswerBatch),
        ("B8", "critic_compare", COMPARE_PROMPT, Comparison),
    ]
    for role, template in ROLE_TEMPLATES.items():
        stages.append(("B8", role, template + prompts.RAG_EVIDENCE_PROMPT + prompts.GRAPH_EVIDENCE_PROMPT,
                       EvidenceSpecialistOutput))
        stages.append(("B8", f"debate_1_{role}", DEBATE_PROMPT, Reconsideration))
    for i in (1, 2):
        stages.extend([("B8", f"critic_refine_{i}", REFINE_PROMPT, EditBatch),
                       ("B8", f"critic_recheck_{i}", RECHECK_PROMPT, Recheck)])
    data = {
        "kind": "stage-b-v1", "model": PILOT_MODEL, "origin": GEMINI_API_ORIGIN,
        "sdk_versions": sdk_versions(), "protocol_sha256": manifest["protocol_sha256"],
        "source_sha256": digest(manifest["source_sha256"]), "assets": manifest["inputs_sha256"],
        "dataset_sha256": file_digest(payload),
        "case_hashes": {row["id"]: file_digest(row["patient_case"]) for row in rows},
        "schedule": [[arm, row["id"]] for arm, row in schedule_for(rows)],
        "prompt_bindings": [
            {"arm": arm, "stage": stage, "template": file_digest(template),
             "schema_sha256": file_digest(json.dumps(schema.model_json_schema(), sort_keys=True, separators=(",", ":")))}
            for arm, stage, template, schema in stages
        ],
        "quota": quota_snapshot(0, 90), "rpm": 10, "verified_at_epoch": int(time()),
        "rights_review": "offline fixture only", "pricing_review": "offline fixture units only",
        "provider_bounds_review": "mock output and token contract only", "other_traffic_paused": True,
        "approved_revisions": ["gemini-offline-fixture"],
        "limits": {
            "request_input": 100_000, "request_output": 4096, "workflow_input": 1_000_000,
            "workflow_output": 150_000, "experiment_tokens": 5_000_000, "input_tpm": 250_000,
            "input_rate_nanos": 1, "output_rate_nanos": 2, "spending_nanos": 20_000_000,
            "currency": "MOCK", "tokens_per_wire_byte_upper": 1, "hidden_input_tokens_upper": 256,
        },
    }
    return data, payload, manifest


def simulated_wire(request):
    """Exercise the production HTTP guard with a locally serialized request."""
    request.wire_guard(httpx.Request(
        "POST", f"{GEMINI_API_ORIGIN}/v1beta/models/{request.model}:generateContent",
        json={
            "contents": [{"role": "user", "parts": [{"text": request.prompt}]}],
            "safetySettings": [],
            "generationConfig": {
                "maxOutputTokens": request.max_output_tokens,
                "responseMimeType": "application/json",
                "responseJsonSchema": request.schema.model_json_schema(),
            },
        },
    ))


def fixture_transport(schedule, counts):
    roles_by_scope = {
        digest([arm, row["id"]]): ("GeneralMedicine",) if arm == "B1" else SYNTHETIC_ROUTES[row["id"]]
        for arm, row in schedule
    }

    def invoke(request):
        simulated_wire(request)
        counts[request.stage] += 1
        result = _fixture(request, "full", roles_by_scope[request.scope])
        return replace(result, revision="gemini-offline-fixture", finish_reason="STOP",
                       usage={"input_tokens": 20, "output_tokens": 10, "total_tokens": 30,
                              "input_token_details": {"cache_read": 3}, "output_token_details": {"reasoning": 2}})
    return invoke


def fake_clock():
    clock = SimpleNamespace(now=time())
    return {"clock": lambda: clock.now, "wall_clock": lambda: clock.now,
            "sleeper": lambda seconds: setattr(clock, "now", clock.now + seconds)}


def rehearse():
    counts = Counter()
    data, payload, manifest = mock_approval()
    approval, schedule = validate_approval(data, payload, manifest)
    with (
        TemporaryDirectory() as work,
        patch.object(socket.socket, "connect", side_effect=AssertionError("network blocked")) as connect,
        patch.object(socket.socket, "connect_ex", side_effect=AssertionError("network blocked")) as connect_ex,
        patch.object(socket.socket, "sendto", side_effect=AssertionError("network blocked")) as sendto,
        patch.object(socket, "getaddrinfo", side_effect=AssertionError("DNS blocked")) as dns,
    ):
        checkpoint, quota = (Path(work) / f"{name}.sqlite" for name in ("checkpoint", "quota"))
        records = run_paired(approval, schedule, checkpoint, quota, fixture_transport(schedule, counts),
                             ledger_options=fake_clock())

        def replayed(_):
            raise AssertionError("Completed request dispatched again")

        assert run_paired(approval, schedule, checkpoint, quota, replayed, ledger_options=fake_clock()) == records
        with sqlite3.connect(checkpoint) as db:
            totals = db.execute("SELECT sum(input_tokens),sum(output_tokens),sum(charge_nanos) FROM request_usage").fetchone()
            status = dict(db.execute("SELECT status,count(*) FROM request_usage GROUP BY status"))
            assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        attempted = sum(mock.call_count for mock in (connect, connect_ex, sendto, dns))
    assert attempted == 0
    result = {
        "mode": "offline_mock", "source_sha256": data["source_sha256"], "protocol_sha256": data["protocol_sha256"],
        "dataset_sha256": data["dataset_sha256"], "schedule": data["schedule"], "workflow_count": len(records),
        "provider_requests": 0, "unexpected_network_attempts": attempted, "auxiliary_requests": 0,
        "mock_attempts": sum(counts.values()), "authorized_request_envelope": 90,
        "stages": counts, "request_states": status, "mock_budget_debits": dict(zip(
            ("input_tokens", "output_tokens", "mock_charge_nanos"), totals)),
        "checkpoint_replay_additional_requests": 0,
        "workflows": [{key: row[key] for key in (
            "case_id", "arm", "workflow_status", "report_status", "report_validation_status",
            "retrieval_mode", "artifacts", "specialist_evidence", "guarded_reservations", "provider_requests", "report_sha256"
        )} for row in records],
    }
    return result


if __name__ == "__main__":
    print(json.dumps(rehearse(), indent=2, sort_keys=True))
