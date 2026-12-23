"""Exercise the synthetic pilot with the actual Gemini SDK over MockTransport."""

from contextvars import ContextVar
from hashlib import sha256
import json
import os
from pathlib import Path
import sqlite3
from time import monotonic, sleep, time

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import _api_client
from pydantic import SecretStr

from app.api import patient_live
from app.api.config import ApiSettings
from app.api.main import create_app
from app.config import Settings
from app.gemini import GeminiTransport
from app.live_evidence import asset_hashes, snapshot
from app.rag.context import RetrievalConfig
from app.kg.context import GraphConfig
from app.report.demo import _fixture
from evaluation.phase13_evidence import build
from evaluation.pilot_quota import quota_snapshot

PARENT = Path(".medagentx/primekg-2.1/candidate-v1/clinical.sqlite")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    if not PARENT.exists():
        pytest.skip("Sealed Phase 12B graph is required for the Phase 13A rehearsal.")
    target = tmp_path_factory.mktemp("phase13-evidence") / "bundle"
    assert build(target, PARENT) == asset_hashes(target)
    return target


def settings():
    return Settings(planner_model=patient_live.PILOT_MODEL, api_key=SecretStr("test-fixture-only"))


def approval_data(bundle, stage):
    intake = json.loads((patient_live.PILOT_CASES / f"{stage}.json").read_text())
    from app.report.patient import PatientIntake

    case = PatientIntake.model_validate(intake).case_text()
    digest = sha256(case.encode()).hexdigest()
    data = {"kind": "patient-demo-v2", "pilot_stage": stage,
            "pilot_purpose": "private-supervised-synthetic-research-only",
            "evidence_permission_attestation": True, "provider_scope_attestation": True,
            "model": patient_live.PILOT_MODEL, "origin": patient_live.GEMINI_API_ORIGIN,
            "sdk_versions": patient_live.sdk_versions(), "source_sha256": patient_live.source_fingerprint(),
            "protocol_sha256": patient_live.digest(patient_live.PROFILES["advanced-research"].model_dump(mode="json")),
            "assets": asset_hashes(bundle), "dataset_sha256": digest, "case_hashes": {stage: digest},
            "schedule": [[patient_live.ARM, stage]], "prompt_bindings": patient_live.prompt_bindings(),
            "quota": quota_snapshot(0, patient_live.CEILING), "rpm": 10, "verified_at_epoch": int(time()),
            "rights_review": "Simulated approval only.", "pricing_review": "Simulated pricing only.",
            "provider_bounds_review": "Simulated byte envelope only.", "other_traffic_paused": True,
            "approved_revisions": ["gemini-offline-fixture"],
            "limits": {"request_input": 40_000, "request_output": 2048, "workflow_input": 180_000,
                       "workflow_output": 26_624, "experiment_tokens": 206_624, "input_tpm": 250_000,
                       "input_rate_nanos": 300, "output_rate_nanos": 2500, "spending_nanos": 130_000_000,
                       "currency": "USD", "tokens_per_wire_byte_upper": 1, "hidden_input_tokens_upper": 1024}}
    return intake, data


def configure(monkeypatch, tmp_path, bundle, stage):
    intake, data = approval_data(bundle, stage)
    pilot = tmp_path / "pilot"
    pilot.mkdir()
    for previous in ("stage-1", "stage-2")[:int(stage[-1])-1]:
        review = pilot / "patient-demo-v2" / f"{previous}-review.json"
        review.parent.mkdir(exist_ok=True)
        review.write_text('{"review":"simulated offline only"}')
        data["prior_stage_review_sha256"] = sha256(review.read_bytes()).hexdigest()
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(data))
    monkeypatch.setenv("MEDAGENTX_PATIENT_APPROVAL", str(path))
    monkeypatch.setenv("MEDAGENTX_PATIENT_APPROVAL_SHA256", sha256(path.read_bytes()).hexdigest())
    monkeypatch.setenv("MEDAGENTX_PATIENT_EVIDENCE_DIR", str(bundle))
    monkeypatch.setattr("app.api.workflow.load_settings", settings)
    monkeypatch.setattr(patient_live, "PILOT_DIRECTORY", pilot)
    monkeypatch.setattr(patient_live, "QUOTA_DATABASE", pilot / "quota.sqlite")
    wall, clock = time(), monotonic()
    offset = 0

    def tick(delay):
        nonlocal offset
        offset += delay + .001

    ledger = patient_live.Ledger
    monkeypatch.setattr(patient_live, "Ledger", lambda *a, **kw: ledger(
        *a, **kw, clock=lambda: clock+offset, wall_clock=lambda: wall+offset, sleeper=tick))
    return intake, path, pilot / "patient-demo-v2" / f"{stage}.sqlite3"


def mock_sdk(monkeypatch, roles, failure):
    current = ContextVar("phase13-logical-request")
    requests = []

    class Transport(GeminiTransport):
        def __call__(self, request):
            reset = current.set(request)
            try:
                return super().__call__(request)
            finally:
                current.reset(reset)

    def handler(wire):
        req = current.get()
        body = json.loads(wire.content)
        prompt = body["contents"][0]["parts"][0]["text"]
        assert body["generationConfig"]["maxOutputTokens"] == 2048
        assert "temperature" not in body["generationConfig"]
        assert "nih-medlineplus-development-v4" not in prompt
        records = {}
        for name, marker in (("text", "References (JSON array): "), ("graph", "Graph relationships (JSON array): ")):
            if marker in prompt:
                records[name] = len(json.loads(prompt.partition(marker)[2].splitlines()[0]))
        requests.append({"stage": req.stage, "wire_bytes": len(wire.content), "evidence": records})
        if req.stage == "planner" and failure == "timeout":
            raise httpx.ReadTimeout("synthetic no response", request=wire)
        if req.stage == "Neurology" and failure == "rate_limit":
            return httpx.Response(429, json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                "message": "Simulated short-window limit",
                "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "1s"}]}})
        if req.stage == "planner" and failure == "invalid":
            payload = {}
        else:
            planned = ("Neurology",) if req.stage == "planner" and failure == "rate_limit" else roles
            payload = _fixture(req, "full", planned).payload
        return httpx.Response(200, json={
            "candidates": [{"content": {"parts": [{"text": json.dumps(payload)}], "role": "model"},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 31, "candidatesTokenCount": 17, "totalTokenCount": 48},
            "modelVersion": "gemini-offline-fixture",
        })

    monkeypatch.setattr(patient_live, "GeminiTransport", Transport)
    monkeypatch.setattr(_api_client, "SyncHttpxClient",
                        lambda **kwargs: httpx.Client(transport=httpx.MockTransport(handler), **kwargs))
    return requests


def poll(client, location):
    for _ in range(300):
        receipt = client.get(location).json()
        if receipt["state"] in ("completed", "failed"):
            return receipt
        sleep(.01)
    pytest.fail("Workflow did not complete.")


@pytest.mark.parametrize("stage,roles,failure", [
    ("stage-1", ("Pulmonology",), None), ("stage-2", ("Cardiology", "Neurology"), None),
    ("stage-3", ("Gastroenterology", "GeneralMedicine"), None),
    ("stage-1", ("Pulmonology",), "timeout"), ("stage-1", ("Pulmonology",), "invalid"),
    ("stage-2", ("Cardiology", "Neurology"), "rate_limit"),
])
def test_guarded_patient_offline_wire(monkeypatch, tmp_path, bundle, stage, roles, failure):
    intake, path, ledger = configure(monkeypatch, tmp_path, bundle, stage)
    wire = mock_sdk(monkeypatch, roles, failure)
    with TestClient(create_app(ApiSettings(enable_patient_demo=True)), base_url="http://127.0.0.1") as client:
        assert client.get("/api/v1/capabilities").json()["patient_demo_available"]
        assert client.post("/api/v1/patient-assessments", json={**intake, "age": 20}).status_code == 403
        assert not wire
        result = client.post("/api/v1/patient-assessments", json=intake)
        assert result.status_code == 202, result.text
        location = result.headers["Location"]
        receipt = poll(client, location)
        assert receipt["execution_mode"] == "live"
        can_report = failure in (None, "rate_limit")
        if can_report:
            assert receipt["state"] == "completed", receipt
            assert receipt["workflow"]["status"] == ("partial" if failure else "complete")
            report = client.get(location + "/report").json()
            assert report["validation_status"] == "passed" and report["reproducibility"]["upstream_mode"] == "gemini"
            assert set(report["planner"]["selected_specialists"]) == set(roles)
            if stage == "stage-2":
                patient_response = client.get(location + "/patient-report")
                assert "seek emergency medical help" in patient_response.json()["urgent_warning"]
                assert "run_id" not in patient_response.json()
            assert any(row["evidence"].get("text", 0) for row in wire)
            if stage == "stage-1":
                assert any(row["evidence"].get("graph", 0) for row in wire)
            pdf = client.get(location + "/patient-report/pdf")
            assert pdf.status_code == 200 and pdf.content.startswith(b"%PDF-")
            assert pdf.headers["cache-control"] == "no-store"
        else:
            assert receipt["state"] == "failed" and len(wire) == 1
        with sqlite3.connect(ledger) as db:
            rows = db.execute("SELECT status,input_tokens,output_tokens,charge_nanos FROM request_usage").fetchall()
        assert len(rows) == len(wire) <= patient_live.CEILING
        assert len(set(row["stage"] for row in wire)) == len(wire)
        if failure == "timeout":
            assert rows[0][0] == "uncertain"
        elif failure == "rate_limit":
            assert sum(row[0] == "rejected" for row in rows) == 1
            assert sum(row["stage"] == "Neurology" for row in wire) == 1
        else:
            assert all(row == ("completed", 31, 17, 51_800) for row in rows)
        replay = client.post("/api/v1/patient-assessments", json=intake)
        assert replay.status_code == 202
        assert poll(client, replay.headers["Location"])["state"] == "failed"
        assert len(wire) == len(rows)
    if (output := os.environ.get("MEDAGENTX_PHASE13_REHEARSAL_OUTPUT")):
        target = Path(output)
        target.mkdir(exist_ok=True)
        (target / f"{stage}-{failure or 'success'}.json").write_text(json.dumps(
            {"execution": "offline-sdk-mock", "provider_calls": 0, "wire": wire,
             "ledger": rows, "result": receipt}, indent=2) + "\n")
        if failure is None:
            (target / f"{stage}.pdf").write_bytes(pdf.content)


def test_external_evidence_is_fail_closed(bundle, tmp_path):
    hashes = asset_hashes(bundle)
    with snapshot(bundle, hashes) as evidence:
        with pytest.raises(ValueError, match="outside"):
            evidence.validate(RetrievalConfig(), GraphConfig(evidence.graph))
    with pytest.raises(ValueError, match="fingerprint"):
        with snapshot(bundle, {**hashes, "text.json": "0" * 64}):
            pytest.fail("Incorrect artifact opened.")


def test_generic_live_api_cannot_select_local_retrieval(monkeypatch):
    monkeypatch.setattr("app.api.workflow.load_settings", settings)
    with TestClient(create_app(ApiSettings(enable_live=True)), base_url="http://127.0.0.1") as client:
        response = client.post("/api/v1/runs", json={"execution_mode": "live", "sample_case_id": "case_001",
                                                   "profile": "advanced-research"})
        assert response.status_code == 403 and response.json()["code"] == "live_evidence_requires_approval"
