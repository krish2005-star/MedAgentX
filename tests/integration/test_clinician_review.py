from datetime import datetime, timezone
from http.cookies import SimpleCookie
import os
import sqlite3
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from starlette.responses import Response

from app.api.errors import ApiProblem
from app.api.portal import routes
from app.api.portal.store import Store
from app.report.demo import run_demo
from app.report.patient import PatientIntake, patient_report

PREFIX = "/api/v1/portal"
INVITE = "faculty-demo-code-2026-private"


def request_for(store, token=None):
    return SimpleNamespace(
        app=SimpleNamespace(state=SimpleNamespace(portal=store)),
        cookies={routes.COOKIE: token} if token else {},
        client=SimpleNamespace(host="127.0.0.1"),
        url=SimpleNamespace(scheme="http"),
    )


def token_from(response):
    cookies = SimpleCookie()
    cookies.load(response.headers["set-cookie"])
    return cookies[routes.COOKIE].value


def test_registration_login_sharing_review_isolation_and_revocation(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDAGENTX_PORTAL_CLINICIAN_INVITE_CODE", INVITE)
    store = Store(tmp_path)
    canonical = run_demo("full")["report"]
    intake = PatientIntake(synthetic=True, age=44, chief_complaint="Synthetic recurring headache",
                           symptoms="Intermittent headache for several days", warning_signs=False)
    projected = patient_report(canonical, intake, datetime(2026, 12, 30, tzinfo=timezone.utc))

    patient_response = Response()
    patient_profile = routes.register(routes.Registration(
        name="patient-one", email="patient-one@example.test", password="synthetic-password-1"),
        request_for(store), patient_response)
    assert patient_profile.role == "patient"
    patient_cookie = token_from(patient_response)
    patient_login = Response()
    assert routes.login(routes.Credentials(email="patient-one@example.test", password="synthetic-password-1"),
                        request_for(store), patient_login).role == "patient"
    patient_cookie = token_from(patient_login)
    patient_row = store.account(patient_cookie)

    denied = Response()
    with pytest.raises(ApiProblem) as rejected:
        routes.register_clinician(routes.ClinicianRegistration(
            name="clinician-one", email="clinician-one@example.test", password="synthetic-password-1",
            registration_code="wrong-code-is-long-enough"), request_for(store), denied)
    assert rejected.value.status == 403
    clinician_response = Response()
    clinician_profile = routes.register_clinician(routes.ClinicianRegistration(
        name="clinician-one", email="clinician-one@example.test", password="synthetic-password-1",
        registration_code=INVITE), request_for(store), clinician_response)
    assert clinician_profile.role == "clinician"
    clinician_cookie = token_from(clinician_response)
    login_response = Response()
    logged_in = routes.login(routes.Credentials(email="clinician-one@example.test", password="synthetic-password-1"),
                             request_for(store), login_response)
    assert logged_in.role == "clinician"
    clinician_cookie = token_from(login_response)
    clinician_row = store.account(clinician_cookie)
    assert routes.get_profile(clinician_row).role == "clinician"

    other_patient_id, other_clinician_id = uuid4().hex, uuid4().hex
    with store.db() as db:
        db.execute("INSERT INTO accounts(id,email,name,password,role) VALUES (?,?,?,?, 'patient')",
                   (other_patient_id, "patient-two@example.test", "patient-two", patient_row["password"]))
        db.execute("INSERT INTO accounts(id,email,name,password,role) VALUES (?,?,?,?, 'clinician')",
                   (other_clinician_id, "clinician-two@example.test", "clinician-two", clinician_row["password"]))
    other_patient_cookie = store.session(other_patient_id)
    other_clinician_cookie = store.session(other_clinician_id)

    record_id = str(uuid4())
    assert store.insert(record_id, patient_row["id"], "assessment", "Health assessment", "complete")
    with store.db() as db:
        db.execute("UPDATE records SET report=?,patient=? WHERE id=?",
                   (canonical.model_dump_json(), projected.model_dump_json(), record_id))
    record_uuid = UUID(record_id)
    patient_request = request_for(store, patient_cookie)
    assert routes.report(record_uuid, patient_request, patient_row) == projected
    assert next(item for item in routes.records(patient_request, patient_row) if item.id == record_uuid).title == \
        "Synthetic recurring headache"
    assert routes.pdf(record_uuid, patient_request, patient_row).body.startswith(b"%PDF")

    clinician_request = request_for(store, clinician_cookie)
    with pytest.raises(ApiProblem) as denied_unshared:
        routes.clinician_assessment(record_uuid, clinician_request, clinician_row)
    assert denied_unshared.value.status == 404
    share = routes.share_assessment(record_uuid, routes.ShareRequest(clinician_email="clinician-one@example.test"),
                                    patient_request, patient_row)
    assert share.clinician_name == "clinician-one"
    assert len(routes.assessment_shares(record_uuid, patient_request, patient_row)) == 1
    with pytest.raises(ApiProblem) as wrong_role:
        routes.patient_account(clinician_request)
    assert wrong_role.value.status == 403

    assessment = routes.clinician_assessment(record_uuid, clinician_request, clinician_row)
    assert assessment.patient_report.facts["Age"] == "44"
    assert assessment.technical_report.validation_status == "passed"
    assert routes.clinician_records(clinician_request, clinician_row)[0].title == "Synthetic recurring headache"
    review = routes.add_clinician_review(record_uuid, routes.ClinicianReviewInput(
        observations="Synthetic review: please clarify the reported duration.",
        requested_information=["When did the headache begin?"],
        suggested_investigations=["Discuss an examination with a qualified clinician."],
    ), clinician_request, clinician_row)
    assert review.observations.startswith("Synthetic review")
    assert routes.patient_reviews(record_uuid, patient_request, patient_row)[0].id == review.id
    assert routes.clinician_reviews(record_uuid, clinician_request, clinician_row)[0].id == review.id

    other_patient = store.account(other_patient_cookie)
    with pytest.raises(ApiProblem) as patient_isolation:
        routes.report(record_uuid, request_for(store, other_patient_cookie), other_patient)
    assert patient_isolation.value.status == 404
    other_clinician = store.account(other_clinician_cookie)
    with pytest.raises(ApiProblem) as clinician_isolation:
        routes.clinician_assessment(record_uuid, request_for(store, other_clinician_cookie), other_clinician)
    assert clinician_isolation.value.status == 404

    routes.revoke_assessment_share(record_uuid, share.clinician_id, patient_request, patient_row)
    with pytest.raises(ApiProblem) as revoked:
        routes.clinician_assessment(record_uuid, clinician_request, clinician_row)
    assert revoked.value.status == 404
    assert routes.patient_reviews(record_uuid, patient_request, patient_row)[0].id == review.id


def test_legacy_portal_account_schema_migrates_to_patient_role(tmp_path):
    db_path = tmp_path / "portal.sqlite"
    with sqlite3.connect(db_path) as db:
        db.execute("CREATE TABLE accounts(id TEXT PRIMARY KEY,email TEXT UNIQUE NOT NULL,name TEXT NOT NULL,password TEXT NOT NULL)")
        db.execute("INSERT INTO accounts VALUES ('legacy','legacy@example.test','Legacy','hash')")
    os.chmod(db_path, 0o600)
    store = Store(tmp_path)
    with store.db() as db:
        row = db.execute("SELECT role FROM accounts WHERE id='legacy'").fetchone()
    assert row["role"] == "patient"
