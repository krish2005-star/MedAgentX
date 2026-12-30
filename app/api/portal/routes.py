"""Account-owned patient routes for the synthetic-only local portal."""
import asyncio
from datetime import datetime, timezone
from email.message import EmailMessage
import json
import os
from pathlib import Path
import secrets
import smtplib
import ssl
import sqlite3
from threading import BoundedSemaphore
from time import time
from typing import Annotated, Literal
from urllib.parse import quote
from uuid import UUID, uuid4

from fastapi import APIRouter, BackgroundTasks, Depends, Request, Response
from pydantic import BaseModel, Field, StringConstraints, ValidationError, model_validator

from app.report.patient import PatientIntake, PatientReport, safety_warning
from app.report.pdf import render_patient_pdf
from app.report.schemas import ClinicalReport
from ..errors import ApiProblem
from .documents import TYPES, extract
from .store import RESET_SECONDS, SESSION_SECONDS, digest, password_hash, password_matches

router = APIRouter(prefix="/api/v1/portal", tags=["Patient portal"])
COOKIE = "medagentx_patient"
Email = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, max_length=254,
                                         pattern=r"^[^\s@<>]+@[^\s@<>]+\.[^\s@<>]+$")]
Password = Annotated[str, Field(min_length=12, max_length=128)]
Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
_extract_slots = BoundedSemaphore(2)


class Credentials(BaseModel):
    email: Email
    password: Annotated[str, Field(min_length=1, max_length=128)]


class Registration(Credentials):
    password: Password
    name: Name


class ClinicianRegistration(Registration):
    registration_code: Annotated[str, Field(min_length=24, max_length=128)]


class Recovery(BaseModel):
    email: Email


class Reset(BaseModel):
    token: Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{43}$")]
    password: Password


class Profile(BaseModel):
    email: str
    name: str
    role: Literal["patient", "clinician"] = "patient"


class Rename(BaseModel):
    name: Name


class PasswordChange(BaseModel):
    current_password: Annotated[str, Field(min_length=1, max_length=128)]
    password: Password


class Correction(BaseModel):
    text: Annotated[str, Field(max_length=24_000)]


class Assessment(BaseModel):
    intake: PatientIntake
    mode: Annotated[str, Field(pattern="^(offline|local)$")] = "offline"


class Receipt(BaseModel):
    id: UUID
    state: str


class Record(BaseModel):
    id: UUID
    kind: str
    title: str
    created: datetime
    state: str
    media: str | None


class Document(Record):
    extracted: str
    corrected: str | None


class ShareRequest(BaseModel):
    clinician_email: Email


class ShareView(BaseModel):
    clinician_id: str
    clinician_name: str
    clinician_email: Email
    shared_at: datetime


ReviewText = Annotated[str, StringConstraints(strip_whitespace=True, max_length=4000)]
ReviewItem = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class ClinicianReviewInput(BaseModel):
    observations: ReviewText = ""
    requested_information: list[ReviewItem] = Field(default_factory=list, max_length=10)
    suggested_investigations: list[ReviewItem] = Field(default_factory=list, max_length=10)

    @model_validator(mode="after")
    def require_content(self):
        if not (self.observations or self.requested_information or self.suggested_investigations):
            raise ValueError("Enter an observation or request.")
        return self


class ClinicianReview(BaseModel):
    id: UUID
    clinician_name: str
    created: datetime
    observations: str
    requested_information: list[str]
    suggested_investigations: list[str]


class ClinicianAssessment(BaseModel):
    record: Record
    patient_name: str
    patient_report: PatientReport
    technical_report: ClinicalReport


def store(request):
    result = getattr(request.app.state, "portal", None)
    if result is None:
        raise ApiProblem(404, "portal_disabled", "Patient portal is disabled.")
    return result


def account(request: Request):
    row = store(request).account(request.cookies.get(COOKIE))
    if row is None:
        raise ApiProblem(401, "session_required", "Sign in to continue.")
    return row


def patient_account(request: Request):
    row = account(request)
    if row["role"] != "patient":
        raise ApiProblem(403, "patient_account_required", "This operation requires a patient account.")
    return row


def clinician_account(request: Request):
    row = account(request)
    if row["role"] != "clinician":
        raise ApiProblem(403, "clinician_account_required", "This operation requires a clinician account.")
    return row


Owner = Annotated[sqlite3.Row, Depends(patient_account)]
Clinician = Annotated[sqlite3.Row, Depends(clinician_account)]
SignedIn = Annotated[sqlite3.Row, Depends(account)]


def throttle(request, action, key="", limit=8, seconds=300):
    db = store(request)
    origin = request.client.host if request.client else "loopback"
    if not db.rate(f"{action}:ip:{origin}", limit*4, seconds) or not db.rate(
        f"{action}:key:{key or origin}", limit, seconds
    ):
        raise ApiProblem(429, "rate_limited", "Please wait before trying again.")


def cookie(request, response, token):
    if token is None:
        raise ApiProblem(401, "login_failed", "Email or password is incorrect.")
    response.set_cookie(COOKIE, token, max_age=SESSION_SECONDS, httponly=True,
                        samesite="strict", secure=request.url.scheme=="https", path="/api/v1/portal")


def profile(row):
    return Profile(email=row["email"], name=row["name"], role=row["role"])


@router.post("/register", status_code=201)
def register(body: Registration, request: Request, response: Response) -> Profile:
    throttle(request, "register", limit=5)
    db = store(request)
    owner = uuid4().hex
    try:
        with db.db() as con:
            con.execute("INSERT INTO accounts(id,email,name,password,role) VALUES (?,?,?,?, 'patient')",
                        (owner, body.email, body.name, password_hash(body.password)))
    except sqlite3.IntegrityError:
        raise ApiProblem(409, "registration_unavailable", "Unable to register with that email.") from None
    cookie(request,response,db.session(owner,previous=request.cookies.get(COOKIE)))
    return Profile(email=body.email,name=body.name,role="patient")


@router.post("/clinician/register", status_code=201)
def register_clinician(body: ClinicianRegistration, request: Request, response: Response) -> Profile:
    throttle(request, "register-clinician", limit=5)
    expected = os.environ.get("MEDAGENTX_PORTAL_CLINICIAN_INVITE_CODE")
    if not expected or not secrets.compare_digest(body.registration_code, expected):
        raise ApiProblem(403, "clinician_registration_unavailable", "Clinician registration is not authorized.")
    db = store(request)
    owner = uuid4().hex
    try:
        with db.db() as con:
            con.execute("INSERT INTO accounts(id,email,name,password,role) VALUES (?,?,?,?, 'clinician')",
                        (owner, body.email, body.name, password_hash(body.password)))
    except sqlite3.IntegrityError:
        raise ApiProblem(409, "registration_unavailable", "Unable to register with that email.") from None
    cookie(request, response, db.session(owner, previous=request.cookies.get(COOKIE)))
    return Profile(email=body.email, name=body.name, role="clinician")


@router.post("/login")
def login(body: Credentials, request: Request, response: Response) -> Profile:
    throttle(request,"login",body.email)
    db = store(request)
    with db.db() as con:
        row = con.execute("SELECT * FROM accounts WHERE email=?", (body.email,)).fetchone()
    if not password_matches(body.password, row["password"] if row else db.dummy) or row is None:
        raise ApiProblem(401, "login_failed", "Email or password is incorrect.")
    cookie(request,response,db.session(row["id"],row["password"],request.cookies.get(COOKIE)))
    return profile(row)


@router.post("/logout",status_code=204)
def logout(request: Request, response: Response):
    with store(request).db() as db:
        db.execute("DELETE FROM sessions WHERE token=?", (digest(request.cookies.get(COOKIE,"")),))
    response.delete_cookie(COOKIE,path="/api/v1/portal")


@router.get("/profile")
def get_profile(owner: SignedIn) -> Profile:
    return profile(owner)


@router.post("/profile")
def rename(body: Rename, request: Request, owner: SignedIn) -> Profile:
    with store(request).db() as db:
        db.execute("UPDATE accounts SET name=? WHERE id=?", (body.name,owner["id"]))
    return Profile(email=owner["email"], name=body.name, role=owner["role"])


def revoke(db, owner):
    db.execute("DELETE FROM resets WHERE owner=?", (owner,))
    db.execute("DELETE FROM sessions WHERE owner=?", (owner,))


@router.post("/password",status_code=204)
def change_password(body: PasswordChange, request: Request, owner: SignedIn):
    throttle(request,"password",owner["id"])
    if not password_matches(body.current_password,owner["password"]):
        raise ApiProblem(403,"wrong_password","Current password is incorrect.")
    encoded = password_hash(body.password)
    with store(request).db() as db:
        if not db.execute("UPDATE accounts SET password=? WHERE id=? AND password=?",
                          (encoded,owner["id"],owner["password"])).rowcount:
            raise ApiProblem(409,"password_changed","Sign in again and retry.")
        revoke(db,owner["id"])


def deliver(root: Path, email, token):
    origin = os.environ.get("MEDAGENTX_PORTAL_PUBLIC_ORIGIN","http://127.0.0.1:5173")
    link = origin.rstrip("/") + "/#reset=" + token
    host = os.environ.get("MEDAGENTX_PORTAL_SMTP_HOST")
    if host:
        message = EmailMessage()
        message["From"] = os.environ["MEDAGENTX_PORTAL_SMTP_FROM"]
        message["To"] = email
        message["Subject"] = "MedAgentX password reset"
        message.set_content("This reset link expires in 20 minutes.\n" + link)
        with smtplib.SMTP_SSL(host,timeout=5,context=ssl.create_default_context()) as smtp:
            if username := os.environ.get("MEDAGENTX_PORTAL_SMTP_USER"):
                smtp.login(username,os.environ["MEDAGENTX_PORTAL_SMTP_PASSWORD"])
            smtp.send_message(message)
    elif os.environ.get("MEDAGENTX_PORTAL_DEV_MAIL") == "1":
        sink = root / "dev-mail"
        sink.mkdir(mode=0o700,exist_ok=True)
        if sink.is_symlink() or sink.stat().st_uid != os.getuid() or sink.stat().st_mode & 0o077:
            raise OSError("Development mail sink must be private")
        with os.fdopen(
            os.open(sink / (uuid4().hex + ".txt"),os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),"w"
        ) as stream:
            stream.write(f"To: {email}\n{link}\n")
    else:
        raise OSError("Reset delivery disabled")


def send_recovery(store_, email, token):
    try:
        deliver(store_.root,email,token)
    except (OSError, ValueError, KeyError, smtplib.SMTPException):
        with store_.db() as db:
            db.execute("DELETE FROM resets WHERE token=?",(digest(token),))


@router.post("/forgot-password",status_code=204)
def forgot(body: Recovery,request: Request,background: BackgroundTasks):
    throttle(request,"forgot",body.email,limit=4)
    store_ = store(request)
    token = secrets.token_urlsafe(32)
    with store_.db() as db:
        row = db.execute("SELECT id FROM accounts WHERE email=?", (body.email,)).fetchone()
        db.execute("DELETE FROM resets WHERE expires<=?",(time(),))
        if row is None:
            return
        db.execute("DELETE FROM resets WHERE owner=?",(row["id"],))
        db.execute("INSERT INTO resets VALUES (?,?,?)",(digest(token),row["id"],time()+RESET_SECONDS))
    background.add_task(send_recovery,store_,body.email,token)


@router.post("/reset-password",status_code=204)
def reset(body: Reset,request: Request):
    throttle(request,"reset")
    encoded = password_hash(body.password)
    with store(request).db() as db:
        row = db.execute("DELETE FROM resets WHERE token=? AND expires>? RETURNING owner",
                         (digest(body.token),time())).fetchone()
        if row is None:
            raise ApiProblem(400,"reset_invalid","This reset link is invalid or expired.")
        db.execute("UPDATE accounts SET password=? WHERE id=?",(encoded,row["owner"]))
        revoke(db,row["owner"])


def project(row):
    title = row["title"]
    if row["kind"] == "assessment" and "patient" in row.keys() and row["patient"]:
        try:
            patient_report = PatientReport.model_validate_json(row["patient"])
        except ValidationError:
            pass
        else:
            complaint = patient_report.facts.get("Chief complaint", "").strip()
            if complaint:
                title = complaint[:160]
    return Record(id=row["id"],kind=row["kind"],title=title,state=row["state"],media=row["media"],
                  created=datetime.fromtimestamp(row["created"],timezone.utc))


def lookup(request, owner, identifier):
    row = store(request).record(owner["id"],str(identifier))
    if row is None:
        raise ApiProblem(404,"record_not_found","Report unavailable.")
    return row


@router.get("/records")
def records(request: Request, owner: Owner) -> list[Record]:
    with store(request).db() as db:
        return [project(row) for row in db.execute(
            "SELECT id,kind,title,state,media,created,patient FROM records WHERE owner=? ORDER BY created DESC",(owner["id"],))]


@router.post("/documents", status_code=201, openapi_extra={"requestBody":{"required":True,"content":{
    media:{"schema":{"type":"string","format":"binary"}} for media in TYPES}}})
async def upload(request: Request, owner: Owner, filename: Annotated[str, StringConstraints(min_length=1,max_length=160)],
                 synthetic: bool = False) -> Document:
    if not synthetic:
        raise ApiProblem(422,"synthetic_required","Confirm the document contains synthetic data only.")
    throttle(request,"upload",owner["id"],limit=8)
    media = request.headers["content-type"].split(";",1)[0].strip().lower()
    clean = Path(filename.replace("\\","/")).name.strip()
    extensions={"application/pdf":{".pdf"},"image/png":{".png"},"image/jpeg":{".jpg",".jpeg"}}
    if media not in TYPES or Path(clean).suffix.lower() not in extensions[media] or any(ord(c)<32 for c in clean):
        raise ApiProblem(415,"file_type","Choose a PDF, PNG or JPEG file.")
    content = await request.body()
    if not _extract_slots.acquire(blocking=False):
        raise ApiProblem(429,"extraction_busy","Document processing is busy. Try again shortly.")
    def process():
        try:
            return extract(content,media)
        finally:
            _extract_slots.release()
    try:
        state,text = await asyncio.to_thread(process)
    except ValueError as error:
        raise ApiProblem(422,"invalid_document",str(error)) from None
    identifier = str(uuid4())
    db = store(request)
    if not db.insert(identifier,owner["id"],"document",clean,state,media,content,text):
        raise ApiProblem(409,"record_limit","Delete an existing record before uploading.")
    return Document(**project(lookup(request,owner,identifier)).model_dump(),extracted=text,corrected=None)


@router.get("/records/{identifier}/document")
def document(identifier: UUID,request: Request,owner: Owner) -> Document:
    row = lookup(request,owner,identifier)
    if row["kind"]!="document":
        raise ApiProblem(404,"record_not_found","Document unavailable.")
    return Document(**project(row).model_dump(),extracted=row["extracted"],corrected=row["corrected"])


@router.post("/records/{identifier}/correction",status_code=204)
def correct(identifier: UUID,body: Correction,request: Request,owner: Owner):
    with store(request).db() as db:
        if not db.execute("UPDATE records SET corrected=? WHERE id=? AND owner=? AND kind='document'",
                          (body.text,str(identifier),owner["id"])).rowcount:
            raise ApiProblem(404,"record_not_found","Document unavailable.")


@router.delete("/records/{identifier}",status_code=204)
def delete(identifier: UUID,request: Request,owner: Owner):
    with store(request).db() as db:
        if not db.execute("DELETE FROM records WHERE id=? AND owner=?",(str(identifier),owner["id"])).rowcount:
            raise ApiProblem(404,"record_not_found","Report unavailable.")


@router.get("/records/{identifier}/download",response_class=Response)
def download(identifier: UUID,request: Request,owner: Owner):
    row = lookup(request,owner,identifier)
    if row["kind"]!="document":
        raise ApiProblem(404,"record_not_found","Document unavailable.")
    return Response(row["data"],media_type=row["media"],headers={
        "Content-Disposition":"attachment; filename*=UTF-8''"+quote(row["title"],safe=""),
        "Content-Security-Policy":"sandbox; default-src 'none'",
    })


@router.post("/safety")
def safety(body: PatientIntake,owner: Owner) -> dict[str,str | None]:
    return {"urgent_warning":safety_warning(body.case_text(),body.warning_signs)}


@router.get("/assessment-options")
def assessment_options(request: Request, owner: Owner) -> dict[str,bool]:
    return {"local_available":request.app.state.workflow.local_patient_available()}


@router.post("/assessments",status_code=202)
def submit(body: Assessment,request: Request,owner: Owner) -> Receipt:
    throttle(request,"assessment",owner["id"],limit=10)
    app = request.app.state
    submission = (app.workflow.prepare_local_patient(body.intake) if body.mode=="local"
                  else app.workflow.prepare_offline_patient(body.intake,False))
    db = store(request)
    ident = str(uuid4())
    if not db.insert(ident,owner["id"],"assessment","Health assessment","pending"):
        raise ApiProblem(409,"record_limit","Delete an existing record before submitting.")

    def finished(status, report, patient):
        with db.db() as con:
            con.execute("UPDATE records SET state=?,report=?,patient=? WHERE owner=? AND id=?",
                        (report.status if report else "failed",report.model_dump_json() if report else None,
                         patient.model_dump_json() if patient else None,owner["id"],ident))
    try:
        app.manager.submit(submission,request.state.request_id,on_finish=finished)
    except ValidationError:
        with db.db() as con:
            con.execute("DELETE FROM records WHERE owner=? AND id=?",(owner["id"],ident))
        raise
    return Receipt(id=ident,state="pending")


@router.get("/records/{identifier}")
def record(identifier: UUID,request: Request,owner: Owner) -> Record:
    return project(lookup(request,owner,identifier))


def saved_patient(request,owner,identifier):
    row = lookup(request,owner,identifier)
    if not row["patient"]:
        raise ApiProblem(409,"report_unavailable","A patient report is unavailable.")
    return PatientReport.model_validate_json(row["patient"])


@router.get("/records/{identifier}/report")
def report(identifier: UUID,request: Request,owner: Owner) -> PatientReport:
    return saved_patient(request,owner,identifier)


@router.get("/records/{identifier}/pdf",response_class=Response)
def pdf(identifier: UUID,request: Request,owner: Owner):
    return Response(render_patient_pdf(saved_patient(request,owner,identifier)),media_type="application/pdf",
                    headers={"Content-Disposition":'attachment; filename="medagentx-medical-assessment.pdf"'})


def assessment_row(request, owner, identifier):
    row = lookup(request, owner, identifier)
    if row["kind"] != "assessment" or not row["report"] or not row["patient"]:
        raise ApiProblem(404, "assessment_unavailable", "Assessment unavailable.")
    return row


def review_view(row):
    return ClinicianReview(
        id=row["id"], clinician_name=row["clinician_name"],
        created=datetime.fromtimestamp(row["created"], timezone.utc),
        observations=row["observations"],
        requested_information=json.loads(row["requested_information"]),
        suggested_investigations=json.loads(row["suggested_investigations"]),
    )


@router.post("/records/{identifier}/shares", status_code=201)
def share_assessment(identifier: UUID, body: ShareRequest, request: Request, owner: Owner) -> ShareView:
    throttle(request, "assessment-share", owner["id"], limit=10)
    row = assessment_row(request, owner, identifier)
    try:
        PatientReport.model_validate_json(row["patient"])
        ClinicalReport.model_validate_json(row["report"])
    except ValidationError:
        raise ApiProblem(409, "report_unavailable", "A validated patient report is unavailable.") from None
    db = store(request)
    with db.db() as con:
        clinician = con.execute("SELECT id,name,email FROM accounts WHERE email=? AND role='clinician'",
                                (body.clinician_email,)).fetchone()
        if clinician is None:
            raise ApiProblem(404, "clinician_unavailable", "No clinician account is available for that email.")
        now = time()
        con.execute("""INSERT INTO assessment_shares(record_id,patient_id,clinician_id,shared_at,revoked_at)
            VALUES (?,?,?,?,NULL) ON CONFLICT(record_id,clinician_id) DO UPDATE SET
            patient_id=excluded.patient_id, shared_at=excluded.shared_at, revoked_at=NULL""",
                    (str(identifier), owner["id"], clinician["id"], now))
    return ShareView(clinician_id=clinician["id"], clinician_name=clinician["name"],
                     clinician_email=clinician["email"], shared_at=datetime.fromtimestamp(now, timezone.utc))


@router.get("/records/{identifier}/shares")
def assessment_shares(identifier: UUID, request: Request, owner: Owner) -> list[ShareView]:
    assessment_row(request, owner, identifier)
    with store(request).db() as db:
        rows = db.execute("""SELECT a.id AS clinician_id,a.name AS clinician_name,a.email AS clinician_email,
            s.shared_at FROM assessment_shares s JOIN accounts a ON a.id=s.clinician_id
            WHERE s.record_id=? AND s.patient_id=? AND s.revoked_at IS NULL ORDER BY s.shared_at""",
                          (str(identifier), owner["id"])).fetchall()
    return [ShareView(clinician_id=row["clinician_id"], clinician_name=row["clinician_name"],
                      clinician_email=row["clinician_email"],
                      shared_at=datetime.fromtimestamp(row["shared_at"], timezone.utc)) for row in rows]


@router.delete("/records/{identifier}/shares/{clinician_id}", status_code=204)
def revoke_assessment_share(identifier: UUID, clinician_id: str, request: Request, owner: Owner):
    assessment_row(request, owner, identifier)
    with store(request).db() as db:
        changed = db.execute("""UPDATE assessment_shares SET revoked_at=? WHERE record_id=? AND patient_id=?
            AND clinician_id=? AND revoked_at IS NULL""",
                             (time(), str(identifier), owner["id"], clinician_id)).rowcount
        if not changed:
            raise ApiProblem(404, "share_unavailable", "Assessment sharing is not active.")


@router.get("/records/{identifier}/reviews")
def patient_reviews(identifier: UUID, request: Request, owner: Owner) -> list[ClinicianReview]:
    assessment_row(request, owner, identifier)
    with store(request).db() as db:
        rows = db.execute("""SELECT r.*,a.name AS clinician_name FROM clinician_reviews r
            JOIN accounts a ON a.id=r.clinician_id WHERE r.record_id=? AND r.patient_id=? ORDER BY r.created""",
                          (str(identifier), owner["id"])).fetchall()
    return [review_view(row) for row in rows]


def shared_assessment(request, clinician, identifier):
    with store(request).db() as db:
        row = db.execute("""SELECT r.*,a.name AS patient_name FROM assessment_shares s
            JOIN records r ON r.id=s.record_id AND r.owner=s.patient_id
            JOIN accounts a ON a.id=s.patient_id
            WHERE s.record_id=? AND s.clinician_id=? AND s.revoked_at IS NULL AND r.kind='assessment'""",
                         (str(identifier), clinician["id"])).fetchone()
    if row is None or not row["report"] or not row["patient"]:
        raise ApiProblem(404, "shared_assessment_unavailable", "Shared assessment unavailable.")
    return row


@router.get("/clinician/records")
def clinician_records(request: Request, clinician: Clinician) -> list[Record]:
    with store(request).db() as db:
        rows = db.execute("""SELECT r.id,r.kind,r.title,r.created,r.state,r.media,r.patient FROM assessment_shares s
            JOIN records r ON r.id=s.record_id AND r.owner=s.patient_id
            WHERE s.clinician_id=? AND s.revoked_at IS NULL AND r.kind='assessment'
            AND r.report IS NOT NULL AND r.patient IS NOT NULL ORDER BY s.shared_at DESC""",
                          (clinician["id"],)).fetchall()
    return [project(row) for row in rows]


@router.get("/clinician/records/{identifier}")
def clinician_assessment(identifier: UUID, request: Request, clinician: Clinician) -> ClinicianAssessment:
    row = shared_assessment(request, clinician, identifier)
    try:
        patient_report = PatientReport.model_validate_json(row["patient"])
        technical_report = ClinicalReport.model_validate_json(row["report"])
    except Exception:
        raise ApiProblem(409, "report_invalid", "The stored assessment could not be validated.") from None
    return ClinicianAssessment(record=project(row), patient_name=row["patient_name"],
                               patient_report=patient_report, technical_report=technical_report)


@router.post("/clinician/records/{identifier}/reviews", status_code=201)
def add_clinician_review(identifier: UUID, body: ClinicianReviewInput, request: Request,
                         clinician: Clinician) -> ClinicianReview:
    throttle(request, "clinician-review", clinician["id"], limit=20)
    row = shared_assessment(request, clinician, identifier)
    review_id = str(uuid4())
    created = time()
    with store(request).db() as db:
        db.execute("""INSERT INTO clinician_reviews(id,record_id,patient_id,clinician_id,created,observations,
            requested_information,suggested_investigations) VALUES (?,?,?,?,?,?,?,?)""",
                   (review_id, str(identifier), row["owner"], clinician["id"], created, body.observations,
                    json.dumps(body.requested_information, ensure_ascii=False),
                    json.dumps(body.suggested_investigations, ensure_ascii=False)))
        saved = db.execute("""SELECT r.*,a.name AS clinician_name FROM clinician_reviews r
            JOIN accounts a ON a.id=r.clinician_id WHERE r.id=?""", (review_id,)).fetchone()
    return review_view(saved)


@router.get("/clinician/records/{identifier}/reviews")
def clinician_reviews(identifier: UUID, request: Request, clinician: Clinician) -> list[ClinicianReview]:
    shared_assessment(request, clinician, identifier)
    with store(request).db() as db:
        rows = db.execute("""SELECT r.*,a.name AS clinician_name FROM clinician_reviews r
            JOIN accounts a ON a.id=r.clinician_id WHERE r.record_id=? ORDER BY r.created""",
                          (str(identifier),)).fetchall()
    return [review_view(row) for row in rows]
