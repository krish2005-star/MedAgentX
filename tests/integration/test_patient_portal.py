from datetime import datetime, timezone
import re
import time

from fastapi.testclient import TestClient

from app.api.main import create_app
from app.api.portal.documents import extract
from app.report.patient import PatientReport
from app.report.pdf import render_patient_pdf


def register(client, name):
    assert client.post("/api/v1/portal/register",json={
        "name":name,"email":f"{name}@example.test","password":"synthetic-password-1"
    }).status_code == 201


PREFIX = "/api/v1/portal"


def test_accounts_reset_and_expiry(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDAGENTX_PORTAL_DEV_MAIL","1")
    monkeypatch.delenv("MEDAGENTX_PORTAL_SMTP_HOST",raising=False)
    app = create_app(portal_root=tmp_path)
    with TestClient(app,base_url="http://127.0.0.1") as client:
        assert client.get(PREFIX+"/profile").status_code == 401
        register(client,"alex")
        assert client.get(PREFIX+"/profile").json()["name"] == "alex"
        assert client.post(PREFIX+"/profile",json={"name":"Alex Updated"}).json()["name"]=="Alex Updated"
        assert client.post(PREFIX+"/logout",json={}).status_code==204
        assert client.get(PREFIX+"/profile").status_code==401
        credentials={"email":"alex@example.test","password":"incorrect"}
        assert client.post(PREFIX+"/login",json=credentials).status_code==401
        assert client.post(PREFIX+"/forgot-password",json={"email":"alex@example.test"}).status_code==204
        def token():
            sink=tmp_path/"dev-mail"
            return re.search(r"#reset=([A-Za-z0-9_-]+)", max(sink.iterdir(),key=lambda x:x.stat().st_mtime_ns).read_text())[1]
        stale=token()
        with app.state.portal.db() as db:
            db.execute("UPDATE resets SET expires=?",(time.time()-1,))
        new="synthetic-password-2"
        assert client.post(PREFIX+"/reset-password",json={"token":stale,"password":new}).status_code==400
        assert client.post(PREFIX+"/forgot-password",json={"email":"alex@example.test"}).status_code==204
        active=token()
        assert active!=stale
        assert client.post(PREFIX+"/reset-password",json={"token":active,"password":new}).status_code==204
        assert client.post(PREFIX+"/reset-password",json={"token":active,"password":new}).status_code==400
        assert client.post(PREFIX+"/login",json={**credentials,"password":new}).status_code==200
        assert client.post(PREFIX+"/password",json={"password":"synthetic-password-3","current_password":"bad"}).status_code==403
        with app.state.portal.db() as db:
            db.execute("UPDATE sessions SET expires=?",(time.time()-1,))
        assert client.get(PREFIX+"/profile").status_code==401


def fixture_pdf():
    return render_patient_pdf(PatientReport(
        assessed_at=datetime.now(timezone.utc),facts={"Symptoms":"Synthetic observation"},
        urgent_warning=None,assessment_status="Synthetic document",sections={},references={}))


def test_document_extraction_and_failure(monkeypatch):
    from app.api.portal import documents

    def tool(directory,name,*args):
        assert name=="pdftotext"
        (directory/"text.txt").write_text("Synthetic observation")
        return True
    monkeypatch.setattr(documents,"_tool",tool)
    assert extract(fixture_pdf(),"application/pdf")==("text_review_required","Synthetic observation")
    monkeypatch.setattr(documents,"_tool",lambda *a:False)
    assert extract(b"\x89PNG\r\n\x1a\nsynthetic","image/png")==("failed","")


def test_owned_records_upload_and_persistent_assessment(tmp_path,monkeypatch):
    monkeypatch.setattr("app.api.portal.routes.extract",lambda content, media:("text_review_required","Synthetic text"))
    with TestClient(create_app(portal_root=tmp_path),base_url="http://127.0.0.1") as first:
        register(first,"alex")
        payload=fixture_pdf()
        headers={"Content-Type":"application/pdf"}
        path=PREFIX+"/documents?synthetic=true&filename=synthetic.pdf"
        assert first.post(path,content=b"%PDF-"+b"x"*(5*1024**2),headers=headers).status_code==413
        assert first.post(path,content=b"other",headers={"Content-Type":"image/png"}).status_code==415
        document=first.post(path,content=payload,headers=headers)
        assert document.status_code==201,document.text
        ident=document.json()["id"]
        record=f"{PREFIX}/records/{ident}"
        assert first.post(record+"/correction",json={"text":"Synthetic reviewed text"}).status_code==204
        assert first.get(record+"/download").content==payload
        assert first.post(PREFIX+"/safety",json={"synthetic":True,"symptoms":"Synthetic symptom","warning_signs":True}).json()["urgent_warning"]
        auth=dict(first.cookies)
        submit=first.post(PREFIX+"/assessments",json={"intake":{"synthetic":True,"symptoms":"Synthetic observation"}})
        assert submit.status_code==202,submit.text
        assessment=f"{PREFIX}/records/{submit.json()['id']}"
        for _ in range(100):
            if first.get(assessment+"/report").status_code==200:
                break
            time.sleep(.02)
        else:
            raise AssertionError("Assessment was not persisted")
        assert first.get(assessment+"/pdf").content.startswith(b"%PDF")
        assert first.get("/api/v1/runs/"+submit.json()["id"]).status_code==404
        first.cookies.clear()
        register(first,"other")
        for target in (record, record+"/download",record+"/document",assessment+"/pdf",assessment+"/report"):
            assert first.get(target).status_code==404
        assert first.delete(record).status_code==404
        assert first.post(record+"/correction",json={"text":"wrong owner"}).status_code==404
        assert first.get(PREFIX+"/records").json()==[]
    with TestClient(create_app(portal_root=tmp_path),base_url="http://127.0.0.1",cookies=auth) as reopened:
        assert len(reopened.get(PREFIX+"/records").json())==2
        assert reopened.get(record+"/document").json()["corrected"]=="Synthetic reviewed text"
        assert reopened.get(assessment+"/report").status_code==200
        assert reopened.delete(record).status_code==204
        assert reopened.get(record+"/download").status_code==404


def test_invalid_document_and_origin(tmp_path):
    with TestClient(create_app(portal_root=tmp_path),base_url="http://127.0.0.1") as client:
        register(client,"alex")
        url=PREFIX+"/documents?synthetic=true&filename=invalid.pdf"
        assert client.post(url,content=b"wrong signature",headers={"Content-Type":"application/pdf"}).status_code==422
        assert client.post(PREFIX+"/logout",json={},headers={"Origin":"http://localhost:9999"}).status_code==403
