"""Controlled qualification boundaries; never load a model."""
from types import SimpleNamespace
from time import monotonic
import json
import pytest
from app import candidate_runtime as candidate
from app import qualification_service as service
from app.gemini import LocalModelError


def test_expired_artifact_verification(monkeypatch):
    worker = candidate.CandidateRuntime(stage="startup")
    worker.started = monotonic()
    worker.startup_deadline = worker.started - 1
    monkeypatch.setattr(candidate, "verify_candidate", lambda: ("model", "runtime"))
    with pytest.raises(LocalModelError, match="local_timeout"):
        worker._verified_install()
    assert worker.dispatched == 0 and worker.process is None


def test_expired_service_before_launch(monkeypatch):
    monkeypatch.setattr(service.subprocess, "Popen", lambda *a, **k: pytest.fail("Released worker"))
    with pytest.raises(ValueError, match="Startup deadline"):
        with service.supervised_service(["/usr/bin/true"], attempt_deadline=monotonic()+60,
                                        startup_deadline=monotonic()-1):
            pytest.fail("Service entered")


@pytest.mark.parametrize("delayed", ["health", "props"])
def test_delayed_startup_response(monkeypatch, tmp_path, delayed):
    from app import local_llm
    worker = candidate.CandidateRuntime(stage="startup")
    worker.started = monotonic()
    worker.startup_deadline = worker.started + 100
    monkeypatch.setattr(worker, "_socket_directory", lambda: SimpleNamespace(name=str(tmp_path)))
    monkeypatch.setattr(worker, "_worker_command", lambda *_: [])
    monkeypatch.setattr(worker, "_spawn", lambda *_: SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(worker, "_worker_started", lambda: None)
    monkeypatch.setattr(worker, "_sample_memory", lambda: None)
    class Client:
        def get(self, path, timeout):
            if path == "/" + delayed:
                worker.startup_deadline = monotonic()-1
            return SimpleNamespace(is_success=True, raise_for_status=lambda: None,
                                   json=lambda: {"total_slots":1,"default_generation_settings":{"n_ctx":16384},
                                                 "chat_template":"fixture"})
    monkeypatch.setattr(local_llm.httpx, "Client", lambda **_: Client())
    from hashlib import sha256
    monkeypatch.setattr(local_llm, "TEMPLATE_SHA", sha256(b"fixture").hexdigest())
    with pytest.raises(LocalModelError, match="local_timeout"):
        worker._start(None, None)
    assert worker.dispatched == 0 and not worker.startup_done


def test_wrapper_missing_approval(monkeypatch):
    import importlib.util
    from pathlib import Path
    path = Path("local-docs/phase-13b-2-r2/run_authorized.py")
    spec = importlib.util.spec_from_file_location("r2_wrapper", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "verify_packet", lambda: {})
    monkeypatch.setattr("sys.argv", ["run_authorized.py"])
    with pytest.raises(SystemExit) as error:
        module.main()
    assert error.value.code == 2


@pytest.mark.parametrize("bad_digest", [True, False])
def test_wrapper_rejects_invalid_digest_or_memory(monkeypatch, tmp_path, bad_digest):
    import importlib.util
    from pathlib import Path
    from hashlib import sha256
    from app.qualification_approval import REQUIRED_BINDINGS
    from app import local_llm
    spec = importlib.util.spec_from_file_location("r2_wrapper", Path("local-docs/phase-13b-2-r2/run_authorized.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bindings = {key: "1"*64 for key in REQUIRED_BINDINGS}
    approval = tmp_path/"test-approval"
    approval.write_text(json.dumps({"status":"approved","mode":"native_non_clinical",
                                    "attempt_id":"a"*32,"bindings":bindings}))
    approval.chmod(0o600)
    digest = sha256(approval.read_bytes()).hexdigest()
    monkeypatch.setattr(module,"verify_packet",lambda:bindings)
    monkeypatch.setattr(module,"ROOT",tmp_path)
    monkeypatch.setattr(candidate,"verify_candidate",lambda:None)
    monkeypatch.setattr(local_llm,"_available_kib",lambda:0)
    monkeypatch.setattr("sys.argv",["runner","--approval",str(approval),"--approval-sha256",
                                   "0"*64 if bad_digest else digest,"--attempt-id","a"*32])
    with pytest.raises(ValueError if bad_digest else SystemExit):
        module.main()
    assert not (tmp_path/".medagentx").exists()


@pytest.mark.parametrize("raw,stop,truncated", [('{"decision":"ok"}',"eos",False), ('{"decision":',"limit",True)])
def test_qualification_response_evidence(monkeypatch,tmp_path,raw,stop,truncated):
    from contextlib import nullcontext
    from app.local_llm import LocalRuntime
    from app.qualification_attempt import Attempt, EncodedTransport, fingerprint
    from app.schemas import AgentOutput

    class Reply(AgentOutput):
        decision: str

    runtime=LocalRuntime(optimized=True,qualification=True)
    monkeypatch.setattr(runtime,"_deadline",lambda _:nullcontext(100))
    monkeypatch.setattr(runtime,"_tokens",lambda *_:([1,2,3],"rendered"))
    monkeypatch.setattr(runtime,"_completion",lambda *_:(raw,{"stop_type":stop,"truncated":truncated,
                        "tokens_evaluated":3,"tokens_predicted":5},None))
    path=tmp_path/"journal"
    attempt=Attempt(path)
    attempt.advance("startup")
    attempt.advance("smoke")
    row={"label":"fixture","prompt":"Fictional test","schema":Reply.model_json_schema(),"grammar":None,
         "limits":[16,16,10],"attempts":1}
    try:
        assert attempt.dispatch(row,EncodedTransport(runtime,{"fixture":Reply}),
                                lambda _,payload:payload=={"decision":"ok"}) is not truncated
    finally:
        attempt.log.close()
    events=[json.loads(line) for line in path.read_text().splitlines()]
    assert next(x for x in events if x["event"]=="reserved")["request_hash"]==fingerprint(row)
    evidence=next(x for x in events if x["event"]=="completion_evidence")
    assert evidence["response"]==raw and evidence["terminal"]["truncated"] is truncated
    assert attempt.encoded_input==3 and attempt.reserved_output==16 and attempt.charged_output==5


def test_delayed_bootstrap_prevents_release(monkeypatch,tmp_path):
    folder=tmp_path/"workload"
    stopped=[]
    now=[0.]
    class Launcher:
        def poll(self): return None
        def kill(self): stopped.append("kill")
        def wait(self,timeout): stopped.append("wait")
    def launch(*args,**kwargs):
        folder.mkdir(mode=0o700)
        now[0]=2.
        return Launcher()
    monkeypatch.setattr(service,"runtime_directory",lambda _:folder)
    monkeypatch.setattr(service,"service_command",lambda *_: ["inert"])
    monkeypatch.setattr(service,"monotonic",lambda:now[0])
    monkeypatch.setattr(service.subprocess,"Popen",launch)
    def stop(*args,**kwargs):
        stopped.append("stop")
        folder.rmdir()
    monkeypatch.setattr(service.subprocess,"run",stop)
    with pytest.raises(ValueError,match="Contained bootstrap failed"):
        with service.supervised_service(["/usr/bin/true"],attempt_deadline=60,startup_deadline=1,
                                        admit=lambda:service.ADMISSION):
            pytest.fail("Payload released after deadline")
    assert not (folder/"release").exists()
    assert stopped==["stop","kill","wait"]


def test_wrapper_consumes_test_approval_then_cleans_failed_startup(monkeypatch,tmp_path):
    import importlib.util
    from pathlib import Path
    from hashlib import sha256
    from app.qualification_approval import REQUIRED_BINDINGS
    from app import local_llm
    spec=importlib.util.spec_from_file_location("r2_wrapper",Path("local-docs/phase-13b-2-r2/run_authorized.py"))
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    bindings={key:"1"*64 for key in REQUIRED_BINDINGS}
    bindings.update(model=candidate.MODEL_SHA,runtime=local_llm.RUNTIME_SHA,configuration=candidate.CONFIG_SHA)
    approval=tmp_path/"inert-test-approval"
    approval.write_text(json.dumps({"status":"approved","mode":"native_non_clinical",
                                    "attempt_id":"b"*32,"bindings":bindings}))
    approval.chmod(0o600)
    digest=sha256(approval.read_bytes()).hexdigest()
    (tmp_path/".medagentx/phase13b").mkdir(parents=True)
    install=tmp_path/"install"
    install.mkdir(mode=0o700)
    engines=[]
    original=candidate.CandidateRuntime
    class Inert(original):
        def __init__(self,**kwargs):
            super().__init__(**kwargs)
            self.root=install
            engines.append(self)
        def _verified_install(self):
            self.startup_deadline=monotonic()-1
            return super()._verified_install()
        def _worker_command(self,*_):
            pytest.fail("Expired startup released payload")
    monkeypatch.setattr(module,"verify_packet",lambda:bindings)
    monkeypatch.setattr(module,"ROOT",tmp_path)
    monkeypatch.setattr(candidate,"verify_candidate",lambda:("inert-model","inert-runtime"))
    monkeypatch.setattr(candidate,"CandidateRuntime",Inert)
    monkeypatch.setattr(local_llm,"_available_kib",lambda: candidate.ADMISSION)
    monkeypatch.setattr("sys.argv",["runner","--approval",str(approval),"--approval-sha256",digest,"--attempt-id","b"*32])
    assert module.main()==1
    base=tmp_path/".medagentx/phase13b/r2-native"
    assert (base/"consumed"/digest).read_text()=="b"*32+"\n"
    result=json.loads((base/("b"*32)/"decision.json").read_text())
    assert result["outcome"]=="failed" and result["dispatches"]==0
    assert engines[0].lock is None and engines[0].process is None
    with pytest.raises(FileExistsError):
        module.main()
