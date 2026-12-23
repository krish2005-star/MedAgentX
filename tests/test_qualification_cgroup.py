import pytest
from types import SimpleNamespace
from app import qualification_cgroup as cg

UNIT = "medagentx-qualification-0123456789abcdef.service"


def test_launch_fixed_scope():
    args = cg.service_command(UNIT, 8, ["/usr/bin/true"])
    assert args[-2:] == ["--", "/usr/bin/true"]
    assert "--property=KillMode=control-group" in args
    assert f"--property=RuntimeDirectory={UNIT.removesuffix('.service')}" in args
    assert "--property=RuntimeDirectoryMode=0700" in args
    assert "--property=RuntimeDirectoryPreserve=no" in args
    with pytest.raises(ValueError):
        cg.service_command(UNIT, 6881, ["/usr/bin/true"])


def test_aggregate_and_separate_swap(tmp_path, monkeypatch):
    p = tmp_path / UNIT
    (p / "nested").mkdir(parents=True)
    (p / "cgroup.procs").write_text("21\n22\n")
    (p / "nested/cgroup.procs").write_text("22\n23\n")
    for key, val in (("memory.current",70),("memory.peak",90),("memory.swap.current",4)):
        (p/key).write_text(str(val))
    monkeypatch.setattr(cg,"identity",lambda pid:SimpleNamespace(state="S",start=pid))
    monkeypatch.setattr(cg,"resident",lambda pid:pid*10)
    result=cg.sample_workload("/"+UNIT,UNIT,root=tmp_path)
    assert result==cg.WorkloadSample(660,3,70,90,4)
    with pytest.raises(ValueError,match="Explicit"):
        cg.check_swap(result,None)
    with pytest.raises(ValueError,match="exceeded"):
        cg.check_swap(result,0)
    cg.check_swap(result,4)
    monkeypatch.setattr(cg,"resident",lambda pid: (_ for _ in ()).throw(FileNotFoundError()))
    with pytest.raises(ValueError,match="Live workload"):
        cg.sample_workload("/"+UNIT,UNIT,root=tmp_path)


def test_native_encoded_admission_runs_before_dispatch(monkeypatch):
    from contextlib import nullcontext
    from app.local_llm import LocalRuntime, LocalModelError
    worker = LocalRuntime()
    monkeypatch.setattr(worker,"_deadline",lambda _:nullcontext(100))
    monkeypatch.setattr(worker,"_tokens",lambda *_:([1,2,3],"framed"))
    def reject(count,cap,deadline):
        assert (count,cap,deadline)==(3,8,100)
        raise LocalModelError("local_budget")
    monkeypatch.setattr(worker,"_admit_encoded_request",reject)
    monkeypatch.setattr(worker,"_completion",lambda *_:pytest.fail("Unexpected model dispatch"))
    with pytest.raises(LocalModelError,match="local_budget"):
        worker.generate("fictional",None,8,10)
    assert worker.dispatched==worker.input_reserved==worker.output_reserved==0


def test_real_frozen_evaluator_rejects_bad_coverage():
    from app.qualification_evaluator import frozen_evaluator
    from app.qualification_attempt import frozen_requests
    evaluate=frozen_evaluator()
    rows=frozen_requests()
    assert len(rows)==12
    assert not evaluate(rows[-1]["label"], {})
    from app.qualification_attempt import Stop
    with pytest.raises(Stop,match="unknown"):
        evaluate("unknown",{})


def test_native_approval_bindings_and_consumption(tmp_path):
    import json
    from hashlib import sha256
    from app.qualification_approval import REQUIRED_BINDINGS,validate,consume
    attempt="a"*32
    bindings={k:"1"*64 for k in REQUIRED_BINDINGS}
    path=tmp_path/"approval"
    data=json.dumps({"status":"approved","mode":"native_non_clinical","attempt_id":attempt,"bindings":bindings}).encode()
    path.write_bytes(data)
    path.chmod(0o600)
    digest=sha256(data).hexdigest()
    assert validate(path,digest,bindings,attempt)==digest
    with pytest.raises(ValueError,match="scope"):
        validate(path,digest,{**bindings,"model":"2"*64},attempt)
    with pytest.raises(ValueError,match="fingerprint"):
        validate(path,"0"*64,bindings,attempt)
    ledger=tmp_path/"ledger"
    ledger.mkdir()
    consume(ledger,digest,attempt)
    with pytest.raises(FileExistsError):
        consume(ledger,digest,attempt)


def test_candidate_native_start_fails_closed_before_legacy_worker(monkeypatch):
    from app.candidate_runtime import CandidateRuntime
    from app.local_llm import LocalRuntime, LocalModelError
    monkeypatch.setattr(LocalRuntime,"__enter__",lambda _:pytest.fail("Legacy launch reached"))
    worker=CandidateRuntime(stage="startup")
    with pytest.raises(LocalModelError,match="local_qualification_not_authorized"):
        with worker:
            pytest.fail("Candidate reached native startup")
    assert worker.process is None


@pytest.mark.parametrize(("ceiling","usage","message"),[
    ("max",0,"not zero"),("0",1,"exceeded"),(None,0,"memory.swap.max")
])
def test_zero_swap_verification_rejects_missing_or_noncompliant_policy(tmp_path,monkeypatch,ceiling,usage,message):
    p=tmp_path/UNIT
    p.mkdir()
    if ceiling is not None:
        (p/"memory.swap.max").write_text(ceiling)
    monkeypatch.setattr(cg,"sample_workload",lambda *a,**k:cg.WorkloadSample(20,1,30,40,usage))
    with pytest.raises((ValueError,FileNotFoundError),match=message):
        cg.verify_zero_swap("/"+UNIT,UNIT,root=tmp_path)
