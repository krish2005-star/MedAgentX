import os
import subprocess
import sys
from time import monotonic, sleep
from types import SimpleNamespace

import pytest

from app import candidate_runtime as candidate
from app import qualification_watchdog as guard
from app.gemini import LocalModelError
from app.local_llm import LocalRuntime


def test_explicit_candidate_identity(monkeypatch):
    req = SimpleNamespace(model=candidate.MODEL, wire_guard=None, stage="consensus",
                          max_output_tokens=256, timeout=2, schema=type("Toy", (), {}), prompt="toy")
    with pytest.raises(LocalModelError, match="local_integrity"):
        LocalRuntime()(req)
    worker = candidate.CandidateRuntime(stage="standalone")
    monkeypatch.setattr(worker, "generate", lambda *a, **k: (a,k))
    assert worker(req)[0][-2:] == (256,2)
    with pytest.raises(LocalModelError, match="local_integrity"):
        worker(SimpleNamespace(model=LocalRuntime.model_id, wire_guard=None))
    assert worker.provenance()["model_revision"] == candidate.REVISION


def test_shadow_artifact_and_config_rejected(monkeypatch, tmp_path):
    (tmp_path/"candidate.json").write_text("{}")
    monkeypatch.setattr(candidate,"DOCS",tmp_path)
    with pytest.raises(LocalModelError, match="local_integrity"):
        candidate.verify_candidate()


@pytest.mark.parametrize("condition", ["ok","exit","reuse","missing","permission"])
def test_snapshot_counts_distinct_members_and_new_descendants(monkeypatch, condition):
    root=guard.Identity(10,10,70,"S")
    ctl=guard.Identity(1,1,40,"S")
    identities={1:ctl,10:root,11:guard.Identity(11,10,71,"S"),12:guard.Identity(12,10,72,"S"),
                90:guard.Identity(90,90,90,"S")}
    def rss(pid):
        if pid==12:
            if condition=="exit":
                del identities[pid]
                raise FileNotFoundError
            if condition=="reuse":
                identities[pid]=guard.Identity(12,90,99,"S")
            if condition=="missing":
                raise FileNotFoundError
            if condition=="permission":
                raise PermissionError
        return {1:1,10:7,11:5,12:3}[pid]
    def proc(pid):
        if pid not in identities:
            raise FileNotFoundError
        return identities[pid]
    monkeypatch.setattr(guard,"identity",proc)
    monkeypatch.setattr(guard,"resident",rss)
    if condition in ("ok","exit"):
        assert guard.aggregate_rss(root,ctl,[10,11,90])==13
        assert guard.aggregate_rss(root,ctl,[10,11,11,12,90])==(16 if condition=="ok" else 13)
    else:
        with pytest.raises((OSError,ValueError)):
            guard.aggregate_rss(root,ctl,[10,11,12,90])


@pytest.mark.parametrize(("sample","deadline","reason"),[
    (lambda:(12,100),2,"local_memory"),
    (lambda:(1,4),2,"local_memory"),
    (lambda:(1,100),0,"local_timeout"),
    (lambda: (_ for _ in ()).throw(PermissionError()),2,"local_integrity"),
])
def test_watchdog_stops_and_keeps_failure(sample,deadline,reason):
    stopped=[]
    end=monotonic()+deadline
    watcher=guard.Watchdog(sample,lambda:stopped.append(True),lambda:end,rss_limit=11,available_floor=5,interval=.01)
    watcher.thread.start()
    watcher.thread.join(1)
    watcher.close()
    watcher.close()
    assert stopped==[True]
    with pytest.raises(LocalModelError,match=reason):
        watcher.check()


def test_linux_inert_nested_cleanup_and_unrelated_exclusion(tmp_path):
    code="import socket, subprocess, sys, time; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); subprocess.Popen([sys.executable,'-c','import time; time.sleep(20)']); time.sleep(20)"
    unrelated=subprocess.Popen([sys.executable,"-c","import time; time.sleep(20)"],start_new_session=True)
    worker=candidate.CandidateRuntime(stage="startup")
    from tempfile import TemporaryDirectory
    worker.directory=TemporaryDirectory(dir=tmp_path)
    socket=os.path.join(worker.directory.name,"worker.sock")
    worker.process=subprocess.Popen([sys.executable,"-c",code,socket],start_new_session=True)
    worker.worker_identity=guard.identity(worker.process.pid)
    try:
        limit=monotonic()+3
        child_file=f"/proc/{worker.process.pid}/task/{worker.process.pid}/children"
        while monotonic()<limit:
            from pathlib import Path
            children=Path(child_file).read_text().split()
            if children and os.path.exists(socket):
                break
            sleep(.01)
        assert children and os.path.exists(socket)
        pids=[worker.process.pid,int(children[0]),unrelated.pid]
        ctl=guard.identity(os.getpid())
        total=guard.aggregate_rss(worker.worker_identity,ctl,pids)
        assert total>guard.resident(worker.process.pid)+guard.resident(ctl.pid)
        watcher=guard.Watchdog(lambda:(total,100),worker.kill,lambda:monotonic()+2,
                               rss_limit=total-1,available_floor=1,interval=.01)
        worker.watchdog=watcher
        watcher.thread.start()
        watcher.thread.join(2)
        assert watcher.failure=="local_memory"
        worker.close()
        worker.close()
        assert not os.path.exists(socket) and unrelated.poll() is None
        try:
            assert guard.identity(int(children[0])).state in ("Z","X")
        except FileNotFoundError:
            pass
    finally:
        worker.close()
        unrelated.terminate()
        unrelated.wait(timeout=3)


def test_linux_cleanup_after_session_leader_exits():
    from pathlib import Path
    code = ("import subprocess,sys,time;"
            "child=subprocess.Popen([sys.executable,'-c','import time;time.sleep(20)']);"
            "print(child.pid,flush=True);time.sleep(.2)")
    worker = candidate.CandidateRuntime(stage="startup")
    worker.process = subprocess.Popen([sys.executable,"-c",code],stdout=subprocess.PIPE,
                                      text=True,start_new_session=True)
    worker.worker_identity = guard.identity(worker.process.pid)
    child = int(worker.process.stdout.readline())
    worker.process.stdout.close()
    try:
        worker.process.wait(timeout=3)
        assert guard.identity(child).session == worker.worker_identity.session
        worker.close()
        deadline = monotonic() + 2
        while monotonic() < deadline:
            try:
                if guard.identity(child).state in ("Z","X"):
                    return
            except FileNotFoundError:
                return
            sleep(.01)
        pytest.fail("Owned orphan remained alive")
    finally:
        worker.close()


def test_candidate_requires_durable_reservation_hook():
    worker = candidate.CandidateRuntime(stage="standalone")
    with pytest.raises(LocalModelError, match="local_qualification_not_authorized"):
        worker._admit_encoded_request(10, 128, monotonic() + 1)
