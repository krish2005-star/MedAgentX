import json
from pathlib import Path
import os
import signal
import subprocess
import sys
from time import monotonic

import pytest

from app.qualification_attempt import Attempt, OfflineReply, OfflineTransport, Stop, frozen_requests
from app.qualification_watchdog import Watchdog, aggregate_rss, identity


def toy(label, seconds=10):
    return {"label":label,"prompt":"Fictional equipment audit "+label,
            "schema":{"type":"object","required":["decision"]},"grammar":None,"limits":[300,100,seconds],"attempts":1}


class Lifecycle:
    def __init__(self, mode=None):
        self.mode=mode
        self.process=None
        self.stops=0
        self.watcher=None

    def start(self):
        if self.mode == "startup":
            raise Stop("startup_failure")
        self.process=subprocess.Popen([sys.executable,"-c","import time;time.sleep(15)"],start_new_session=True)
        root,controller=identity(self.process.pid),identity(os.getpid())
        self.watcher=Watchdog(lambda:(aggregate_rss(root,controller,[root.pid]),100),
                              self.kill,lambda:monotonic()+10,rss_limit=1024**2,available_floor=10,interval=.01)
        self.watcher.thread.start()

    def kill(self):
        if self.process and self.process.poll() is None:
            os.killpg(self.process.pid,signal.SIGKILL)

    def cleanup(self):
        self.stops+=1
        if self.watcher:
            self.watcher.close()
        self.kill()
        if self.process:
            self.process.wait(timeout=2)
        return self.mode!="cleanup"


def fixture():
    smoke=[toy("smoke-0"),toy("smoke-1")]
    standalone=frozen_requests()
    rehearsals=[[toy(f"r{i}-{step}") for step in ("route","role0","role1","synthesis","answer","compare","edit","recheck")]
                for i in range(2)]
    return smoke,standalone,rehearsals


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.parametrize("error,reason,dispatched", [
    (None,None,30), ("approval","invalid_approval",0), ("artifact","invalid_model",0),
    ("runtime","invalid_runtime",0), ("memory","admission",0), ("containment","containment",0),
    ("history","historical_integrity",0), ("swap","swap_policy",0), ("startup","startup_failure",0),
    ("reorder","frozen_order_or_payload",0), ("leak","evaluator_leakage",0),
    ("smoke","smoke_gate",1), ("standalone","standalone_gate",14), ("holdout","standalone_gate",14),
    ("rehearsal","rehearsal_gate",15), ("report","report_gate",22),
    ("cleanup","cleanup_gate",30), ("interrupt","uncertain_dispatch",1),
    ("usage","unknown_usage",1), ("invalid_usage","invalid_usage",1),
    ("call_budget","invocation_budget",1), ("token_budget","token_budget",1), ("deadline","deadline",0),
])
def test_whole_attempt(tmp_path, error, reason, dispatched):
    smoke,standalone,rehearsals=fixture()
    labels=[row["label"] for row in smoke+standalone+sum(rehearsals,[])]
    replies={label:OfflineReply({"decision":"synthetic"},20,99) for label in labels}
    if error=="interrupt":
        replies.pop(labels[0])
    if error=="usage":
        replies[labels[0]]=OfflineReply({},20,None)
    if error=="invalid_usage":
        replies[labels[0]]=OfflineReply({},20,101)
    if error=="reorder":
        standalone[0],standalone[1]=standalone[1],standalone[0]
    if error=="leak":
        standalone[0]["expected"]="HIDDEN_SENTINEL"
        # Adapter must reject it independently of the frozen inventory check.
        with pytest.raises(Stop,match="evaluator_leakage"):
            OfflineTransport({}).dispatch(standalone[0],1)
        standalone[0].pop("expected")
        smoke[0]["expected"]="HIDDEN_SENTINEL"
    rejected={"smoke":labels[0],"standalone":labels[2],"holdout":labels[13],"rehearsal":labels[14]}
    clock=[0]
    def preflight():
        if error in ("approval","artifact","runtime","memory","containment","history","swap"):
            raise Stop(reason)
        if error=="deadline":
            clock[0]=6880
    limits=(1 if error=="call_budget" else 30,150 if error=="token_budget" else 16960,6880)
    path=tmp_path/"attempt.jsonl"
    transport=OfflineTransport(replies)
    life=Lifecycle(error)
    result=Attempt(path,clock=lambda:clock[0],limits=limits).run(
        transport,preflight=preflight,lifecycle=life,smoke=smoke,standalone=standalone,
        rehearsals=rehearsals,evaluate=lambda label,payload: label!=rejected.get(error),
        assemble=lambda index:error!="report")
    assert result==("failed" if error else "offline_pass",reason)
    record=events(path)
    assert record[-1]["dispatch_reservations"]==len(transport.requests)==dispatched
    assert life.stops==1 and (life.process is None or life.process.poll() is not None)
    assert "HIDDEN_SENTINEL" not in json.dumps(transport.requests)
    if error in ("usage","interrupt","invalid_usage"):
        assert record[-1]["charged_tokens"]==100
        assert record[-2]["event"]=="indeterminate"
    if error is None:
        assert [req["label"] for req,_ in transport.requests]==labels
        assert record[-1]["charged_tokens"]==2970
    with pytest.raises(FileExistsError):
        Attempt(path)
    if dest:=os.environ.get("MEDAGENTX_OFFLINE_REHEARSAL_LOG"):
        with Path(dest).open("a") as stream:
            stream.write(json.dumps({"case": error or "success", "events":record})+"\n")


@pytest.mark.parametrize(("step","expected"),[("startup","deadline"),("smoke","call_timeout"),
    ("common","call_timeout"),("holdout","call_timeout"),("refine","call_timeout")])
def test_injected_timeouts(tmp_path,monkeypatch,step,expected):
    smoke,common,rehearsals=fixture()
    allrows=smoke+common+sum(rehearsals,[])
    clock=[0]
    target={"smoke":smoke[0]["label"],"common":common[0]["label"],"holdout":common[-1]["label"],
            "refine":rehearsals[0][-2]["label"]}.get(step)
    original=OfflineTransport.dispatch
    def dispatch(self,row,seconds):
        reply=original(self,row,seconds)
        if row["label"]==target:
            clock[0]+=seconds
        return reply
    monkeypatch.setattr(OfflineTransport,"dispatch",dispatch)
    life=Lifecycle()
    start=life.start
    def startup():
        start()
        if step=="startup":
            clock[0]+=120
    monkeypatch.setattr(life,"start",startup)
    path=tmp_path/"timeout"
    result=Attempt(path,clock=lambda:clock[0]).run(
        OfflineTransport({r["label"]:OfflineReply({},1,1) for r in allrows}),
        preflight=lambda:None,lifecycle=life,smoke=smoke,standalone=common,rehearsals=rehearsals,
        evaluate=lambda *_:True,assemble=lambda _:True)
    assert result==("failed",expected) and life.process.poll() is not None


def test_native_transport_rejected(tmp_path):
    smoke,common,rehearsals=fixture()
    assert Attempt(tmp_path/"native").run(object(),preflight=lambda:pytest.fail("admitted native"),
        lifecycle=Lifecycle(),smoke=smoke,standalone=common,rehearsals=rehearsals,
        evaluate=lambda *_:True,assemble=lambda _:True)==("failed","native_transport_forbidden")


@pytest.mark.parametrize("token_count,expected", [(4,None),(301,"encoded_admission")])
def test_encoded_transport_reservation_precedes_completion(tmp_path,monkeypatch,token_count,expected):
    from contextlib import nullcontext
    from app.local_llm import LocalRuntime
    from app.qualification_attempt import EncodedTransport
    from app.schemas import AgentOutput

    class Reply(AgentOutput):
        decision: str

    runtime=LocalRuntime()
    monkeypatch.setattr(runtime,"_deadline",lambda _:nullcontext(100))
    monkeypatch.setattr(runtime,"_tokens",lambda *_:([1]*token_count,"rendered"))
    path=tmp_path/"attempt"
    attempt=Attempt(path)
    attempt.advance("startup")
    attempt.advance("smoke")
    row={**toy("encoded"),"schema":Reply.model_json_schema()}
    # Let the new ledger boundary exercise its own check rather than the narrower
    # engine context check when injecting the deliberately contradictory count.
    original=runtime.generate
    monkeypatch.setattr(runtime,"generate",lambda *a,**k:original(*a,**{**k,"input_limit":768}))
    def complete(*_):
        assert events(path)[-1]["event"]=="dispatching"
        assert events(path)[-1]["encoded_input_tokens"]==token_count
        return '{"decision":"checked"}',{"stop_type":"eos","tokens_evaluated":token_count,
                                          "tokens_predicted":10,"truncated":False},None
    monkeypatch.setattr(runtime,"_completion",complete)
    transport=EncodedTransport(runtime,{"encoded":Reply})
    try:
        if expected:
            with pytest.raises(Stop,match=expected):
                attempt.dispatch(row,transport,lambda *_:True)
            assert runtime.dispatched==attempt.calls==0
        else:
            assert attempt.dispatch(row,transport,lambda _,payload:payload=={"decision":"checked"})
            assert runtime.dispatched==attempt.calls==1 and attempt.tokens==10
    finally:
        attempt.log.close()
