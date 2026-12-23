"""Whole-attempt qualification gates and durable encoded admission."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
from subprocess import SubprocessError
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
PHASE = ROOT / "local-docs"
STAGE_LIMITS = {"startup": (0, 0, 120), "smoke": (2, 512, 360),
                "standalone": (12, 7744, 2800), "rehearsal": (16, 8704, 3600)}
REQUEST_KEYS = {"label", "prompt", "schema", "grammar", "limits", "attempts"}


class Stop(Exception):
    pass


def fingerprint(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def frozen_requests():
    base = PHASE / "phase-13b-0"
    raw_config = (PHASE / "phase-13b-1/candidate.json").read_bytes()
    if sha256(raw_config).hexdigest() != "c82f7337707cd52a732f7cece14d8930fd6163713bc74a6e19720a90a92bc6fe":
        raise Stop("config_hash")
    config = json.loads(raw_config)
    result = []
    for name, count in (("common-requests.json", 11), ("holdout-requests.json", 1)):
        raw = (base / name).read_bytes()
        if sha256(raw).hexdigest() != config["benchmark_hashes"][name]:
            raise Stop("frozen_hash")
        rows = json.loads(raw)
        if len(rows) != count or any(set(row) != REQUEST_KEYS or row["attempts"] != 1 for row in rows):
            raise Stop("frozen_inventory")
        result.extend(rows)
    if len({row["label"] for row in result}) != 12:
        raise Stop("duplicate_trial")
    return result


@dataclass(frozen=True)
class OfflineReply:
    payload: object
    input_tokens: int | None
    output_tokens: int | None


class OfflineTransport:
    """Fixed simulation replies. No callbacks, sockets, native imports or fallback."""
    def __init__(self, replies):
        self._replies = dict(replies)
        self.requests = []

    def dispatch(self, request, seconds):
        if set(request) != REQUEST_KEYS:
            raise Stop("evaluator_leakage")
        snapshot = json.loads(json.dumps(request))
        self.requests.append((snapshot, seconds))
        result = self._replies.get(request["label"])
        if isinstance(result, BaseException):
            raise result
        if type(result) is not OfflineReply:
            raise Stop("uncertain_dispatch")
        return result


class EncodedTransport:
    """Bind the durable reservation to the engine's encoded-request hook.

    This boundary does not authorize engine construction or startup.
    """
    def __init__(self, engine, schemas):
        self.engine = engine
        self.schemas = dict(schemas)

    def register(self, label, schema):
        if label in self.schemas:
            raise Stop("duplicate_schema_registration")
        self.schemas[label] = schema

    def dispatch(self, request, seconds, reserve, evidence=None):
        from .local_constraints import ConstrainedOutput, grammar
        schema=self.schemas.get(request["label"])
        if schema is None:
            raise Stop("unregistered_schema")
        if schema.model_json_schema()!=request["schema"]:
            raise Stop("schema_mismatch")
        actual=grammar(schema) if issubclass(schema,ConstrainedOutput) else None
        if actual!=request["grammar"]:
            raise Stop("grammar_mismatch")
        original=self.engine._admit_encoded_request
        original_evidence=self.engine._qualification_evidence
        captured={}
        def capture(**fields):
            captured.update(fields)
        self.engine._qualification_evidence=capture
        self.engine._admit_encoded_request=lambda count,cap,deadline: reserve(count,cap)
        try:
            limit,cap,_=request["limits"]
            result=self.engine.generate(request["prompt"],schema,cap,seconds,thinking=False,input_limit=limit)
            from pydantic import ValidationError
            try:
                schema.model_validate(result.payload)
                captured["schema_valid"] = not result.invalid
            except ValidationError:
                captured["schema_valid"] = False
            captured["finish_reason"] = result.finish_reason
            captured["usage"] = result.usage
        finally:
            self.engine._admit_encoded_request=original
            self.engine._qualification_evidence=original_evidence
            if evidence is not None:
                evidence(**captured, metrics=self.engine.last_metrics)
        usage=result.usage or {}
        return OfflineReply(None if result.invalid else result.payload,usage.get("input_tokens"),usage.get("output_tokens"))


class Attempt:
    def __init__(self, journal, *, clock=monotonic, limits=(30, 16960, 6880)):
        if any(type(n) is not int or not 0 < n <= ceiling for n, ceiling in zip(limits, (30,16960,6880), strict=True)):
            raise ValueError("Qualification limits may only be tightened")
        self.clock = clock
        self.call_cap,self.token_cap,wall = limits
        self.end = clock()+wall
        self.deadline = self.end
        self.state = "created"
        self.stage_usage = defaultdict(lambda:[0,0])
        self.calls = self.tokens = 0
        self.encoded_input = self.reserved_output = self.charged_output = 0
        self.seen = set()
        self._candidate = None
        self._passed = set()
        self._active_rehearsal = None
        self.reports = {}
        self.log = Path(journal).open("x", encoding="utf-8")
        self.record("created", mode="controlled_offline", limits=limits)

    def record(self, event, **fields):
        self.log.write(json.dumps({"event":event,"state":self.state,**fields},sort_keys=True)+"\n")
        self.log.flush()
        os.fsync(self.log.fileno())

    def advance(self, stage):
        legal = {"created":"startup","startup":"smoke","smoke":"standalone","standalone":"rehearsal"}
        if legal.get(self.state) != stage:
            raise Stop("illegal_transition")
        self.remaining()
        deadline = min(self.end, self.clock() + STAGE_LIMITS[stage][2])
        if self._candidate is not None:
            if stage in ("smoke", "standalone"):
                self._candidate.advance_attempt(self, stage, deadline=deadline)
            elif stage == "rehearsal" and ("standalone", None) not in self._passed:
                raise Stop("standalone_gate")
        self.state = stage
        self.deadline = deadline
        self.record("transition")

    def _enter_rehearsal(self, index, overall):
        if (self.state != "rehearsal" or index not in (0, 1)
                or (index == 0 and self._active_rehearsal is not None)
                or (index == 1 and (self._active_rehearsal != 0 or ("rehearsal", 0) not in self._passed))):
            raise Stop("illegal_rehearsal_window")
        self.remaining()
        deadline = min(overall, self.clock() + 1800)
        if self._candidate is not None:
            self._candidate.advance_attempt(self, "rehearsal", index, deadline=deadline)
        self.deadline = deadline
        self._active_rehearsal = index
        self.record("rehearsal_window", index=index)

    def remaining(self):
        delta = self.deadline-self.clock()
        if delta <= 0:
            raise Stop("deadline")
        return delta

    def dispatch(self, row, transport, evaluate, *, rehearsal=None):
        if type(transport) not in (OfflineTransport, EncodedTransport):
            raise Stop("native_transport_forbidden")
        if set(row) != REQUEST_KEYS:
            raise Stop("evaluator_leakage")
        label = row["label"]
        if label in self.seen or row["attempts"] != 1:
            raise Stop("duplicate_trial")
        input_cap,output_cap,seconds = row["limits"]
        if any(type(n) is not int or n <= 0 for n in row["limits"]) or input_cap+output_cap>16384:
            raise Stop("call_limits")
        if self.state == "smoke" and (input_cap>768 or output_cap>256 or
                                       seconds>(60,90)[min(self.stage_usage["smoke"][0],1)]):
            raise Stop("smoke_call_limits")
        if self.state not in ("smoke", "standalone", "rehearsal"):
            raise Stop("dispatch_outside_stage")
        cap_calls,cap_tokens,_ = STAGE_LIMITS[self.state]
        usage = self.stage_usage[self.state]
        if self.state == "rehearsal":
            if rehearsal is None or rehearsal != self._active_rehearsal:
                raise Stop("illegal_rehearsal_window")
            sub = self.stage_usage[f"rehearsal-{rehearsal}"]
            if sub[0] >= 8 or sub[1]+output_cap>4352:
                raise Stop("rehearsal_budget")
        if self.calls>=self.call_cap or usage[0]>=cap_calls:
            raise Stop("invocation_budget")
        if self.tokens+output_cap>self.token_cap or usage[1]+output_cap>cap_tokens:
            raise Stop("token_budget")
        allotted=min(seconds,self.remaining())
        due=self.clock()+allotted
        def reserve(count,cap):
            self.remaining()
            if type(count) is not int or not 0<count<=input_cap or count+cap>16384 or cap!=output_cap:
                raise Stop("encoded_admission")
            if label in self.seen:
                raise Stop("duplicate_trial")
            self.calls+=1
            self.encoded_input+=count
            self.reserved_output+=cap
            self.tokens+=cap
            usage[0]+=1
            usage[1]+=cap
            if self.state=="rehearsal":
                sub[0]+=1
                sub[1]+=cap
            self.seen.add(label)
            self.record("reserved", label=label, tokens=cap, request_hash=fingerprint(row), seconds=allotted)
            self.record("dispatching",label=label,encoded_input_tokens=count)

        try:
            if type(transport) is EncodedTransport:
                reply=transport.dispatch(row,allotted,reserve,
                    evidence=lambda **fields: self.record("completion_evidence", label=label, **fields))
                if label not in self.seen:
                    raise Stop("missing_encoded_reservation")
            else:
                reserve(input_cap,output_cap)
                reply=transport.dispatch(row,allotted)
            if type(transport) is EncodedTransport:
                self.record("observed_usage", label=label, input_tokens=reply.input_tokens, output_tokens=reply.output_tokens)
            if self.clock()>=due:
                raise Stop("call_timeout")
            if reply.input_tokens is None or reply.output_tokens is None:
                raise Stop("unknown_usage")
            if (type(reply.input_tokens) is not int or type(reply.output_tokens) is not int or
                not 0<=reply.input_tokens<=input_cap or not 0<=reply.output_tokens<=output_cap):
                raise Stop("invalid_usage")
        except BaseException as error:
            self.record("indeterminate" if label in self.seen else "admission_rejected",label=label,reason=str(error) if isinstance(error,Stop) else type(error).__name__)
            raise
        self.tokens-=output_cap-reply.output_tokens
        self.charged_output+=reply.output_tokens
        # Stage capacity remains conservatively reserved at the dispatched cap.
        accepted=evaluate(label,reply.payload)
        if type(transport) is EncodedTransport:
            self.record("evaluation",label=label,accepted=accepted,structured_payload=reply.payload,
                        diagnostics=transport.engine.last_metrics.get("structured_diagnostics"))
        self.record("completed" if accepted else "failed",label=label,input_tokens=reply.input_tokens,
                    output_tokens=reply.output_tokens)
        return accepted

    def run(self, transport, *, preflight, lifecycle=None, smoke=None, standalone=None, rehearsals=None,
            evaluate=None, assemble=None):
        from .gemini import LocalModelError

        outcome="failed"
        reason="interrupted"
        cleanup = None
        try:
            if type(transport) not in (OfflineTransport, EncodedTransport):
                cleanup = lifecycle.cleanup if lifecycle is not None else None
                raise Stop("native_transport_forbidden")
            if type(transport) is OfflineTransport:
                cleanup = lifecycle.cleanup
            canonical=frozen_requests()
            integrated = type(transport) is EncodedTransport
            if integrated:
                from .candidate_runtime import CandidateRuntime
                from .qualification_dependent import DependentWorkflow, sealed_dossiers
                from .qualification_evaluator import dependent_evaluator, frozen_evaluator, frozen_smoke

                if not isinstance(transport.engine, CandidateRuntime) or any(
                    value is not None for value in (lifecycle, smoke, standalone, rehearsals, evaluate, assemble)
                ):
                    raise Stop("unsealed_integrated_plan")
                self._candidate = transport.engine
                smoke, smoke_schemas, smoke_evaluate = frozen_smoke()
                standalone = canonical
                evaluate = frozen_evaluator()
                rehearsals = sealed_dossiers()
                evaluate_report = dependent_evaluator()
                for label, schema in (smoke_schemas | evaluate.schemas).items():
                    transport.register(label, schema)
                start = self._candidate.__enter__
            else:
                if standalone != canonical:
                    raise Stop("frozen_order_or_payload")
                if len(smoke) != 2 or len(rehearsals) != 2:
                    raise Stop("unsealed_plan")
                smoke, standalone, rehearsals = json.loads(json.dumps([smoke, standalone, rehearsals]))
                smoke_evaluate = evaluate
                start = lifecycle.start
            self.record("sealed",sha256=fingerprint([smoke,standalone,rehearsals]))
            preflight()
            if integrated:
                self._candidate.bind_attempt(self)
                cleanup = self._candidate.close
            self.advance("startup")
            start()
            self.remaining()
            self._passed.add(("startup", None))
            self.advance("smoke")
            for row in smoke:
                if not self.dispatch(row,transport,smoke_evaluate):
                    raise Stop("smoke_gate")
            self._passed.add(("smoke", None))
            self.advance("standalone")
            accepted=True
            for row in standalone:
                accepted=self.dispatch(row,transport,evaluate) and accepted
            if not accepted:
                raise Stop("standalone_gate")
            self._passed.add(("standalone", None))
            self.advance("rehearsal")
            overall=self.deadline
            for i, dossier in enumerate(rehearsals):
                self._enter_rehearsal(i, overall)
                if integrated:
                    report = DependentWorkflow(dossier, self._candidate).execute(self, transport, i)
                    self.reports[dossier["scenario"]] = report
                    failures = evaluate_report(report)
                    self.record("dependent_report", scenario=dossier["scenario"], sha256=report.content_sha256,
                                validation=report.validation_status, status=report.status, failures=failures,
                                coverage=report.critic.coverage.model_dump())
                    if failures:
                        raise Stop(f"dependent_report_gate:{dossier['scenario']}:{','.join(failures)}")
                else:
                    for row in dossier:
                        if not self.dispatch(row,transport,evaluate,rehearsal=i):
                            raise Stop("rehearsal_gate")
                    if not assemble(i):
                        raise Stop("report_gate")
                self.remaining()
                self._passed.add(("rehearsal", i))
            if integrated and (self._candidate.dispatched != self.calls or self._candidate.input_reserved != self.encoded_input or
                self._candidate.output_reserved != self.reserved_output or self.charged_output != sum(
                    row["output_tokens"] for row in self._candidate.history
                ) or self._candidate.output_reserved != sum(
                self.stage_usage[stage][1] for stage in STAGE_LIMITS
            )):
                raise Stop("runtime_ledger_mismatch")
            outcome="integrated_pass" if integrated else "offline_pass"
            reason=None
        except (Stop, LocalModelError) as error:
            reason=str(error)
        except (OSError, SubprocessError, ValueError) as error:
            reason = f"{self.state}:{type(error).__name__}:{error}"
            if error.__context__ is not None:
                self.record("execution_error", reason=reason,
                            preceding_error=f"{type(error.__context__).__name__}:{error.__context__}")
        finally:
            try:
                if cleanup is not None and cleanup() is False:
                    raise Stop("cleanup_gate")
            except Exception as error:
                self.record("cleanup_failed", reason=str(error))
                outcome, reason = "failed", reason if reason not in (None, "interrupted") else "cleanup_gate"
            finally:
                if self._candidate is not None:
                    self.record("runtime_provenance", **self._candidate.provenance())
                self.record("final",outcome=outcome,reason=reason,dispatch_reservations=self.calls,charged_tokens=self.tokens,
                            encoded_input_tokens=self.encoded_input,reserved_output_tokens=self.reserved_output,
                            known_actual_output_tokens=self.charged_output)
                self.log.close()
        return outcome,reason
