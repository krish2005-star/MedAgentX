"""F6 controlled verification using fictional records and an inert Unix-socket worker.

Run from the repository root with PYTHONPATH=. and the project virtual environment.
The controlled worker accepts model-facing prompts only.
"""
import argparse
from contextlib import nullcontext
from hashlib import sha256
from http.server import BaseHTTPRequestHandler
import json
from pathlib import Path
import secrets
import socketserver
import sys
from tempfile import TemporaryDirectory
from time import monotonic


def token_count(text):
    # A deterministic byte-based test tokenizer for exercising encoded admission.
    return max(1, (len(text.encode()) + 3) // 4)


def plan(roles):
    return {
        "case_summary": "Fictional equipment records audit.", "complexity": "MEDIUM",
        "selected_specialists": list(roles), "routing_rationale": "Separate the two equipment checks.",
        "requires_multi_specialist": True,
        "specialist_tasks": [{"specialist": role, "tasks": [task]} for role, task in roles.items()],
    }


def specialist(role, records, *, propositions=(), topics=()):
    first, second = records.items()
    safety = role == "GeneralMedicine"
    if propositions:
        findings = [{"text": text, "refs": [key]} for key, text in records.items()]
        candidate = [{"text": "Stock is retained", "refs": [first[0]]}] if "Stock is retained" in topics and not safety else []
        possibilities = [{"text": text, "refs": []} for text in propositions] + candidate
    else:
        # Two inventory observations and two safety observations from the standalone prompt.
        findings = [{"text": text, "refs": [key]} for key, text in
                    [(first[0], "Two spare lenses are recorded."), (first[0], "Shipment tag missing."),
                     (second[0], "The stand was declared unsafe."), (second[0], "The note records a crack.")]]
        possibilities = []
    return {"role": role, "summary": first[1] if safety and propositions else "Transfer history remains disputed.",
            "rationale": "The available records have limits.", "risk": "HIGH" if safety else "UNCERTAIN",
            "status": "tentative" if possibilities else "insufficient",
            "possibilities": possibilities, "findings": findings,
            "gaps": ["The relevant record is incomplete."], "limits": ["No independent corroboration."]}


def compare(verdict, note, source=0, case=None):
    return {"v": verdict, "why": note, "act": "retain" if verdict == "supported" else "qualify",
            "s": [source] if verdict == "supported" else [],
            "o": [source] if verdict == "contradicted" else [],
            "x": [case] if case is not None else [], "limits": []}


def assess_record(proposition, records):
    """Fixture reasoning keyed to visible propositions and the records they reference."""
    text = " ".join(records).casefold()
    if ("spare lenses" in text and "Two spare lenses" in proposition
            or "three spare valves" in text and "Three valves" in proposition):
        return "supported", "The inventory explicitly records that quantity."
    if ("lists no consignee" in text and "named consignee" in proposition
            or "no lens allocation" in text and "allocation was registered" in proposition):
        return "contradicted", "The inventory explicitly records the absence of this entry."
    if ("locked out" in text and "safe to operate" in proposition
            or "stand isolated" in text and "remain in service" in proposition):
        return "contradicted", "The inspection ordered an operating restriction."
    if ("found a crack" in text and "crack was observed" in proposition
            or "recorded scoring" in text and "Scoring was observed" in proposition):
        return "supported", "The inspection records the observed damage."
    if "handover slip claims" in text or "undated note suggests" in text:
        return "insufficient", "The note alleges a transfer and the records lack confirmation."
    if "gives no date" in text or "does not establish when" in text:
        return "insufficient", "The maintenance log does not establish when the damage appeared."
    raise ValueError("Controlled fixture does not recognize the scoped records")


def dependent_reply(body):
    if "roles" in body:
        return plan(body["roles"])
    if "audit_propositions" in body:
        return specialist(body["role"], body["records"], propositions=body["audit_propositions"],
                          topics=body["ranking_topics"].values())
    if "hypothesis_context" in body:
        contexts = body["hypothesis_context"]
        items = {item["id"]: item["text"] for item in body["items"]}
        ranked = [i for i, row in enumerate(contexts)
                  if items[row["hypothesis_id"]] == "Stock is retained" and row["evidence"]]
        rows = {f"h{i}": {"f": [0] if i in ranked else [], "m": [], "e": [0] if i in ranked else []}
                for i in range(len(contexts))}
        return {"order": ranked, "rows": rows, "missing": [], "abstain": not ranked}
    if "questions" in body or "comparisons" in body:
        is_answer = "questions" in body
        rows = body["questions" if is_answer else "comparisons"]
        output = {}
        for key, row in rows.items():
            records = [body["source_registry"][source]["excerpt"] for source in row["sources"]]
            verdict, note = assess_record(row["question"], records)
            case = row["case_indices"][0]
            if is_answer:
                output[key] = {"status": "answer", "note": note,
                               "e": [] if verdict == "insufficient" else [0],
                               "x": [] if verdict == "insufficient" else [case]}
            else:
                output[key] = compare(verdict, note, case=None if verdict == "insufficient" else case)
        return output
    if "candidates" in body:
        return {key: "qualify" for key in body["candidates"]}
    if "edits" in body:
        return {key: "accept" if row["operation"]["action"] == "qualify" else "unverified"
                for key, row in body["edits"].items()}
    raise ValueError("Unrecognized dependent request")


def fixture_reply(prompt):
    if prompt.endswith("}") and "\n{" in prompt:
        body = json.loads(prompt.rsplit("\n", 1)[1])
        return dependent_reply(body)
    if prompt.startswith("Fictional workshop. The storage cabinet"):
        return {"status": "locked", "finding": {"refs": [0]}}
    if prompt.startswith("Fictional workshop. No ledger"):
        return {"status": "abstain", "refs": []}
    if prompt.startswith("Fictional equipment record"):
        data = json.loads(prompt.split("Return the required fields. ", 1)[1].split("\nFiller:", 1)[0])
        # The first two sources are the sealed ledger and inspection note.
        return specialist(data["role"], dict(list(data["sources"].items())[:2]))
    if prompt.startswith("Fictional inventory prioritization"):
        data = json.loads(prompt.split("\n", 1)[1].split("\nFiller:", 1)[0])
        ranked = [index for index, row in enumerate(data.values()) if not row["conflict"]]
        return {"order": ranked, "rows": {key: {"f": [0] if i in ranked else [], "m": [],
                                                "e": [0] if i in ranked else []}
                                         for i, key in enumerate(data)}, "missing": [], "abstain": not data}
    if prompt.startswith("Fictional industrial audit"):
        data = json.loads(prompt.split("\n", 1)[1].split("\nFiller:", 1)[0])
        output = {}
        for key, row in data.items():
            source = row["sources"][0]
            if "locked" in source or "forbade" in source:
                output[key] = compare("contradicted", "Operation is expressly forbidden.")
            elif source.startswith("No "):
                output[key] = compare("insufficient", "The record does not establish this detail.")
            else:
                output[key] = compare("supported", "The record confirms the observation.")
        return output
    if prompt.startswith("Fictional transit equipment"):
        return plan({"Cardiology": "Check the power circuit.", "Neurology": "Check the wheel sensor."})
    if prompt.startswith("Fictional greenhouse audit. r0 says"):
        return {"r0": "qualify", "r1": "no_edit"}
    if prompt.startswith("Fictional greenhouse audit. r0 qualifies"):
        return {"r0": "accept", "r1": "unverified"}
    if prompt.startswith("Fictional ferry inspection"):
        return {"c0": compare("supported", "The log confirms the chain was in place."),
                "c1": compare("insufficient", "The departure time is unknown.")}
    raise ValueError("Unrecognized controlled request")


def completion(prompt, count, cap):
    raw = json.dumps(fixture_reply(prompt), ensure_ascii=False, separators=(",", ":"))
    produced = token_count(raw)
    return raw, {"stop": True, "tokens_evaluated": count, "tokens_predicted": produced,
                 "stop_type": "eos" if produced <= cap else "limit", "truncated": produced > cap}


def serve(socket_path, template_path):
    template = Path(template_path).read_text()
    tokenized = {}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def send(self, payload):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(payload.encode())

        def do_GET(self):
            if self.path == "/health":
                self.send("{}")
            elif self.path == "/props":
                self.send(json.dumps({"total_slots": 1, "default_generation_settings": {"n_ctx": 16384},
                                      "chat_template": template}))
            else:
                self.send_error(404)

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            try:
                if self.path == "/apply-template" and body["chat_template_kwargs"]["enable_thinking"] is False:
                    self.send(json.dumps({"prompt": body["messages"][0]["content"]}))
                elif self.path == "/tokenize":
                    prompt = body["content"]
                    count = token_count(prompt)
                    tokens = tuple(range(count))
                    tokenized.clear()
                    tokenized[tokens] = prompt
                    self.send(json.dumps({"tokens": tokens}))
                elif self.path == "/completion":
                    tokens = tuple(body["prompt"])
                    raw, final = completion(tokenized.pop(tokens), len(tokens), body["n_predict"])
                    self.send("data: " + json.dumps({"content": raw}) + "\n\ndata: " + json.dumps(final) + "\n\n")
                else:
                    self.send_error(404)
            except (KeyError, ValueError) as error:
                print(f"Controlled worker: {type(error).__name__}: {error}", file=sys.stderr)
                self.send_error(422)

    with socketserver.UnixStreamServer(socket_path, Handler) as server:
        server.serve_forever()


def reports_only(output):
    from app.local_llm import LocalLimits, LocalRuntime
    from app.qualification_attempt import Attempt, EncodedTransport, Stop
    from app.qualification_dependent import DependentWorkflow, sealed_dossiers
    from app.qualification_evaluator import dependent_evaluator

    class ControlledRuntime(LocalRuntime):
        def _deadline(self, seconds):
            return nullcontext(monotonic() + seconds)

        def _tokens(self, prompt, thinking, deadline):
            self.controlled_prompt = prompt
            return [0] * token_count(prompt), prompt

        def _completion(self, args, deadline, cap):
            raw, final = completion(self.controlled_prompt, len(args["prompt"]), cap)
            return raw, final, None

        def provenance(self):
            return {**super().provenance(), "execution": "controlled_in_process"}

    evaluate = dependent_evaluator()
    for dossier in sealed_dossiers():
        name = dossier["scenario"]
        attempt = Attempt(output / f"{name}.jsonl")
        try:
            for stage in ("startup", "smoke", "standalone", "rehearsal"):
                attempt.advance(stage)
            attempt._enter_rehearsal(0, attempt.deadline)
            engine = ControlledRuntime(LocalLimits(calls=8, workflow_output=4352), optimized=True,
                                       qualification=True, constrained=True)
            report = DependentWorkflow(dossier, engine).execute(attempt, EncodedTransport(engine, {}), 0)
            failures = evaluate(report)
            (output / f"{name}-report.json").write_text(report.model_dump_json(indent=2) + "\n")
            result = {"scenario": name, "status": report.status, "validation": report.validation_status,
                      "coverage": report.critic.coverage.model_dump(), "evaluator_failures": failures,
                      "sha256": report.content_sha256}
            attempt.record("verification_result", **result)
            print(json.dumps(result), flush=True)
            if failures:
                raise Stop(f"{name}: {', '.join(failures)}")
        except Exception as error:
            attempt.record("verification_failed", reason=str(error))
            raise
        finally:
            attempt.log.close()


def integrated_attempt(output):
    from app.candidate_runtime import ARTIFACT, CONFIG_SHA, MODEL_SHA, CandidateAuthorization, CandidateRuntime
    from app.local_llm import RUNTIME_SHA, TEMPLATE_SHA
    from app.qualification_attempt import PHASE, Attempt, EncodedTransport, fingerprint, frozen_requests
    from app.qualification_cgroup import runtime_directory
    from app.qualification_dependent import MANIFEST_SHA

    class InertCandidate(CandidateRuntime):
        def _worker_command(self, model, runtime):
            return [sys.executable, str(Path(__file__).resolve()), "serve",
                    str(Path(self.directory.name) / "llm.sock"), str(self.fixture)]

        def provenance(self):
            grant = self.authorization
            directory = runtime_directory(self._service_unit) if self._service_unit else None
            return {**super().provenance(), "execution": "controlled_inert_systemd",
                    "attempt_id": grant.attempt_id,
                    "approval_consumed": (grant.consumed_directory / grant.trusted_sha256).is_file(),
                    "systemd_unit": self._service_unit, "runtime_directory_present": (
                        directory.exists() if directory is not None else None
                    ),
                    "model_loads": 0, "genuine_inference_calls": 0}

    def startup_template():
        with ARTIFACT.open("rb") as stream:
            metadata = stream.read(8 * 1024 * 1024)
        key = b"tokenizer.chat_template"
        offset = metadata.index(key) + len(key)
        size = int.from_bytes(metadata[offset + 4:offset + 12], "little")
        template = metadata[offset + 12:offset + 12 + size]
        if sha256(template).hexdigest() != TEMPLATE_SHA:
            raise ValueError("Inert template fixture did not match the pinned metadata")
        return template

    def digest(path):
        return sha256(path.read_bytes()).hexdigest()

    bindings = {
        "model": MODEL_SHA, "runtime": RUNTIME_SHA, "configuration": CONFIG_SHA,
        "benchmark": fingerprint(frozen_requests()), "rehearsals": MANIFEST_SHA,
        "proposal": digest(PHASE / "phase-13b-2-fix-6/inference-retry-proposal.json"),
        "evaluator": fingerprint([digest(PHASE / path) for path in (
            "phase-13b-0/harness.py", "phase-13b-2-fix-4/dependent-evaluator.json")]),
        "implementation": fingerprint({name: digest(PHASE.parent / "app" / name) for name in (
            "qualification_attempt.py", "qualification_dependent.py", "qualification_evaluator.py",
            "qualification_service.py", "qualification_bootstrap.py", "candidate_runtime.py", "local_llm.py")}),
        "resources": digest(PHASE.parent / "app/qualification_cgroup.py"),
    }
    with TemporaryDirectory(prefix="medagentx-f6-controlled-") as directory:
        folder = Path(directory)
        consumed = folder / "consumed"
        consumed.mkdir(mode=0o700)
        approval = folder / "inert-approval"
        approval.touch(mode=0o600)
        attempt_id = secrets.token_hex(16)
        approval.write_text(json.dumps({"status": "approved", "mode": "native_non_clinical",
                                        "attempt_id": attempt_id, "bindings": bindings}))
        attempt = Attempt(output / "whole-attempt.jsonl")
        grant = CandidateAuthorization(approval, digest(approval), bindings, attempt_id, consumed, attempt.end)
        engine = InertCandidate(stage="startup", authorization=grant)
        engine.fixture = folder / "template"

        def preflight():
            engine.fixture.write_bytes(startup_template())

        outcome, reason = attempt.run(EncodedTransport(engine, {}), preflight=preflight)
        for name, report in attempt.reports.items():
            with (output / f"{name}-report.json").open("x", encoding="utf-8") as stream:
                stream.write(report.model_dump_json(indent=2) + "\n")
        print(json.dumps({"outcome": outcome, "reason": reason, "dispatches": engine.dispatched,
                          "journal": str(output / "whole-attempt.jsonl")}), flush=True)
        return outcome == "integrated_pass"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("reports", "attempt"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.mode == "reports":
        reports_only(args.output)
        return 0
    return 0 if integrated_attempt(args.output) else 1


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        serve(*sys.argv[2:])
    else:
        raise SystemExit(main())
